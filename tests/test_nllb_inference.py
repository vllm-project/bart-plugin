"""Opt-in Linux/NVIDIA comparisons against Transformers for NLLB and M2M-100."""

import gc
import os
import sys
from types import SimpleNamespace

import pytest
import torch

MODEL_NAMES = os.environ.get(
    "NLLB_TEST_MODELS", "facebook/nllb-200-distilled-600M"
).split(",")
MAX_MODEL_LEN = 512
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module", params=MODEL_NAMES)
def models(request):
    if not os.environ.get("NLLB_TEST_MODELS"):
        pytest.skip("Set NLLB_TEST_MODELS to explicitly enable model downloads")
    if (
        sys.platform != "linux"
        or not torch.cuda.is_available()
        or torch.version.hip is not None
    ):
        pytest.skip("NLLB inference tests require Linux and NVIDIA CUDA")

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from vllm import LLM
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    from vllm_bart_plugin import register_bart_model

    register_bart_model()
    model_name = request.param.strip()
    reference = (
        AutoModelForSeq2SeqLM.from_pretrained(
            model_name, torch_dtype=torch.float16, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    llm = LLM(
        model=model_name,
        enforce_eager=True,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=4,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.45,
        dtype="float16",
        generation_config="vllm",
        seed=0,
    )
    pair = SimpleNamespace(
        llm=llm,
        reference=reference,
        tokenizer=AutoTokenizer.from_pretrained(model_name),
    )
    try:
        yield pair
    finally:
        del pair.llm, pair.reference
        del llm, reference
        gc.collect()
        cleanup_dist_env_and_memory()


def _language_code(tokenizer, language):
    if language in getattr(tokenizer, "lang_code_to_id", {}):
        return language
    return {"en": "eng_Latn", "fr": "fra_Latn", "de": "deu_Latn", "ar": "arb_Arab"}[
        language
    ]


def _prompt(models, text, source, target):
    from vllm_bart_plugin.nllb import make_nllb_prompt

    tokenizer = models.llm.get_tokenizer()
    return make_nllb_prompt(
        text,
        _language_code(tokenizer, source),
        _language_code(tokenizer, target),
        tokenizer=tokenizer,
    )


def _assert_reference_output(models, request_output, text, source, target, max_tokens):
    from transformers import GenerationConfig

    tokenizer = models.tokenizer
    tokenizer.src_lang = _language_code(tokenizer, source)
    encoder = tokenizer(text, return_tensors="pt").to("cuda")
    target_code = _language_code(tokenizer, target)
    target_id = (
        tokenizer.get_lang_id(target_code)
        if callable(getattr(tokenizer, "get_lang_id", None))
        else tokenizer.convert_tokens_to_ids(target_code)
    )
    config = models.reference.config
    decoder_prefix = [config.decoder_start_token_id, target_id]
    generation_config = GenerationConfig(
        max_new_tokens=max_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        bos_token_id=config.bos_token_id,
        pad_token_id=config.pad_token_id,
        eos_token_id=config.eos_token_id,
        decoder_start_token_id=config.decoder_start_token_id,
        forced_bos_token_id=None,
        forced_eos_token_id=None,
    )
    with torch.inference_mode():
        reference = models.reference.generate(
            **encoder,
            decoder_input_ids=torch.tensor([decoder_prefix], device="cuda"),
            generation_config=generation_config,
            return_dict_in_generate=True,
            output_scores=True,
        )

    completion = request_output.outputs[0]
    expected_ids = reference.sequences[0, len(decoder_prefix) :].tolist()
    assert request_output.prompt_token_ids == decoder_prefix
    assert list(completion.token_ids) == expected_ids
    assert completion.logprobs is not None
    expected_logprobs = [
        torch.log_softmax(scores[0].float(), dim=-1)[token_id].item()
        for scores, token_id in zip(reference.scores, expected_ids, strict=True)
    ]
    actual_logprobs = [
        scores[token_id].logprob
        for scores, token_id in zip(
            completion.logprobs, completion.token_ids, strict=True
        )
    ]
    torch.testing.assert_close(
        torch.tensor(actual_logprobs),
        torch.tensor(expected_logprobs),
        atol=0.1,
        rtol=0.02,
    )


@pytest.mark.parametrize(
    "text,source,target",
    [
        ("The United Nations was founded in 1945.", "en", "fr"),
        ("Hello, how are you?", "en", "ar"),
        ("Die Hauptstadt von Frankreich ist Paris.", "de", "en"),
    ],
)
def test_greedy_tokens_and_logprobs_match_transformers(models, text, source, target):
    from vllm import SamplingParams

    output = models.llm.generate(
        [_prompt(models, text, source, target)],
        SamplingParams(temperature=0.0, max_tokens=40, logprobs=1),
        use_tqdm=False,
    )[0]

    _assert_reference_output(models, output, text, source, target, max_tokens=40)


def test_mixed_language_batch_matches_reference_and_single_requests(models):
    from vllm import SamplingParams

    cases = [
        ("The capital of France is Paris.", "en", "fr"),
        ("La capitale de la France est Paris.", "fr", "de"),
        ("Hello, how are you?", "en", "ar"),
        ("The capital of France is Paris.", "en", "de"),
    ]
    prompts = [_prompt(models, *case) for case in cases]
    params = SamplingParams(temperature=0.0, max_tokens=40, logprobs=1)
    outputs = models.llm.generate(prompts, params, use_tqdm=False)

    assert len(outputs) == len(cases)
    for prompt, output, case in zip(prompts, outputs, cases, strict=True):
        _assert_reference_output(models, output, *case, max_tokens=40)
        single = models.llm.generate([prompt], params, use_tqdm=False)[0]
        assert output.outputs[0].token_ids == single.outputs[0].token_ids


def test_continuing_decoder_prefix_matches_one_shot_generation(models):
    from vllm import SamplingParams

    prompt = _prompt(models, "The United Nations was founded in 1945.", "en", "fr")
    full = models.llm.generate(
        [prompt],
        SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True),
        use_tqdm=False,
    )[0]
    prefix = list(full.outputs[0].token_ids[:4])
    continued_prompt = dict(prompt)
    continued_prompt["decoder_prompt"] = {
        "prompt_token_ids": list(full.prompt_token_ids) + prefix
    }
    continuation = models.llm.generate(
        [continued_prompt],
        SamplingParams(temperature=0.0, max_tokens=12, ignore_eos=True),
        use_tqdm=False,
    )[0]

    assert list(continuation.outputs[0].token_ids) == list(
        full.outputs[0].token_ids[4:]
    )


@pytest.mark.parametrize("max_tokens", [1, 5])
def test_max_tokens_counts_generated_token_ids(models, max_tokens):
    from vllm import SamplingParams

    output = models.llm.generate(
        [_prompt(models, "This is a test sentence.", "en", "fr")],
        SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True),
        use_tqdm=False,
    )[0]

    assert len(output.outputs[0].token_ids) == max_tokens
    assert output.outputs[0].finish_reason == "length"


@pytest.mark.parametrize("length_offset", [-1, 0, 1])
def test_encoder_length_boundary_includes_special_tokens(models, length_offset):
    from vllm import SamplingParams
    from vllm.exceptions import VLLMValidationError

    tokenizer = models.tokenizer
    tokenizer.src_lang = _language_code(tokenizer, "en")
    max_encoder_length = models.reference.config.max_position_embeddings
    encoder_length = max_encoder_length + length_offset
    text = tokenizer.unk_token * (encoder_length - 2)
    assert len(tokenizer(text)["input_ids"]) == encoder_length
    prompt = _prompt(models, text, "en", "fr")
    params = SamplingParams(temperature=0.0, max_tokens=1)

    if encoder_length > max_encoder_length:
        with pytest.raises(VLLMValidationError, match="(?i)(encoder|length|token)"):
            models.llm.generate([prompt], params, use_tqdm=False)
    else:
        output = models.llm.generate([prompt], params, use_tqdm=False)[0]
        assert len(output.outputs[0].token_ids) == 1
