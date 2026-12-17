"""NLLB regression tests without model downloads or distributed initialization."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import M2M100Config, NllbTokenizerFast
from vllm.exceptions import VLLMValidationError


@pytest.fixture(scope="module")
def nllb():
    from vllm_bart_plugin import nllb

    return nllb


@pytest.fixture
def tokenizer():
    backend = Tokenizer(
        models.WordLevel(
            {
                "<s>": 0,
                "<pad>": 1,
                "</s>": 2,
                "<unk>": 3,
                "Hello": 4,
                "world": 5,
                "Bonjour": 6,
            },
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return NllbTokenizerFast(tokenizer_object=backend, src_lang="eng_Latn")


@pytest.fixture
def processor(nllb, tokenizer):
    processor = nllb.M2M100MultiModalProcessor.__new__(nllb.M2M100MultiModalProcessor)
    processor.info = SimpleNamespace(
        get_tokenizer=lambda: tokenizer,
        get_hf_config=lambda: M2M100Config(),
    )
    return processor


@pytest.mark.parametrize("embedding_dim", [4, 31, 32])
def test_positions_match_transformers(nllb, embedding_dim):
    from transformers.models.m2m_100.modeling_m2m_100 import (
        M2M100SinusoidalPositionalEmbedding,
    )

    reference = M2M100SinusoidalPositionalEmbedding(64, embedding_dim, 1)
    embedding = nllb.M2M100SinusoidalPositionalEmbedding(64, embedding_dim, 1)
    token_ids = torch.full((2, 64), 5)
    positions = torch.arange(64).expand(2, -1)

    torch.testing.assert_close(embedding(positions), reference(token_ids))
    assert "weights" not in dict(embedding.named_parameters())
    assert "weights" not in embedding.state_dict()
    assert torch.count_nonzero(embedding.weights[1]) == 0


@pytest.mark.parametrize("encoder_states", [None, torch.ones((3, 4))])
def test_decoder_uses_cross_attention_on_cached_steps(nllb, encoder_states):
    cross_attention = Mock(return_value=torch.full((1, 4), 5.0))
    layer = SimpleNamespace(
        self_attn_layer_norm=torch.nn.LayerNorm(4),
        self_attn=lambda *, hidden_states: torch.zeros_like(hidden_states),
        encoder_attn_layer_norm=torch.nn.LayerNorm(4),
        encoder_attn=cross_attention,
        final_layer_norm=torch.nn.LayerNorm(4),
        fc1=lambda hidden_states: (hidden_states, None),
        activation_fn=torch.relu,
        fc2=lambda hidden_states: (torch.zeros_like(hidden_states), None),
    )
    hidden_states = torch.tensor([[1.0, 2.0, 4.0, 8.0]])

    output = nllb.M2M100DecoderLayer.forward(layer, hidden_states, encoder_states)

    cross_attention.assert_called_once()
    assert cross_attention.call_args.kwargs["encoder_hidden_states"] is encoder_states
    torch.testing.assert_close(
        cross_attention.call_args.kwargs["decoder_hidden_states"],
        torch.nn.functional.layer_norm(hidden_states, (4,)),
    )
    torch.testing.assert_close(output, hidden_states + 5)


@pytest.mark.parametrize(
    "encoder_outputs", [None, [], [torch.ones((3, 4)), torch.zeros((2, 4))]]
)
def test_forward_combines_only_available_encoder_outputs(nllb, encoder_outputs):
    model = SimpleNamespace(model=Mock(return_value=torch.ones((1, 4))))
    input_ids = torch.tensor([2, 7])
    positions = torch.tensor([0, 1])

    result = nllb.M2M100ForConditionalGeneration.forward(
        model, input_ids, positions, encoder_outputs=encoder_outputs
    )

    assert result is model.model.return_value
    forwarded = model.model.call_args
    encoder_states = forwarded.kwargs.get("encoder_outputs")
    if len(forwarded.args) > 3:
        encoder_states = forwarded.args[3]
    if encoder_outputs:
        torch.testing.assert_close(encoder_states, torch.cat(encoder_outputs))
    else:
        assert encoder_states is None


@pytest.mark.parametrize(
    "model_class", ["M2M100Decoder", "M2M100ForConditionalGeneration"]
)
def test_embed_input_ids_accepts_multimodal_arguments(nllb, model_class):
    embeddings = torch.nn.Embedding(8, 4)
    model = SimpleNamespace(
        embed_tokens=embeddings,
        model=SimpleNamespace(decoder=SimpleNamespace(embed_tokens=embeddings)),
    )
    input_ids = torch.tensor([2, 3])

    output = getattr(nllb, model_class).embed_input_ids(
        model,
        input_ids,
        multimodal_embeddings=[],
        is_multimodal=torch.zeros(2, dtype=torch.bool),
    )

    torch.testing.assert_close(output, embeddings(input_ids))


@pytest.mark.parametrize("legacy_behaviour", [False, True])
@pytest.mark.parametrize("source_language", ["eng_Latn", "fra_Latn"])
def test_encoder_special_tokens_match_tokenizer(
    processor, tokenizer, source_language, legacy_behaviour
):
    tokenizer.legacy_behaviour = legacy_behaviour
    tokenizer.src_lang = source_language
    expected = tokenizer("Hello world", return_tensors="pt")["input_ids"]
    tokenizer.src_lang = "eng_Latn"

    from vllm_bart_plugin.bart import TextDataParser

    items = TextDataParser().parse_mm_data({"text": "Hello world"})
    result = processor._apply_hf_processor_main(items, {"src_lang": source_language})

    torch.testing.assert_close(result["encoder_input_ids"], expected)
    assert "input_ids" not in result
    assert tokenizer.src_lang == "eng_Latn"


@pytest.mark.parametrize("text", ["", "Hello world"])
def test_placeholder_count_includes_language_and_end_tokens(processor, text):
    result = processor._call_hf_processor({"texts": [text]}, {"src_lang": "fra_Latn"})
    encoder_ids = result["encoder_input_ids"][0]
    mm_items = SimpleNamespace(get_count=lambda *args, **kwargs: 1)
    processed_items = {
        "text": [{"encoder_input_ids": SimpleNamespace(data=encoder_ids)}]
    }

    updates = processor._get_prompt_updates(mm_items, {}, processed_items)

    assert len(updates) == 1
    assert len(updates[0].replacement) == len(encoder_ids)
    assert len(updates[0].replacement) >= 2


def test_missing_encoder_data_has_no_placeholder_update(processor):
    mm_items = SimpleNamespace(get_count=lambda *args, **kwargs: 0)

    assert processor._get_prompt_updates(mm_items, {}, {}) == []


@pytest.mark.parametrize("legacy_behaviour", [False, True])
@pytest.mark.parametrize("text_length", [5, 6, 7])
def test_encoder_length_limit_counts_special_tokens(
    processor, tokenizer, legacy_behaviour, text_length
):
    tokenizer.legacy_behaviour = legacy_behaviour
    processor.info.get_hf_config = lambda: M2M100Config(max_position_embeddings=8)
    data = {"texts": [tokenizer.unk_token * text_length]}

    if text_length + 2 > 8:
        with pytest.raises(VLLMValidationError, match="Encoder input has 9 tokens"):
            processor._call_hf_processor(data, {})
    else:
        result = processor._call_hf_processor(data, {})
        assert result["encoder_input_ids"].shape[-1] == text_length + 2


@pytest.mark.parametrize("legacy_behaviour", [False, True])
def test_profiling_input_fits_model_position_table(
    nllb, processor, tokenizer, legacy_behaviour
):
    tokenizer.legacy_behaviour = legacy_behaviour
    processor.info.get_hf_config = lambda: M2M100Config(max_position_embeddings=8)
    builder = SimpleNamespace(info=processor.info)
    dummy_data = nllb.M2M100DummyInputsBuilder.get_dummy_mm_data(
        builder, 8, {"text": 1}
    )

    result = processor._call_hf_processor({"texts": [dummy_data["text"]]}, {})

    assert result["encoder_input_ids"].shape[-1] == 8
    assert nllb.M2M100DummyInputsBuilder.get_dummy_mm_data(builder, 8, {}) == {}


def test_helper_uses_explicit_target_tokens(nllb, tokenizer):
    prompt = nllb.make_nllb_prompt(
        "Bonjour", "fra_Latn", "deu_Latn", tokenizer=tokenizer
    )

    assert prompt["decoder_prompt"] == {
        "prompt_token_ids": [tokenizer.convert_tokens_to_ids("deu_Latn")]
    }
    assert prompt["encoder_prompt"]["prompt_token_ids"] == []
    assert prompt["encoder_prompt"]["mm_processor_kwargs"] == {"src_lang": "fra_Latn"}


def test_language_routing_and_encoder_cache_keys(nllb, tokenizer):
    from vllm.config.multimodal import MultiModalConfig
    from vllm.inputs import build_enc_dec_input, tokens_input
    from vllm.multimodal.processing.context import InputProcessingContext, TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    config = SimpleNamespace(
        model="nllb",
        hf_config=M2M100Config(),
        multimodal_config=MultiModalConfig(),
    )
    info = nllb.M2M100ProcessingInfo(InputProcessingContext(config, tokenizer))
    processor = nllb.M2M100MultiModalProcessor(
        info, nllb.M2M100DummyInputsBuilder(info)
    )

    def process(source, target):
        prompt = nllb.make_nllb_prompt("Hello", source, target, tokenizer=tokenizer)
        encoder = prompt["encoder_prompt"]
        inputs = ProcessorInputs(
            encoder["prompt_token_ids"],
            processor.data_parser.parse_mm_data(encoder["multi_modal_data"]),
            hf_processor_mm_kwargs=encoder["mm_processor_kwargs"],
        )
        output = build_enc_dec_input(
            encoder_input=processor.apply(inputs, TimingContext(enabled=False)),
            decoder_input=tokens_input(prompt["decoder_prompt"]["prompt_token_ids"]),
            decoder_start_token_id=2,
        )
        decoder = output["decoder_prompt"]
        assert decoder["prompt_token_ids"] == [
            2,
            tokenizer.convert_tokens_to_ids(target),
        ]
        ids = decoder["mm_kwargs"]["text"][0]["encoder_input_ids"].data
        assert ids[0].item() == tokenizer.convert_tokens_to_ids(source)
        assert len(output["encoder_prompt"]["prompt_token_ids"]) == len(ids)
        return decoder["mm_hashes"]["text"][0]

    english = process("eng_Latn", "fra_Latn")
    assert process("fra_Latn", "deu_Latn") != english
    assert process("eng_Latn", "deu_Latn") == english
    assert tokenizer.src_lang == "eng_Latn"


def test_helper_uses_m2m100_language_mapping(nllb):
    tokenizer = SimpleNamespace(lang_code_to_id={"en": 101, "fr": 102})

    prompt = nllb.make_nllb_prompt("Hello", "en", "fr", tokenizer=tokenizer)

    assert prompt["decoder_prompt"] == {"prompt_token_ids": [102]}
    assert prompt["encoder_prompt"]["mm_processor_kwargs"] == {"src_lang": "en"}


@pytest.mark.parametrize(
    "src_lang,tgt_lang",
    [
        ("unknown", "fra_Latn"),
        ("eng_Latn", "unknown"),
        ("Hello", "fra_Latn"),
        ("eng_Latn", "</s>"),
    ],
)
def test_helper_rejects_non_language_tokens(nllb, tokenizer, src_lang, tgt_lang):
    with pytest.raises(ValueError):
        nllb.make_nllb_prompt("Hello world", src_lang, tgt_lang, tokenizer=tokenizer)


def test_processor_rejects_unknown_source_language(processor):
    with pytest.raises(ValueError):
        processor._call_hf_processor({"texts": ["Hello"]}, {"src_lang": "unknown"})


@pytest.mark.parametrize(
    "checkpoint_name",
    [
        "model.shared.weight",
        "model.encoder.embed_tokens.weight",
        "model.decoder.embed_tokens.weight",
        "lm_head.weight",
    ],
)
def test_load_weights_ties_actual_embedding_parameters(nllb, checkpoint_name):
    model = nllb.M2M100ForConditionalGeneration.__new__(
        nllb.M2M100ForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.model = torch.nn.Module()
    for name in ("encoder", "decoder"):
        stack = torch.nn.Module()
        stack.embed_tokens = torch.nn.Embedding(8, 4)
        setattr(model.model, name, stack)
    model.lm_head = torch.nn.Linear(4, 8, bias=False)
    weights = torch.arange(32, dtype=torch.float32).reshape(8, 4)

    loaded = model.load_weights([(checkpoint_name, weights)])

    torch.testing.assert_close(model.lm_head.weight, weights)
    assert model.model.encoder.embed_tokens.weight is model.lm_head.weight
    assert model.model.decoder.embed_tokens.weight is model.lm_head.weight
    assert "lm_head.weight" in loaded


def test_load_weights_routes_projection_shards(nllb):
    model = torch.nn.Module()
    model.encoder = torch.nn.Module()
    model.encoder.self_attn = torch.nn.Module()
    model.encoder.self_attn.qkv_proj = torch.nn.Linear(4, 12, bias=False)
    model.decoder = torch.nn.Module()
    model.decoder.encoder_attn = torch.nn.Module()
    model.decoder.encoder_attn.kv_proj = torch.nn.Linear(4, 8, bias=False)
    model.decoder.encoder_attn.q_proj = torch.nn.Linear(4, 4, bias=False)
    self_attention = model.encoder.self_attn.qkv_proj.weight
    cross_attention = model.decoder.encoder_attn.kv_proj.weight
    self_attention.weight_loader = Mock()
    cross_attention.weight_loader = Mock()
    weights = torch.ones((4, 4))
    checkpoint = (
        [(f"encoder.self_attn.{shard}_proj.weight", weights) for shard in "qkv"]
        + [(f"decoder.encoder_attn.{shard}_proj.weight", weights) for shard in "qkv"]
        + [("encoder.embed_positions.weights", torch.zeros((8, 4)))]
    )

    loaded = nllb.M2M100Model.load_weights(model, checkpoint)

    assert [
        call.args[2] for call in self_attention.weight_loader.call_args_list
    ] == list("qkv")
    assert [
        call.args[2] for call in cross_attention.weight_loader.call_args_list
    ] == list("kv")
    torch.testing.assert_close(model.decoder.encoder_attn.q_proj.weight, weights)
    assert loaded == {
        "encoder.self_attn.qkv_proj.weight",
        "decoder.encoder_attn.kv_proj.weight",
        "decoder.encoder_attn.q_proj.weight",
    }
