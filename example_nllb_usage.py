"""Translate a mixed-language batch using one NLLB model."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="facebook/nllb-200-distilled-600M",
        help="Hugging Face NLLB model ID or local model directory",
    )
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    from vllm_bart_plugin.nllb import make_nllb_prompt

    print(f"Loading {args.model}", flush=True)
    llm = LLM(
        model=args.model,
        enforce_eager=True,
        max_model_len=512,
        gpu_memory_utilization=0.8,
        dtype="float16",
        generation_config="vllm",
    )
    tokenizer = llm.get_tokenizer()
    translations = [
        ("eng_Latn", "fra_Latn", "The United Nations was founded in 1945."),
        ("deu_Latn", "eng_Latn", "Der Zug fährt um acht Uhr ab."),
        ("fra_Latn", "deu_Latn", "La bibliothèque est ouverte aujourd'hui."),
    ]
    prompts = [
        make_nllb_prompt(text, src_lang, tgt_lang, tokenizer=tokenizer)
        for src_lang, tgt_lang, text in translations
    ]
    outputs = llm.generate(
        prompts, sampling_params=SamplingParams(temperature=0.0, max_tokens=64)
    )
    for (src_lang, tgt_lang, text), output in zip(translations, outputs):
        print(f"[{src_lang}] {text}", flush=True)
        print(f"[{tgt_lang}] {output.outputs[0].text}\n", flush=True)


if __name__ == "__main__":
    main()
