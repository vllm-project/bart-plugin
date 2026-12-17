# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Derived from M2M-100 / NLLB implementation in HuggingFace transformers.
# Copyright 2021 The Fairseq Authors and The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.
"""M2M100 architecture and language-aware prompts for NLLB translation."""

import math
from collections.abc import Iterable, Mapping, Sequence

import torch
from torch import nn
from transformers import M2M100Config, PreTrainedTokenizerBase
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.nllb.tokenization_nllb import FAIRSEQ_LANGUAGE_CODES
from vllm.config import CacheConfig, VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.exceptions import VLLMValidationError
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsQuant,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import PromptReplacement, PromptUpdate
from vllm.sequence import IntermediateTensors

from .bart import (
    BartCrossAttention,
    BartDecoderSelfAttention,
    BartDummyInputsBuilder,
    BartEncoderAttention,
    BartModel,
    BartMultiModalProcessor,
    BartProcessingInfo,
)


class M2M100SinusoidalPositionalEmbedding(nn.Module):
    """Fixed sinusoidal positional embeddings (non-learnable).

    Weights are pre-computed once and stored as a non-persistent buffer
    (not saved to / loaded from checkpoints).

    vLLM passes explicit ``positions`` tensors (0-indexed), so we index into
    the weight table using ``positions + offset`` to match HuggingFace's
    convention (positions start at padding_idx + 1 = 2 for M2M100).
    """

    def __init__(
        self,
        num_positions: int,
        embedding_dim: int,
        padding_idx: int | None = None,
    ):
        super().__init__()
        self.offset = 2
        self.num_positions = num_positions
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        weights = self._get_embedding(
            num_positions + self.offset, embedding_dim, padding_idx
        )
        self.register_buffer("weights", weights, persistent=False)

    @staticmethod
    def _get_embedding(
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
    ) -> torch.Tensor:
        """Build sinusoidal embeddings matching HuggingFace M2M100."""
        half_dim = embedding_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.int64).float() * -emb)
        emb = torch.arange(num_embeddings, dtype=torch.int64).float().unsqueeze(
            1
        ) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1).view(
            num_embeddings, -1
        )
        if embedding_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(num_embeddings, 1)], dim=1)
        if padding_idx is not None:
            emb[padding_idx, :] = 0.0
        return emb.to(torch.get_default_dtype())

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Return positional embeddings for the given position indices.

        Args:
            positions: integer tensor of shape (seq_len,) or (batch, seq_len).
        Returns:
            Float tensor of shape (*positions.shape, embedding_dim).
        """
        flat = (positions + self.offset).reshape(-1)
        embeds = self.weights.index_select(0, flat)
        return embeds.reshape(*positions.shape, self.embedding_dim)


class M2M100ScaledWordEmbedding(VocabParallelEmbedding):
    """Word embeddings scaled by sqrt(d_model) when config.scale_embedding=True."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        embed_scale: float = 1.0,
    ):
        super().__init__(num_embeddings, embedding_dim)
        self.embed_scale = embed_scale

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(input_ids) * self.embed_scale


class M2M100EncoderLayer(nn.Module):
    """Single M2M100/NLLB encoder layer.

    Uses PRE-LayerNorm (norm applied before each sublayer), unlike BART
    which uses POST-LayerNorm.
    """

    def __init__(
        self,
        config: M2M100Config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.embed_dim = config.d_model

        self.self_attn = BartEncoderAttention(
            embed_dim=self.embed_dim,
            num_heads=config.encoder_attention_heads,
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)

        self.fc1 = ColumnParallelLinear(
            self.embed_dim,
            config.encoder_ffn_dim,
            bias=True,
            quant_config=quant_config,
        )
        self.fc2 = RowParallelLinear(
            config.encoder_ffn_dim,
            self.embed_dim,
            bias=True,
            quant_config=quant_config,
        )
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)
        self.activation_fn = get_act_fn(config.activation_function)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states=hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        fc1_out, _ = self.fc1(hidden_states)
        hidden_states = self.activation_fn(fc1_out)
        hidden_states, _ = self.fc2(hidden_states)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(
                hidden_states, min=-clamp_value, max=clamp_value
            )

        return hidden_states


class M2M100DecoderLayer(nn.Module):
    """Single M2M100/NLLB decoder layer with PRE-LayerNorm."""

    def __init__(
        self,
        config: M2M100Config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.embed_dim = config.d_model

        self.self_attn = BartDecoderSelfAttention(
            embed_dim=self.embed_dim,
            num_heads=config.decoder_attention_heads,
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)

        self.encoder_attn = BartCrossAttention(
            embed_dim=self.embed_dim,
            num_heads=config.decoder_attention_heads,
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.encoder_attn",
        )
        self.encoder_attn_layer_norm = nn.LayerNorm(self.embed_dim)

        self.fc1 = ColumnParallelLinear(
            self.embed_dim,
            config.decoder_ffn_dim,
            bias=True,
            quant_config=quant_config,
        )
        self.fc2 = RowParallelLinear(
            config.decoder_ffn_dim,
            self.embed_dim,
            bias=True,
            quant_config=quant_config,
        )
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)
        self.activation_fn = get_act_fn(config.activation_function)

    def forward(
        self,
        decoder_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = decoder_hidden_states
        hidden_states = self.self_attn_layer_norm(decoder_hidden_states)
        hidden_states = self.self_attn(hidden_states=hidden_states)
        hidden_states = residual + hidden_states

        # Decode steps reuse cached encoder keys and values.
        residual = hidden_states
        hidden_states = self.encoder_attn_layer_norm(hidden_states)
        hidden_states = self.encoder_attn(
            decoder_hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        fc1_out, _ = self.fc1(hidden_states)
        hidden_states = self.activation_fn(fc1_out)
        hidden_states, _ = self.fc2(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class M2M100Encoder(nn.Module):
    """M2M100/NLLB encoder with sinusoidal positional embeddings."""

    def __init__(
        self,
        config: M2M100Config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.embed_tokens = M2M100ScaledWordEmbedding(
            config.vocab_size, config.d_model, embed_scale=embed_scale
        )

        self.embed_positions = M2M100SinusoidalPositionalEmbedding(
            config.max_position_embeddings,
            config.d_model,
            config.pad_token_id,
        )
        self.layers = nn.ModuleList(
            [
                M2M100EncoderLayer(
                    config,
                    cache_config,
                    quant_config,
                    prefix=f"{prefix}.layers.{i}",
                )
                for i in range(config.encoder_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        embed_pos = self.embed_positions(positions)
        embed_pos = embed_pos.to(inputs_embeds.device)

        hidden_states = inputs_embeds + embed_pos

        for layer in self.layers:
            hidden_states = layer(hidden_states=hidden_states)

        hidden_states = self.layer_norm(hidden_states)
        return hidden_states


class M2M100Decoder(nn.Module):
    """M2M100/NLLB decoder with sinusoidal positional embeddings."""

    def __init__(
        self,
        config: M2M100Config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.embed_tokens = M2M100ScaledWordEmbedding(
            config.vocab_size, config.d_model, embed_scale=embed_scale
        )

        self.embed_positions = M2M100SinusoidalPositionalEmbedding(
            config.max_position_embeddings,
            config.d_model,
            config.pad_token_id,
        )
        self.layers = nn.ModuleList(
            [
                M2M100DecoderLayer(
                    config,
                    cache_config,
                    quant_config,
                    prefix=f"{prefix}.layers.{i}",
                )
                for i in range(config.decoder_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        decoder_input_ids: torch.Tensor,
        decoder_positions: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(decoder_input_ids)

        embed_pos = self.embed_positions(decoder_positions)
        embed_pos = embed_pos.to(inputs_embeds.device)

        hidden_states = inputs_embeds + embed_pos

        for layer in self.layers:
            hidden_states = layer(
                decoder_hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
            )

        hidden_states = self.layer_norm(hidden_states)
        return hidden_states

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.embed_tokens(input_ids)


class M2M100Model(BartModel):
    _encoder_cls = M2M100Encoder
    _decoder_cls = M2M100Decoder


class M2M100ProcessingInfo(BartProcessingInfo):
    """Processing info for M2M100 / NLLB models."""

    def get_hf_config(self) -> M2M100Config:
        return self.ctx.get_hf_config(M2M100Config)


class M2M100DummyInputsBuilder(BartDummyInputsBuilder):
    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions] | None = None,
    ) -> MultiModalDataDict:
        if mm_counts.get("text", 0) == 0:
            return {}

        num_text_tokens = self.info.get_hf_config().max_position_embeddings - 2
        return {"text": self.info.get_tokenizer().unk_token * num_text_tokens}


def _get_language_token_id(
    tokenizer: PreTrainedTokenizerBase,
    language: str,
) -> int:
    language_ids = getattr(tokenizer, "lang_code_to_id", None)
    if language_ids is not None:
        if language not in language_ids:
            raise ValueError(f"Unknown language code: {language!r}")
        return language_ids[language]

    language_id = tokenizer.convert_tokens_to_ids(language)
    if language not in FAIRSEQ_LANGUAGE_CODES or language_id == tokenizer.unk_token_id:
        raise ValueError(f"Unknown language code: {language!r}")
    return language_id


class M2M100MultiModalProcessor(BartMultiModalProcessor):
    """Tokenize encoder text with a per-request source language."""

    def create_decoder_prompt(
        self,
        prompt: str | list[int],
        mm_items: MultiModalDataItems,
    ) -> list[int]:
        if isinstance(prompt, str) and prompt:
            return [_get_language_token_id(self.info.get_tokenizer(), prompt)]
        if isinstance(prompt, (list, tuple)):
            return list(prompt)
        return [self.info.get_hf_config().decoder_start_token_id]

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        if "texts" not in hf_data:
            return BatchFeature({})

        tokenizer = self.info.get_tokenizer()
        source = hf_kwargs.get("src_lang", tokenizer.src_lang)
        language_id = _get_language_token_id(tokenizer, source)
        texts = hf_data["texts"]
        tokens = tokenizer.encode(texts[0] if texts else "", add_special_tokens=False)

        # Requests in a batch share a tokenizer but can have different source languages.
        if getattr(tokenizer, "legacy_behaviour", False):
            ids = [*tokens, tokenizer.eos_token_id, language_id]
        else:
            ids = [language_id, *tokens, tokenizer.eos_token_id]

        limit = self.info.get_hf_config().max_position_embeddings
        if len(ids) > limit:
            raise VLLMValidationError(
                f"Encoder input has {len(ids)} tokens, exceeding the limit of {limit}.",
                parameter="prompt",
            )
        return BatchFeature({"encoder_input_ids": torch.tensor([ids])})

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        if mm_items.get_count("text", strict=False) == 0:
            return []

        encoder_input_ids = out_mm_kwargs["text"][0]["encoder_input_ids"].data
        return [
            PromptReplacement(
                modality="text",
                target=[0],
                replacement=[0] * encoder_input_ids.shape[-1],
            )
        ]


def make_nllb_prompt(
    source_text: str,
    src_lang: str,
    tgt_lang: str,
    *,
    tokenizer: PreTrainedTokenizerBase,
) -> dict:
    """Build a translation prompt using the tokenizer returned by LLM.get_tokenizer()."""
    _get_language_token_id(tokenizer, src_lang)
    target_id = _get_language_token_id(tokenizer, tgt_lang)
    return {
        "encoder_prompt": {
            "prompt_token_ids": [],
            "multi_modal_data": {"text": source_text},
            "mm_processor_kwargs": {"src_lang": src_lang},
        },
        "decoder_prompt": {"prompt_token_ids": [target_id]},
    }


@MULTIMODAL_REGISTRY.register_processor(
    M2M100MultiModalProcessor,
    info=M2M100ProcessingInfo,
    dummy_inputs=M2M100DummyInputsBuilder,
)
class M2M100ForConditionalGeneration(nn.Module, SupportsQuant, SupportsMultiModal):
    """NLLB translation using the M2M-100 encoder-decoder architecture."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: M2M100Config = vllm_config.model_config.hf_config
        self.config = config

        self.model = M2M100Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        self.lm_head = ParallelLMHead(config.vocab_size, config.d_model, bias=False)
        self.logits_processor = LogitsProcessor(config.vocab_size, config.vocab_size)

    def get_language_model(self) -> nn.Module:
        return self.model.decoder

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.decoder.embed_tokens(input_ids)

    def embed_multimodal(self, **kwargs) -> MultiModalEmbeddings:
        encoder_inputs = kwargs.get("encoder_input_ids")
        if encoder_inputs is None or len(encoder_inputs) == 0:
            raise ValueError("Missing NLLB encoder input")

        outputs = []
        for ids in encoder_inputs:
            ids = ids.reshape(-1)
            positions = torch.arange(ids.numel(), device=ids.device)
            outputs.append(self.model.encoder(input_ids=ids, positions=positions))
        return outputs

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        encoder_outputs: list[torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        encoder_hidden_states = (
            torch.cat(encoder_outputs, dim=0) if encoder_outputs else None
        )
        return self.model(input_ids, positions, inputs_embeds, encoder_hidden_states)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        shared_embedding_weight: torch.Tensor | None = None
        filtered: list[tuple[str, torch.Tensor]] = []

        for name, loaded_weight in weights:
            if name in (
                "model.shared.weight",
                "model.encoder.embed_tokens.weight",
                "model.decoder.embed_tokens.weight",
                "lm_head.weight",
            ):
                if shared_embedding_weight is None:
                    shared_embedding_weight = loaded_weight
                continue
            filtered.append((name, loaded_weight))

        loader = AutoWeightsLoader(self)
        loaded_params = loader.load_weights(filtered)

        if shared_embedding_weight is not None:
            weight_loader = getattr(
                self.lm_head.weight, "weight_loader", default_weight_loader
            )
            weight_loader(self.lm_head.weight, shared_embedding_weight)

            self.model.encoder.embed_tokens.weight = self.lm_head.weight
            self.model.decoder.embed_tokens.weight = self.lm_head.weight
            loaded_params.update(
                {
                    "model.shared.weight",
                    "model.encoder.embed_tokens.weight",
                    "model.decoder.embed_tokens.weight",
                    "lm_head.weight",
                }
            )

        return loaded_params
