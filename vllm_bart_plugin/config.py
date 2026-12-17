"""vLLM config hooks for BART-family models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import vllm.config.vllm as vllm_config_module
from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    VerifyAndUpdateConfig,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


BART_ARCHITECTURES = (
    "BartForConditionalGeneration",
    "Florence2ForConditionalGeneration",
)
ENCODER_DECODER_ARCHITECTURES = (*BART_ARCHITECTURES, "M2M100ForConditionalGeneration")


class BartMRV2Config(VerifyAndUpdateConfig):
    """Require MRV2 for BART-family architectures."""

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        # vLLM 0.34 removed the flag along with Model Runner V1.
        if not getattr(vllm_config, "use_v2_model_runner", True):
            raise ValueError(
                "BART-family models require the V2 model runner. "
                "Unset VLLM_USE_V2_MODEL_RUNNER or set it to 1."
            )


def register_bart_config() -> None:
    """Register BART-family config hooks and default MRV2 selection."""
    for architecture in ENCODER_DECODER_ARCHITECTURES:
        MODELS_CONFIG_MAP[architecture] = BartMRV2Config

    current = getattr(
        vllm_config_module, "DEFAULT_V2_MODEL_RUNNER_ARCHITECTURES", None
    )
    if current is None:
        # vLLM 0.31+ selects MRV2 by default for every architecture.
        return
    vllm_config_module.DEFAULT_V2_MODEL_RUNNER_ARCHITECTURES = frozenset(
        (*current, *ENCODER_DECODER_ARCHITECTURES)
    )
    defaults = getattr(
        vllm_config_module,
        "default_v2_model_runner_architectures",
        None,
    )
    if defaults is not None:
        defaults.cache_clear()
