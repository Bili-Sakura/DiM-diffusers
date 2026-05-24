# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from typing import TYPE_CHECKING

__all__ = [
    "DiMTransformer2DModel",
    "DiMTransformer2DModelOutput",
    "DiMPipeline",
    "DiMPipelineOutput",
    "DiMDPMScheduler",
    "stable_diffusion_betas",
]

if TYPE_CHECKING:
    from .models.transformers import DiMTransformer2DModel, DiMTransformer2DModelOutput
    from .pipelines.dim import DiMPipeline, DiMPipelineOutput
    from .schedulers import DiMDPMScheduler, stable_diffusion_betas


def __getattr__(name: str):
    if name in ("DiMTransformer2DModel", "DiMTransformer2DModelOutput"):
        from .models.transformers import DiMTransformer2DModel, DiMTransformer2DModelOutput

        return DiMTransformer2DModel if name == "DiMTransformer2DModel" else DiMTransformer2DModelOutput
    if name in ("DiMPipeline", "DiMPipelineOutput"):
        from .pipelines.dim import DiMPipeline, DiMPipelineOutput

        return DiMPipeline if name == "DiMPipeline" else DiMPipelineOutput
    if name in ("DiMDPMScheduler", "stable_diffusion_betas"):
        from .schedulers import DiMDPMScheduler, stable_diffusion_betas

        return DiMDPMScheduler if name == "DiMDPMScheduler" else stable_diffusion_betas
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
