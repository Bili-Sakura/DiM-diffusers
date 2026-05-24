# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import numpy as np
import torch
from diffusers.schedulers.scheduling_dpmsolver_multistep import DPMSolverMultistepScheduler


def stable_diffusion_betas(
    linear_start: float = 0.00085,
    linear_end: float = 0.0120,
    n_timestep: int = 1000,
) -> np.ndarray:
    betas = torch.linspace(linear_start**0.5, linear_end**0.5, n_timestep, dtype=torch.float64) ** 2
    return betas.numpy()


class DiMDPMScheduler(DPMSolverMultistepScheduler):
    """
    DPM-Solver++ scheduler with the Stable Diffusion beta schedule used by DiM checkpoints.
    """

    @classmethod
    def from_dim_defaults(
        cls,
        num_train_timesteps: int = 1000,
        linear_start: float = 0.00085,
        linear_end: float = 0.0120,
        prediction_type: str = "epsilon",
        algorithm_type: str = "dpmsolver++",
        solver_order: int = 2,
    ) -> "DiMDPMScheduler":
        return cls(
            num_train_timesteps=num_train_timesteps,
            trained_betas=stable_diffusion_betas(linear_start, linear_end, num_train_timesteps),
            prediction_type=prediction_type,
            algorithm_type=algorithm_type,
            solver_order=solver_order,
        )
