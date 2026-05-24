# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import torch

from .init_weights import pos_embed_inteplot


def _clean_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    prefixes = ("model.", "module.", "nnet.", "transformer.")
    for key, value in state_dict.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


def load_checkpoint_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state_dict, dict):
        for key in ("state_dict", "model", "module", "nnet"):
            if key in state_dict and isinstance(state_dict[key], dict):
                state_dict = state_dict[key]
                break
    return _clean_state_dict(state_dict)


def load_pretrained_dim_weights(
    model: torch.nn.Module,
    checkpoint_path: str,
) -> Tuple[torch.nn.Module, List[str]]:
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        return model, []

    pretrained_dict = load_checkpoint_state_dict(checkpoint_path)
    current_model_dict = model.state_dict()
    new_state_dict = {}
    unmatched_module_names: List[str] = []

    for key in current_model_dict.keys():
        mapped_k = key
        if mapped_k not in pretrained_dict:
            unmatched_module_names.append(key)
            continue

        if current_model_dict[key].size() != pretrained_dict[mapped_k].size():
            if "additional_embed" in mapped_k:
                extra_len = getattr(model, "extra_len", 0)
                pretrained_pos_embed = pos_embed_inteplot(
                    current_model_dict[key],
                    pretrained_dict[mapped_k],
                    extra_len=extra_len,
                )
                new_state_dict[key] = pretrained_pos_embed
            elif "pos_embed.proj.weight" in mapped_k:
                new_conv_kernel = current_model_dict[key]
                old_conv_kernel = pretrained_dict[mapped_k][..., 0, 0].unsqueeze(-1).unsqueeze(-1)
                new_state_dict[key] = old_conv_kernel.expand_as(new_conv_kernel).to(current_model_dict[key].dtype)
            elif "proj_out_2" in mapped_k:
                w = pretrained_dict[mapped_k]
                new_patch_size = model.patch_size
                out_channels = model.out_channels
                inner_dim = model.inner_dim
                if "weight" in mapped_k:
                    old_patch_size = int((w.shape[0] // out_channels) ** 0.5)
                    w = w.reshape(old_patch_size, old_patch_size, out_channels, inner_dim)
                    w = w[0, 0].unsqueeze(0).unsqueeze(0)
                    w = w.expand(new_patch_size, new_patch_size, out_channels, inner_dim)
                    w = w.reshape(new_patch_size**2 * out_channels, inner_dim)
                else:
                    old_patch_size = int((w.shape[0] // out_channels) ** 0.5)
                    w = w.reshape(old_patch_size, old_patch_size, out_channels)
                    w = w[0, 0].unsqueeze(0).unsqueeze(0)
                    w = w.expand(new_patch_size, new_patch_size, out_channels)
                    w = w.reshape(new_patch_size**2 * out_channels)
                new_state_dict[key] = w.to(current_model_dict[key].dtype)
            else:
                unmatched_module_names.append(key)
        else:
            new_state_dict[key] = pretrained_dict[mapped_k]

    model.load_state_dict(new_state_dict, strict=False)
    return model, unmatched_module_names
