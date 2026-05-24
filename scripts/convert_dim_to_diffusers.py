#!/usr/bin/env python3
# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _register_dim_diffusers_package() -> None:
    if "dim_diffusers" in sys.modules:
        return
    package_root = REPO_ROOT / "src" / "diffusers"
    spec = importlib.util.spec_from_file_location(
        "dim_diffusers",
        package_root / "__init__.py",
        submodule_search_locations=[str(package_root)],
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["dim_diffusers"] = module
    spec.loader.exec_module(module)


_register_dim_diffusers_package()

try:
    from safetensors.torch import save_file as safe_save_file
except Exception:  # pragma: no cover
    safe_save_file = None

from dim_diffusers.models.embeddings.checkpoint import load_pretrained_dim_weights
from dim_diffusers.models.embeddings.init_weights import init_embedders
from dim_diffusers.models.transformers import DiMTransformer2DModel
from dim_diffusers.schedulers import DiMDPMScheduler

MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "dim-s": {
        "attention_head_dim": 512,
        "num_attention_heads": 1,
        "num_layers": 25,
        "in_channels": 3,
        "out_channels": 3,
        "num_embeds_ada_norm": 10,
        "sample_size": 32,
        "patch_size": 2,
        "activation_fn": "gelu-approximate",
        "attention_bias": True,
        "norm_elementwise_affine": False,
        "norm_type": "ada_norm_single",
        "mamba_d_state": 16,
        "mamba_d_conv": 3,
        "mamba_expand": 2,
        "use_bidirectional_rnn": False,
        "mamba_type": "enc",
        "nested_order": 0,
        "is_uconnect": True,
        "no_ff": True,
        "use_conv1d": True,
        "is_extra_tokens": True,
        "rms": True,
        "use_pad_token": True,
        "use_a4m_adapter": True,
        "drop_path_rate": 0.0,
        "encoder_start_blk_id": 1,
        "kv_as_one_token_idx": -1,
        "num_2d_enc_dec_layers": 6,
        "pad_token_schedules": ["dec_split", "lateral"],
        "is_absorb": False,
        "use_adapter_modules": True,
        "sequence_schedule": "dilated",
        "sub_sequence_schedule": ["reverse_single", "layerwise_cross"],
        "pos_encoding_type": "learnable",
        "scan_pattern_len": 3,
        "is_align_exchange_q_kv": False,
        "is_random_patterns": False,
    },
    "dim-h": {
        "attention_head_dim": 1536,
        "num_attention_heads": 1,
        "num_layers": 49,
        "in_channels": 4,
        "out_channels": 4,
        "num_embeds_ada_norm": 1000,
        "sample_size": 32,
        "patch_size": 2,
        "activation_fn": "gelu-approximate",
        "attention_bias": True,
        "norm_elementwise_affine": False,
        "norm_type": "ada_norm_single",
        "mamba_d_state": 16,
        "mamba_d_conv": 3,
        "mamba_expand": 2,
        "use_bidirectional_rnn": False,
        "mamba_type": "enc",
        "nested_order": 0,
        "is_uconnect": True,
        "no_ff": True,
        "use_conv1d": True,
        "is_extra_tokens": True,
        "rms": True,
        "use_pad_token": True,
        "use_a4m_adapter": True,
        "drop_path_rate": 0.0,
        "encoder_start_blk_id": 1,
        "kv_as_one_token_idx": -1,
        "num_2d_enc_dec_layers": 6,
        "pad_token_schedules": ["dec_split", "lateral"],
        "is_absorb": False,
        "use_adapter_modules": True,
        "sequence_schedule": "dilated",
        "sub_sequence_schedule": ["reverse_single", "layerwise_cross"],
        "pos_encoding_type": "learnable",
        "scan_pattern_len": 3,
        "is_align_exchange_q_kv": False,
        "is_random_patterns": False,
    },
    "dim-l": {
        "attention_head_dim": 64,
        "num_attention_heads": 16,
        "num_layers": 49,
        "in_channels": 4,
        "out_channels": 4,
        "num_embeds_ada_norm": 1000,
        "sample_size": 32,
        "patch_size": 2,
        "activation_fn": "gelu-approximate",
        "attention_bias": True,
        "norm_elementwise_affine": False,
        "norm_type": "ada_norm_single",
        "mamba_d_state": 16,
        "mamba_d_conv": 3,
        "mamba_expand": 2,
        "use_bidirectional_rnn": False,
        "mamba_type": "enc",
        "nested_order": 0,
        "is_uconnect": True,
        "no_ff": True,
        "use_conv1d": True,
        "is_extra_tokens": True,
        "rms": True,
        "use_pad_token": True,
        "use_a4m_adapter": True,
        "drop_path_rate": 0.0,
        "encoder_start_blk_id": 1,
        "kv_as_one_token_idx": -1,
        "num_2d_enc_dec_layers": 6,
        "pad_token_schedules": ["dec_split", "lateral"],
        "is_absorb": False,
        "use_adapter_modules": True,
        "sequence_schedule": "dilated",
        "sub_sequence_schedule": ["reverse_single", "layerwise_cross"],
        "pos_encoding_type": "learnable",
        "scan_pattern_len": 3,
        "is_align_exchange_q_kv": False,
        "is_random_patterns": False,
    },
}


def _save_config(output_dir: Path, config: Dict[str, Any]):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, sort_keys=True)
        file.write("\n")


def _save_weights(output_dir: Path, state_dict: Dict[str, torch.Tensor], safe_serialization: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    if safe_serialization:
        if safe_save_file is None:
            raise ImportError("Install safetensors or pass --no-safe-serialization.")
        safe_save_file(state_dict, str(output_dir / "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
    else:
        torch.save(state_dict, output_dir / "diffusion_pytorch_model.bin")


def _write_model_index(output_dir: Path, vae: str | None):
    model_index = {
        "_class_name": "DiMPipeline",
        "_diffusers_version": "0.30.1",
        "scheduler": ["diffusers", "DiMDPMScheduler"],
        "transformer": ["diffusers", "DiMTransformer2DModel"],
    }
    if vae is not None:
        model_index["vae"] = ["diffusers", "AutoencoderKL"]
    with open(output_dir / "model_index.json", "w", encoding="utf-8") as file:
        json.dump(model_index, file, indent=2, sort_keys=True)
        file.write("\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert original DiM checkpoints to a Diffusers pipeline directory.")
    parser.add_argument("--checkpoint", required=True, help="Path to nnet_ema.pth or compatible checkpoint.")
    parser.add_argument("--output", required=True, help="Output Diffusers model directory.")
    parser.add_argument("--model-size", choices=sorted(MODEL_PRESETS), default="dim-h")
    parser.add_argument("--vae", default="stabilityai/sd-vae-ft-ema")
    parser.add_argument("--copy-vae", default=None, help="Optional local VAE directory to copy into output/vae.")
    parser.add_argument("--safe-serialization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check-load", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output)
    transformer_dir = output_dir / "transformer"
    scheduler_dir = output_dir / "scheduler"

    config = {"_class_name": "DiMTransformer2DModel", **MODEL_PRESETS[args.model_size]}
    model = DiMTransformer2DModel(**MODEL_PRESETS[args.model_size])
    init_embedders(model)
    model, unmatched = load_pretrained_dim_weights(model, args.checkpoint)
    if args.check_load and unmatched:
        print("Unmatched keys after conversion:", unmatched[:20], "...")
        raise SystemExit(1)

    _save_config(transformer_dir, config)
    _save_weights(transformer_dir, model.state_dict(), args.safe_serialization)

    scheduler = DiMDPMScheduler.from_dim_defaults()
    scheduler.save_pretrained(scheduler_dir)

    if args.copy_vae is not None:
        target_vae_dir = output_dir / "vae"
        if target_vae_dir.exists():
            shutil.rmtree(target_vae_dir)
        shutil.copytree(args.copy_vae, target_vae_dir)
    elif args.vae:
        with open(output_dir / "vae_pretrained_model_name_or_path.txt", "w", encoding="utf-8") as file:
            file.write(args.vae + os.linesep)

    _write_model_index(output_dir, args.vae)
    print(f"Saved Diffusers-style DiM pipeline to {output_dir}")


if __name__ == "__main__":
    main()
