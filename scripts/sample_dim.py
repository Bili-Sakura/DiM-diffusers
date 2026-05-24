#!/usr/bin/env python3
# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import argparse
import importlib.util
import sys
from pathlib import Path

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

from diffusers import AutoencoderKL
from dim_diffusers.pipelines.dim import DiMPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Sample images from a converted DiM Diffusers checkpoint.")
    parser.add_argument("--model", required=True, help="Converted Diffusers model directory.")
    parser.add_argument("--class-label", type=int, default=207)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="sample.png")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = Path(args.model)
    pipe = DiMPipeline.from_pretrained(str(model_dir), torch_dtype=torch.float32)
    if pipe.vae is None:
        vae_path_file = model_dir / "vae_pretrained_model_name_or_path.txt"
        if vae_path_file.exists():
            vae_id = vae_path_file.read_text(encoding="utf-8").strip()
            pipe.vae = AutoencoderKL.from_pretrained(vae_id, torch_dtype=torch.float32)
    pipe.to(args.device)

    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    result = pipe(
        class_labels=args.class_label,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
    )
    result.images[0].save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
