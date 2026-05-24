# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor

from ...models.transformers.transformer_dim import DiMTransformer2DModel
from ...schedulers.scheduling_dim_dpm import DiMDPMScheduler


@dataclass
class DiMPipelineOutput(ImagePipelineOutput):
    pass


class DiMPipeline(DiffusionPipeline):
    r"""
    Class-conditional latent diffusion pipeline for DiM (Diffusion Mamba) models.

    Parameters:
        transformer ([`DiMTransformer2DModel`]):
            DiM transformer backbone operating on VAE latents.
        scheduler ([`DiMDPMScheduler`]):
            DPM-Solver++ scheduler with the DiM beta schedule.
        vae ([`AutoencoderKL`], *optional*):
            Variational autoencoder for decoding latents to RGB images.
    """

    model_cpu_offload_seq = "transformer->vae"
    _optional_components = ["vae"]

    def __init__(
        self,
        transformer: DiMTransformer2DModel,
        scheduler: DiMDPMScheduler,
        vae=None,
        id2label: Optional[Dict[Union[int, str], str]] = None,
    ):
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler, vae=vae)
        self.image_processor = VaeImageProcessor()
        self._id2label = self._normalize_id2label(id2label)
        self.labels = self._build_label2id(self._id2label)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        try:
            return super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        except Exception:
            base_path = Path(pretrained_model_name_or_path)
            transformer_path = base_path / "transformer"
            if not transformer_path.exists():
                transformer_path = base_path
            transformer = DiMTransformer2DModel.from_pretrained(str(transformer_path), **kwargs)
            try:
                scheduler = DiMDPMScheduler.from_pretrained(str(base_path / "scheduler"))
            except Exception:
                scheduler = DiMDPMScheduler.from_dim_defaults()
            vae = None
            vae_path = base_path / "vae"
            if vae_path.exists():
                from diffusers import AutoencoderKL

                vae = AutoencoderKL.from_pretrained(str(vae_path), **kwargs)
            id2label = cls._read_id2label_from_model_index(str(base_path))
            return cls(transformer=transformer, scheduler=scheduler, vae=vae, id2label=id2label)

    @staticmethod
    def _normalize_id2label(id2label: Optional[Dict[Union[int, str], str]]) -> Dict[int, str]:
        if not id2label:
            return {}
        return {int(key): value for key, value in id2label.items()}

    @staticmethod
    def _read_id2label_from_model_index(variant_path: Optional[str]) -> Dict[int, str]:
        if not variant_path:
            return {}
        model_index_path = Path(variant_path).resolve() / "model_index.json"
        if not model_index_path.exists():
            return {}
        raw = json.loads(model_index_path.read_text(encoding="utf-8"))
        id2label = raw.get("id2label")
        if not isinstance(id2label, dict):
            return {}
        return {int(key): value for key, value in id2label.items()}

    @staticmethod
    def _build_label2id(id2label: Dict[int, str]) -> Dict[str, int]:
        label2id: Dict[str, int] = {}
        for class_id, value in id2label.items():
            for synonym in value.split(","):
                synonym = synonym.strip()
                if synonym:
                    label2id[synonym] = int(class_id)
        return dict(sorted(label2id.items()))

    def get_label_ids(self, label: Union[str, List[str]]) -> List[int]:
        if isinstance(label, str):
            label = [label]
        missing = [item for item in label if item not in self.labels]
        if missing:
            raise ValueError(f"Unknown label(s): {missing}")
        return [self.labels[item] for item in label]

    def _normalize_class_labels(
        self,
        class_labels: Union[int, str, List[Union[int, str]], torch.LongTensor],
        batch_size: int,
    ) -> torch.LongTensor:
        if torch.is_tensor(class_labels):
            return class_labels.to(device=self._execution_device, dtype=torch.long).reshape(-1)

        if isinstance(class_labels, int):
            class_label_ids = [class_labels]
        elif isinstance(class_labels, str):
            class_label_ids = self.get_label_ids(class_labels)
        elif class_labels and isinstance(class_labels[0], str):
            class_label_ids = self.get_label_ids(class_labels)
        else:
            class_label_ids = list(class_labels)

        if len(class_label_ids) == 1 and batch_size > 1:
            class_label_ids = class_label_ids * batch_size
        return torch.tensor(class_label_ids, device=self._execution_device, dtype=torch.long).reshape(-1)

    def _get_unconditional_id(self) -> int:
        num_classes = getattr(self.transformer.config, "num_embeds_ada_norm", 1000)
        return int(num_classes)

    @torch.inference_mode()
    def __call__(
        self,
        class_labels: Union[int, str, List[Union[int, str]], torch.LongTensor],
        height: int = 256,
        width: int = 256,
        num_inference_steps: int = 50,
        guidance_scale: float = 0.4,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        output_type: str = "pil",
        return_dict: bool = True,
    ):
        batch_size = 1
        if torch.is_tensor(class_labels):
            batch_size = class_labels.shape[0]
        elif isinstance(class_labels, list):
            batch_size = len(class_labels)

        class_labels = self._normalize_class_labels(class_labels, batch_size)
        batch_size = class_labels.shape[0]

        latent_channels = int(self.transformer.config.in_channels)
        sample_size = int(self.transformer.config.sample_size)
        if latents is None:
            latents = randn_tensor(
                (batch_size, latent_channels, sample_size, sample_size),
                generator=generator,
                device=self._execution_device,
                dtype=self.transformer.dtype,
            )
        else:
            latents = latents.to(device=self._execution_device, dtype=self.transformer.dtype)

        self.scheduler.set_timesteps(num_inference_steps, device=self._execution_device)
        do_cfg = guidance_scale > 0

        for timestep in self.scheduler.timesteps:
            latent_model_input = torch.cat([latents, latents], dim=0) if do_cfg else latents
            timestep_tensor = timestep.expand(latent_model_input.shape[0])
            if do_cfg:
                class_input = torch.cat(
                    [
                        torch.full_like(class_labels, self._get_unconditional_id()),
                        class_labels,
                    ],
                    dim=0,
                )
            else:
                class_input = class_labels

            model_output = self.transformer(
                latent_model_input,
                timestep=timestep_tensor,
                class_labels=class_input,
                return_dict=True,
            ).sample

            if do_cfg:
                noise_pred_uncond, noise_pred_cond = model_output.chunk(2)
                model_output = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

            latents = self.scheduler.step(model_output, timestep, latents, return_dict=False)[0]

        if output_type == "latent" or self.vae is None:
            image = latents
        else:
            scaling_factor = getattr(self.vae.config, "scaling_factor", 0.18215)
            latents = latents / scaling_factor
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        if not return_dict:
            return (image,)
        return DiMPipelineOutput(images=image)
