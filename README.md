# DiM: Diffusion Mamba for Efficient High-Resolution Image Synthesis

Official implementation of [DiM: Diffusion Mamba for Efficient High-Resolution Image Synthesis](https://arxiv.org/abs/2405.14224), refactored for native [Diffusers](https://github.com/huggingface/diffusers) integration.

## Diffusers layout

Model, scheduler, and pipeline code lives under [`src/diffusers`](src/diffusers) (same layout as [NiT-diffusers](https://github.com/Bili-Sakura/NiT-diffusers.git)). Install and import as **`dim_diffusers`** so it does not shadow the Hugging Face `diffusers` package.

| Component | Class |
|-----------|--------|
| Transformer | `DiMTransformer2DModel` |
| Scheduler | `DiMDPMScheduler` |
| Pipeline | `DiMPipeline` |

See [README_DIFFUSERS.md](README_DIFFUSERS.md) for conversion and sampling.

## Quick start

```bash
pip install -e ".[dev]"

python scripts/convert_dim_to_diffusers.py \
  --checkpoint path/to/nnet_ema.pth \
  --output dim-h-diffusers \
  --model-size dim-h

python scripts/sample_dim.py --model dim-h-diffusers --class-label 207
```

## Dependencies

- PyTorch
- [diffusers](https://github.com/huggingface/diffusers) ≥ 0.30.1
- [mamba-ssm](https://github.com/state-spaces/mamba) and `causal-conv1d` (CUDA build recommended)

## Citation

```bibtex
@misc{teng2024dim,
      title={DiM: Diffusion Mamba for Efficient High-Resolution Image Synthesis},
      author={Yao Teng and Yue Wu and Han Shi and Xuefei Ning and Guohao Dai and Yu Wang and Zhenguo Li and Xihui Liu},
      year={2024},
      eprint={2405.14224},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```
