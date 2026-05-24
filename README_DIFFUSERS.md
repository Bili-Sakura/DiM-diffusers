DiM Diffusers integration
=========================

This repository provides native [Diffusers](https://github.com/huggingface/diffusers) integration for **DiM: Diffusion Mamba for Efficient High-Resolution Image Synthesis**. The implementation lives under [`src/diffusers`](src/diffusers) (for upstream copy) and is installed as the Python package **`dim_diffusers`** to avoid clashing with Hugging Face's `diffusers` distribution.

Layout (mirrors [NiT-diffusers](https://github.com/Bili-Sakura/NiT-diffusers.git)):

| Path | Class |
|------|--------|
| `src/diffusers/models/transformers/transformer_dim.py` | `DiMTransformer2DModel` |
| `src/diffusers/schedulers/scheduling_dim_dpm.py` | `DiMDPMScheduler` |
| `src/diffusers/pipelines/dim/pipeline_dim.py` | `DiMPipeline` |

Install
-------

```bash
pip install -e ".[dev]"
```

Convert a checkpoint
--------------------

```bash
python scripts/convert_dim_to_diffusers.py \
  --checkpoint path/to/nnet_ema.pth \
  --output dim-h-diffusers \
  --model-size dim-h \
  --check-load
```

Model sizes: `dim-s`, `dim-l`, `dim-h`.

Sample
------

```bash
python scripts/sample_dim.py \
  --model dim-h-diffusers \
  --class-label 207 \
  --num-inference-steps 50 \
  --guidance-scale 0.4
```

Upstreaming
-----------

Copy the tree under `src/diffusers` into `huggingface/diffusers` and register the classes in Diffusers' lazy import tables.
