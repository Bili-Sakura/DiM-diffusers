import pytest

torch = pytest.importorskip("torch")
from dim_diffusers.schedulers import DiMDPMScheduler


def test_dim_scheduler_defaults():
    scheduler = DiMDPMScheduler.from_dim_defaults()
    scheduler.set_timesteps(10)
    assert len(scheduler.timesteps) == 10


def test_dim_transformer_forward_latents():
    pytest.importorskip("mamba_ssm")
    from dim_diffusers.models.transformers import DiMTransformer2DModel

    model = DiMTransformer2DModel(
        attention_head_dim=64,
        num_attention_heads=2,
        num_layers=2,
        in_channels=4,
        out_channels=4,
        num_embeds_ada_norm=10,
        sample_size=8,
        patch_size=2,
        norm_type="ada_norm_single",
        mamba_d_state=8,
        mamba_d_conv=3,
        mamba_expand=2,
        is_uconnect=False,
        no_ff=True,
        use_a4m_adapter=False,
        is_extra_tokens=True,
        encoder_start_blk_id=0,
        num_2d_enc_dec_layers=0,
        use_pad_token=False,
        use_conv1d=False,
        rms=False,
    )
    latents = torch.randn(2, 4, 8, 8)
    timesteps = torch.tensor([999, 500])
    class_labels = torch.tensor([1, 2])

    output = model(latents, timestep=timesteps, class_labels=class_labels, return_dict=True)

    assert output.sample.shape == latents.shape
