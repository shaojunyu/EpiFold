"""Focused unit tests for inter-chromosomal model components."""

import torch

from epifold.model.cross_attn import CrossAttentionTower


def test_cross_attention_preserves_stream_shapes():
    tower = CrossAttentionTower(
        n_blocks=2,
        d_model=16,
        n_heads=4,
        dropout=0.0,
        ff_dropout=0.0,
    )
    stream1 = torch.randn(2, 7, 16)
    stream2 = torch.randn(2, 5, 16)

    output1, output2 = tower(stream1, stream2)

    assert output1.shape == stream1.shape
    assert output2.shape == stream2.shape
    assert torch.isfinite(output1).all()
    assert torch.isfinite(output2).all()


def test_patch_hotspot_detector_selects_one_compact_patch():
    from epifold.lighting import EpiFoldLightning

    module = object.__new__(EpiFoldLightning)
    torch.nn.Module.__init__(module)
    module.train_params = {
        "hotspot_patch_size": 5,
        "target_normalization": "log2",
        "hotspot_min_center_mean": 10.0,
        "hotspot_min_target": 3.4594316,
        "hotspot_min_pixels": 3,
        "hotspot_min_span": 2,
        "hotspot_cardinal_enrichment": 1.5,
    }

    target = torch.full((1, 1, 30, 30), 1.0)
    target[:, :, 13:18, 13:18] = 3.6
    mask, centers = module._patch_hotspot_mask(target)

    assert centers.item() == 1
    assert mask.sum().item() == 25
    assert mask[:, :, 13:18, 13:18].all()


def test_patch_hotspot_detector_handles_empty_target():
    from epifold.lighting import EpiFoldLightning

    module = object.__new__(EpiFoldLightning)
    torch.nn.Module.__init__(module)
    module.train_params = {
        "hotspot_patch_size": 5,
        "target_normalization": "log2",
        "hotspot_min_center_mean": 10.0,
        "hotspot_min_target": 3.4594316,
        "hotspot_min_pixels": 3,
        "hotspot_min_span": 2,
        "hotspot_cardinal_enrichment": 1.5,
    }

    mask, centers = module._patch_hotspot_mask(torch.zeros(1, 1, 30, 30))

    assert centers.item() == 0
    assert not mask.any()
