import copy
from pathlib import Path

import pytest
import torch
import yaml

from molai.models.relative_rollout import (
    RelativeImageRolloutCloud, build_fresh_token_relative_models, restore_token_relative_models,
)
from test_navigation_training_setup import small_config


@pytest.mark.parametrize("width", [64, 128])
def test_full_width_reaches_every_generation_and_ms_component_and_restores(width):
    config = small_config()
    config["model"].update(fullres_dim=width, condition_dim=width, noise_token_dim=width,
                            refine_depth=8, refine_gate_init=.1)
    config["spectrum_encoder"]["peak_position_dim"] = width
    config["relative_image_rollout"] = {
        "conditional_gaussian_tokens": True, "gaussian_ms_dim": width,
        "ms_token_dim": width, "ms_heads": 4, "level_embedding": True,
    }
    original = copy.deepcopy(config)
    cloud, encoder, audit = build_fresh_token_relative_models(config, 3, gradient_checkpointing=True)
    assert config == original
    assert cloud.dim == cloud.noise_token_dim == width
    assert audit["ms_token_dim"] == width and audit["loaded_parameter_tensors"] == 0
    assert cloud.condition_blocks[0].attention.kdim == width
    assert cloud.condition_blocks[0].attention.vdim == width
    assert cloud.random_token_controller.ms_projection.in_features == width
    assert cloud.random_token_controller.mean_head.out_features == width
    assert cloud.random_token_controller.scale_head.out_features == width
    assert cloud.level_conditioner.dim == width
    assert cloud.level_conditioner.mlp[-1].out_features == 9 * 2 * width
    assert encoder.peak_embedding.slope.embedding_dim == width
    assert encoder.peak_embedding.intercept_table.embedding_dim == width
    assert encoder.output[-1].out_features == width
    peaks = torch.tensor([[[[1., .4], [2., .7], [3., .2], [4., 1.]]]])
    tokens, mask = encoder.forward_ragged_tokens(
        peaks[:, 0], torch.ones(1, 4, dtype=torch.bool), torch.tensor([0]),
        torch.tensor([0]), torch.zeros(1, 3), torch.ones(1), 1)
    assert tokens.shape[-1] == width
    fields = RelativeImageRolloutCloud(cloud)(
        torch.randn(1, 1, 4, 4), tokens, condition_mask=mask, steps=2, random_samples=2,
        current_levels=torch.tensor([[64, 63]]))
    fields.square().mean().backward()
    assert torch.isfinite(fields).all() and fields.shape == (1, 2, 3, 1, 4, 4)
    assert cloud.refine_blocks[7].attention_gate.grad is not None
    assert encoder.peak_embedding.slope.weight.grad is not None
    checkpoint = {"config": config, "cloud": cloud.state_dict(), "condition_encoder": encoder.state_dict()}
    restored, ms, restored_audit = restore_token_relative_models(checkpoint, 3, gradient_checkpointing=False)
    assert restored_audit["all_loaded_tensors_identical"]
    assert restored.dim == ms.output[-1].out_features == width


def test_mismatched_gaussian_and_ms_width_is_rejected():
    config = small_config()
    config["relative_image_rollout"] = {
        "conditional_gaussian_tokens": True, "ms_token_dim": 128, "gaussian_ms_dim": 64,
    }
    with pytest.raises(ValueError, match="MS width must match"):
        build_fresh_token_relative_models(config, 3)


def test_comparison_configs_vary_width_without_changing_token_counts_or_objective():
    root = Path(__file__).resolve().parents[1] / "configs"
    small = yaml.safe_load((root / "model_width64.yaml").read_text())
    large = yaml.safe_load((root / "model_width128.yaml").read_text())
    expected = copy.deepcopy(small)
    expected["model"].update(fullres_dim=128, condition_dim=128, noise_token_dim=128)
    expected["spectrum_encoder"]["peak_position_dim"] = 128
    assert large == expected
    phase_small = yaml.safe_load((root / "navigation_width64.yaml").read_text())
    phase_large = yaml.safe_load((root / "navigation_width128.yaml").read_text())
    assert phase_large == {**phase_small, "gaussian_ms_dim": 128, "ms_token_dim": 128}
    assert large["model"]["noise_token_count"] == 64
    assert large["cloud_matching"]["noise_schedule"]["levels"] == 64
    assert phase_large["smiles_dim"] == 256  # Separate auxiliary head held fixed by default.
