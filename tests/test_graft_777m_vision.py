"""Graft smoke: tiny 777M-shaped teapot loads as VL and runs a text forward."""

from graft_777m_vision import (
    ARCH_777M,
    assert_777m_text_config,
    run_smoke_tiny,
)
from teapottrainer.modeling_teapot import TeapotConfig


def test_locked_777m_shape_is_the_graft_source():
    assert ARCH_777M["hidden_size"] == 1536
    assert ARCH_777M["num_hidden_layers"] == 25
    assert ARCH_777M["num_attention_heads"] == 12
    assert ARCH_777M["num_key_value_heads"] == 3
    assert ARCH_777M["intermediate_size"] == 4608
    assert ARCH_777M["vocab_size"] == 49152
    assert ARCH_777M["head_dim"] == 128


def test_assert_rejects_the_old_16x768_shape():
    config = TeapotConfig(
        hidden_size=768,
        num_hidden_layers=16,
        num_attention_heads=12,
        num_key_value_heads=4,
        intermediate_size=2048,
        vocab_size=49152,
        embedder_name="teapotai/teapotembedding",
        embedder_config={"hidden_size": 768},
    )
    try:
        assert_777m_text_config(config)
    except SystemExit as exc:
        assert "locked 777M" in str(exc)
    else:
        raise AssertionError("16x768 teapot should not pass the 777M graft check")


def test_smoke_tiny_graft_reloads_and_runs_text_forward(tmp_path):
    output = tmp_path / "grafted"
    result = run_smoke_tiny(output, seed=0)
    assert result["model_type"] == "TeapotVLForCausalLM"
    assert result["pixel_shuffle_r"] == 2
    assert result["num_image_tokens"] == 4
    assert result["image_token_id"] is not None
    assert result["loss"] == result["loss"]  # finite, not NaN
    assert (output / "modeling_teapot_vl.py").is_file()
    assert (output / "modeling_teapot.py").is_file()
    assert (output / "model.safetensors").is_file()

    from transformers import AutoModelForCausalLM
    import torch

    model = AutoModelForCausalLM.from_pretrained(output, dtype=torch.float32, trust_remote_code=True)
    assert not any(param.requires_grad for param in model.vision.parameters())
    assert not any(param.requires_grad for param in model.embedder.parameters())
    assert any(param.requires_grad for param in model.vision_projector.parameters())
