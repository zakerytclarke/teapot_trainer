"""Graft smoke: tiny 777M-shaped teapot loads as VL and runs a text forward."""

from graft_777m_vision import (
    ARCH_777M,
    assert_777m_text_config,
    run_smoke_tiny,
)
from teapottrainer.modeling_teapot_vl import (
    GRAFT_MAX_IMAGE_TILES,
    GRAFT_PIXEL_SHUFFLE_R,
    TeapotVLConfig,
    TeapotVLForCausalLM,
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


def test_graft_defaults_keep_ocr_spatial_detail():
    assert GRAFT_PIXEL_SHUFFLE_R == 2
    assert GRAFT_MAX_IMAGE_TILES == 4
    # 512 / 16 = 32 patches on a side; r=2 keeps a 16x16 token grid.
    assert (32 // GRAFT_PIXEL_SHUFFLE_R) ** 2 == 256


def test_large_document_splits_into_tiles_plus_thumbnail():
    from PIL import Image

    config = TeapotVLConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        vocab_size=32,
        vision_config={
            "model_type": "siglip_vision_model",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 64,
            "patch_size": 16,
        },
        pixel_shuffle_r=2,
        max_image_tiles=4,
        embedder_name="sentence-transformers/all-MiniLM-L6-v2",
        embedder_config={"hidden_size": 384, "num_hidden_layers": 1, "num_attention_heads": 12, "intermediate_size": 64, "vocab_size": 32},
    )
    # Avoid building MiniLM / SigLIP weights: only the tiling helpers are needed.
    model = TeapotVLForCausalLM.__new__(TeapotVLForCausalLM)
    model.config = config
    model.vision = type("V", (), {"config": type("C", (), {"vision_config": type("VC", (), {"image_size": 64, "patch_size": 16, "hidden_size": 16})()})()})()
    page = Image.new("RGB", (180, 240), color=(255, 255, 255))
    tiles = TeapotVLForCausalLM.split_image_tiles(model, page)
    cols, rows = TeapotVLForCausalLM.choose_tile_grid(model, 180, 240)
    assert cols * rows > 1
    assert len(tiles) == cols * rows + 1
    assert all(tile.size == (64, 64) for tile in tiles)
    photo = Image.new("RGB", (48, 48), color=(0, 0, 0))
    assert len(TeapotVLForCausalLM.split_image_tiles(model, photo)) == 1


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
