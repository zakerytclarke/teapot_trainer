"""Vision-graft SFT recipe stays on the 777M graft and a caller-chosen folder."""

from recipes.train_777m_vision_graft_sft import (
    INIT_REVISION,
    MIX_M,
    OUTPUT_DIR,
    TOKEN_BUDGET,
    build_config,
    build_mix,
    parse_args,
)
from teapottrainer.datasets import CHARTQA, COCO_CAPTIONS, TEXTVQA


VISION = {id(CHARTQA), id(TEXTVQA), id(COCO_CAPTIONS)}


def test_parse_args_takes_output_directory():
    args = parse_args(
        [
            "--checkpoint",
            "teapotai/teapot1large",
            "--revision",
            "vision-graft",
            "--output",
            "/tmp/teapot-777m-vision-graft-sft-jan2",
        ]
    )
    assert args.revision == INIT_REVISION
    assert args.output == "/tmp/teapot-777m-vision-graft-sft-jan2"


def test_mix_covers_assistant_and_ocr_skills():
    mix = build_mix()
    total = sum(spec.target_tokens for spec in mix)
    assert total == TOKEN_BUDGET == 60_000_000
    vision = sum(spec.target_tokens for spec in mix if id(spec.source) in VISION)
    assert vision == 15_000_000
    assert MIX_M["rewrite"] > 0
    assert MIX_M["ultrachat"] > 0
    assert MIX_M["textvqa"] > 0


def test_trainer_honors_output_dir(tmp_path):
    from teapottrainer import TeapotTrainer, TrainingConfig

    target = tmp_path / "vision-graft-sft"
    trainer = TeapotTrainer(
        TrainingConfig(tokenizer="hash-probe-output-dir", compile=False, output_dir=str(target))
    )
    try:
        assert trainer.output_dir == str(target)
        assert target.is_dir()
    finally:
        trainer.writer.close()


def test_config_keeps_graft_shape_and_output_dir():
    config = build_config(output_dir="/tmp/custom-vl-sft")
    assert config.output_dir == "/tmp/custom-vl-sft"
    assert config.batch_size == 1
    assert config.model.hidden_size == 1536
    assert config.model.layers == 25
    built = config.model.custom_config_cls(
        vocab_size=49153,
        hidden_size=1536,
        num_hidden_layers=25,
        num_attention_heads=12,
        num_key_value_heads=3,
        intermediate_size=4608,
        max_position_embeddings=2048,
    )
    assert built.pixel_shuffle_r == 2
    assert built.max_image_tiles == 4
    assert built.vision_name == "google/siglip-base-patch16-512"
    assert OUTPUT_DIR.endswith("teapot-777m-vision-graft-sft-jan2")
