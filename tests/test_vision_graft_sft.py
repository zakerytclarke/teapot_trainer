"""Vision-graft SFT recipe stays on the 777M graft and a caller-chosen folder."""

from recipes.train_777m_vision_graft_sft import (
    INIT_FROM,
    INIT_REVISION,
    OUTPUT_DIR,
    TOKEN_BUDGET,
    config,
    parse_args,
    sft,
)
from teapottrainer.datasets import CHARTQA, COCO_CAPTIONS, SMOLTALK_REWRITE, TEXTVQA, ULTRACHAT


VISION = {id(CHARTQA), id(TEXTVQA), id(COCO_CAPTIONS)}


def test_parse_args_takes_output_directory():
    args = parse_args(["--output", "/tmp/teapot-777m-vision-graft-sft-jan2"])
    assert args.output == "/tmp/teapot-777m-vision-graft-sft-jan2"
    assert parse_args([]).output == OUTPUT_DIR


def test_mix_covers_assistant_and_ocr_skills():
    mix = sft.datasets
    total = sum(spec.target_tokens for spec in mix)
    assert total == TOKEN_BUDGET == 60_000_000
    vision = sum(spec.target_tokens for spec in mix if id(spec.source) in VISION)
    assert vision == 15_000_000
    sources = {id(spec.source) for spec in mix}
    assert id(SMOLTALK_REWRITE) in sources
    assert id(ULTRACHAT) in sources
    assert id(TEXTVQA) in sources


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
    assert config.output_dir == OUTPUT_DIR
    assert OUTPUT_DIR.endswith("teapot-777m-vision-graft-sft-jan2")
    assert config.init_from == INIT_FROM == "teapotai/teapot1large"
    assert config.tokenizer == INIT_FROM
    assert INIT_REVISION == "vision-graft"
    assert config.batch_size == 1
    assert config.grad_accum == 16
    assert config.model.hidden_size == 1536
    assert config.model.layers == 25
    assert config.model.heads == 12
    assert config.model.kv_heads == 3
    assert config.model.intermediate == 4608
    assert config.model.seq_len == 2048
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
    assert built.embedder_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert built.freeze_vision is True
    assert built.freeze_embedder is True
