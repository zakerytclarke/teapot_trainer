# pip uninstall -y teapottrainer
# pip install -U "teapottrainer[vision] @ git+https://github.com/zakerytclarke/teapot_trainer.git@cursor/vision-graft-sft-7b35"
#
# Starts from teapotai/teapot1large revision vision-graft. Hub main is a later
# text SFT checkpoint, so this script pins that revision. Output defaults to
# ./runs/teapot-777m-vision-graft-sft-jan2. Override with --output.
#
# python recipes/train_777m_vision_graft_sft.py
# python recipes/train_777m_vision_graft_sft.py --output ./runs/teapot-777m-vision-graft-sft-jan2

from __future__ import annotations

import argparse
import os
import sys

# Repo root on sys.path when launched as a script.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import teapottrainer  # noqa: E402

assert teapottrainer.__version__ >= "0.1.18", teapottrainer.__version__
print("teapottrainer", teapottrainer.__version__)

from teapottrainer import (  # noqa: E402
    ALPACA,
    CHARTQA,
    CHARTQA_VAL,
    CheckpointRule,
    COCO_CAPTIONS,
    COCO_CAPTIONS_VAL,
    DatasetSpec,
    DROP,
    DROP_VAL,
    HOTPOT,
    HOTPOT_CONTRASTIVE,
    HOTPOT_VAL,
    ModelConfig,
    SMOLTALK_CONSTRAINTS,
    SMOLTALK_CONSTRAINTS_TEST,
    SMOLTALK_OPENHERMES,
    SMOLTALK_REWRITE,
    SMOLTALK_SUMMARIZE,
    SQUAD_V2_ANSWERABLE,
    SQUAD_V2_CONTRASTIVE,
    SQUAD_V2_UNANSWERABLE,
    SQUAD_V2_VAL,
    SYNTHQA_ANSWERABLE,
    SYNTHQA_CONTRASTIVE,
    SYNTHQA_TEST,
    SYNTHQA_UNANSWERABLE,
    TEXTVQA,
    TEXTVQA_VAL,
    TEAPOT_CHAT,
    TeapotTrainer,
    TeapotVLForCausalLM,
    TrainingConfig,
    TrainingPhase,
    ULTRACHAT,
    ULTRACHAT_TEST,
)
from teapottrainer.formatting import (  # noqa: E402
    format_synthqa_answerable,
    format_synthqa_contrastive,
    format_synthqa_unanswerable,
)
from teapottrainer.modeling_teapot import build_rag_config  # noqa: E402
from teapottrainer.modeling_teapot_vl import (  # noqa: E402
    GRAFT_MAX_IMAGE_TILES,
    GRAFT_PIXEL_SHUFFLE_R,
    GRAFT_VISION_NAME,
    IMAGE_TOKEN,
    TeapotVLConfig,
)

INIT_FROM = "teapotai/teapot1large"
INIT_REVISION = "vision-graft"
OUTPUT_DIR = "./runs/teapot-777m-vision-graft-sft-jan2"
TOKEN_BUDGET = 60_000_000
EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SMOLTALK_REWRITE_TEST = SMOLTALK_REWRITE.model_copy(update={"split": "test"})
SMOLTALK_SUMMARIZE_TEST = SMOLTALK_SUMMARIZE.model_copy(update={"split": "test"})


def _no_json(formatter):
    def wrapped(row: dict):
        if str(row.get("type") or "").strip().lower() == "json":
            return None
        return formatter(row)

    wrapped.__name__ = getattr(formatter, "__name__", "format_synthqa")
    return wrapped


def build_777m_vl_config(**kwargs) -> TeapotVLConfig:
    """777M teapot shape plus the vision-graft tower.

    ``build_vl_config`` is the teapot1beta helper: SigLIP-224, no pixel shuffle,
    one tile, 32 image tokens, and the beta embedder. This checkpoint is
    SigLIP-B/16-512, pixel-shuffle r=2, up to 4 tiles, 256 tokens per tile,
    and MiniLM.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    kwargs.setdefault("hidden_size", 1536)
    kwargs.setdefault("num_hidden_layers", 25)
    kwargs.setdefault("num_attention_heads", 12)
    kwargs.setdefault("num_key_value_heads", 3)
    kwargs.setdefault("intermediate_size", 4608)
    kwargs.setdefault("max_position_embeddings", 2048)
    kwargs.setdefault("embedder_name", EMBEDDER_NAME)
    base = build_rag_config(**kwargs)
    data = base.to_dict()
    data["model_type"] = "teapot_vl"
    data.setdefault("vision_name", GRAFT_VISION_NAME)
    data.setdefault("pixel_shuffle_r", GRAFT_PIXEL_SHUFFLE_R)
    data.setdefault("max_image_tiles", GRAFT_MAX_IMAGE_TILES)
    data.setdefault("num_image_tokens", 256)
    data.setdefault("image_token", IMAGE_TOKEN)
    data.setdefault("freeze_vision", True)
    data.setdefault("freeze_embedder", True)
    data.pop("architectures", None)
    config = TeapotVLConfig(**data)
    config._attn_implementation = "sdpa"
    AutoConfig.register("teapot_vl", TeapotVLConfig, exist_ok=True)
    AutoModelForCausalLM.register(TeapotVLConfig, TeapotVLForCausalLM, exist_ok=True)
    return config


sft = TrainingPhase(
    name="vl_sft",
    token_budget=TOKEN_BUDGET,
    lr=1e-4,
    compile=False,
    task_eval=True,
    eval_during=True,
    checkpoint=CheckpointRule(every_tokens=15_000_000),
    datasets=[
        DatasetSpec(source=SQUAD_V2_ANSWERABLE, target_tokens=8_000_000),
        DatasetSpec(source=SQUAD_V2_UNANSWERABLE, target_tokens=400_000),
        DatasetSpec(source=SQUAD_V2_CONTRASTIVE, target_tokens=300_000),
        DatasetSpec(
            source=SYNTHQA_ANSWERABLE.formatted(_no_json(format_synthqa_answerable)),
            target_tokens=6_000_000,
        ),
        DatasetSpec(
            source=SYNTHQA_UNANSWERABLE.formatted(_no_json(format_synthqa_unanswerable)),
            target_tokens=1_200_000,
        ),
        DatasetSpec(
            source=SYNTHQA_CONTRASTIVE.formatted(_no_json(format_synthqa_contrastive)),
            target_tokens=800_000,
        ),
        DatasetSpec(source=HOTPOT, target_tokens=3_000_000),
        DatasetSpec(source=HOTPOT_CONTRASTIVE, target_tokens=300_000),
        DatasetSpec(source=DROP, target_tokens=2_000_000),
        DatasetSpec(source=TEAPOT_CHAT, target_tokens=8_000_000),
        DatasetSpec(source=ULTRACHAT, target_tokens=6_000_000),
        DatasetSpec(source=SMOLTALK_OPENHERMES, target_tokens=2_000_000),
        DatasetSpec(source=SMOLTALK_REWRITE, target_tokens=2_500_000),
        DatasetSpec(source=SMOLTALK_SUMMARIZE, target_tokens=1_500_000),
        DatasetSpec(source=SMOLTALK_CONSTRAINTS, target_tokens=1_500_000),
        DatasetSpec(source=ALPACA, target_tokens=1_500_000),
        DatasetSpec(source=CHARTQA, target_tokens=6_000_000),
        DatasetSpec(source=TEXTVQA, target_tokens=6_000_000),
        DatasetSpec(source=COCO_CAPTIONS, target_tokens=3_000_000),
    ],
    eval_datasets=[
        DatasetSpec(source=SQUAD_V2_VAL, target_tokens=200_000),
        DatasetSpec(source=HOTPOT_VAL, target_tokens=200_000),
        DatasetSpec(source=DROP_VAL, target_tokens=200_000),
        DatasetSpec(source=SYNTHQA_TEST, target_tokens=200_000),
        DatasetSpec(source=TEAPOT_CHAT, target_tokens=200_000),
        DatasetSpec(source=ULTRACHAT_TEST, target_tokens=200_000),
        DatasetSpec(source=SMOLTALK_REWRITE_TEST, target_tokens=200_000),
        DatasetSpec(source=SMOLTALK_SUMMARIZE_TEST, target_tokens=200_000),
        DatasetSpec(source=SMOLTALK_CONSTRAINTS_TEST, target_tokens=100_000),
        DatasetSpec(source=CHARTQA_VAL, target_tokens=100_000),
        DatasetSpec(source=TEXTVQA_VAL, target_tokens=100_000),
        DatasetSpec(source=COCO_CAPTIONS_VAL, target_tokens=100_000),
    ],
)

config = TrainingConfig(
    model=ModelConfig(
        model_type="custom",
        hidden_size=1536,
        layers=25,
        heads=12,
        kv_heads=3,
        intermediate=4608,
        seq_len=2048,
        custom_config_cls=build_777m_vl_config,
        custom_model_cls=TeapotVLForCausalLM,
    ),
    phases=[sft],
    init_from=INIT_FROM,
    tokenizer=INIT_FROM,
    chat_format="smollm",
    batch_size=1,
    grad_accum=16,
    lr=1e-4,
    output_dir=OUTPUT_DIR,
    compile=False,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="777M vision-graft SFT.")
    parser.add_argument("--output", default=OUTPUT_DIR, help=f"Run directory. Default {OUTPUT_DIR}.")
    return parser.parse_args(argv)


def _refuse_output(output_dir: str) -> None:
    """Keep a --output override from writing into an older 777M or 2191bc run."""
    resolved = os.path.abspath(output_dir)
    lowered = resolved.lower()
    if "teapot1large" in lowered and "huggingface" in lowered:
        raise SystemExit("refusing to write into a Hub cache path")
    protected = {
        "teapot-777m-sft-dec24",
        "teapot-777m-sft-dec25",
        "teapot-777m-sft-dec25b",
        "teapot-777m-sft-dec26a",
        "teapot-777m-sft-dec26b",
        "teapot-SmolLM2-135M-49baab",
        "teapot-SmolLM2-135M-2191bc",
    }
    parts = set(os.path.normpath(resolved).split(os.sep))
    hit = sorted(protected & parts)
    if hit:
        raise SystemExit(f"refusing to write into protected run {hit[0]}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _refuse_output(args.output)
    from huggingface_hub import snapshot_download

    # Trainer init_from and tokenizer load a Hub id from main. Pin vision-graft.
    local = snapshot_download(repo_id=INIT_FROM, revision=INIT_REVISION)
    config.output_dir = args.output
    config.init_from = local
    config.tokenizer = local
    trainer = TeapotTrainer(config)
    trainer.qualitative = True
    trainer.eval_example_cap = 64
    trainer.train(fresh=True)


if __name__ == "__main__":
    main()
