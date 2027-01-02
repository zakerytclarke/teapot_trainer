"""Dedicated 777M VL SFT from the vision-graft checkpoint.

Starts from ``teapotai/teapot1large`` revision ``vision-graft``: the finished
777M pretrain with a frozen SigLIP-B/16-512 tower, pixel-shuffle r=2, and up
to 4 local tiles plus a global thumbnail. Architecture, MiniLM, and SigLIP
stay as saved. r=1 only. The run writes a new directory. Hub text
checkpoints are read-only.

The target skill is an in-context assistant: format and edit text, answer
questions from provided context, recommend, and answer image questions
including OCR. Closed-book memorization is not a training source.

Usage::

    pip install -e ".[vision]"
    python recipes/train_777m_vision_graft_sft.py \\
        --checkpoint teapotai/teapot1large \\
        --revision vision-graft \\
        --output ./runs/teapot-777m-vision-graft-sft-jan2
"""

from __future__ import annotations

import argparse
import os
import sys

# Repo root on sys.path when launched as a script.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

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
    TeapotVLForCausalLM,
)

INIT_FROM = "teapotai/teapot1large"
INIT_REVISION = "vision-graft"
OUTPUT_DIR = "./runs/teapot-777m-vision-graft-sft-jan2"
TOKEN_BUDGET = 60_000_000
EVAL_EVERY = 15_000_000
PEAK_LR = 1.0e-4
EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SMOLTALK_REWRITE_TEST = SMOLTALK_REWRITE.model_copy(update={"split": "test"})
SMOLTALK_SUMMARIZE_TEST = SMOLTALK_SUMMARIZE.model_copy(update={"split": "test"})

# Shares of 60. Abstain stays under 25% of in-context QnA.
MIX_M = {
    "squad_answerable": 8.0,
    "squad_unanswerable": 0.4,
    "squad_contrastive": 0.3,
    "synthqa_answerable": 6.0,
    "synthqa_unanswerable": 1.2,
    "synthqa_contrastive": 0.8,
    "hotpot": 3.0,
    "hotpot_contrastive": 0.3,
    "drop": 2.0,
    "teapot_chat": 8.0,
    "ultrachat": 6.0,
    "openhermes": 2.0,
    "rewrite": 2.5,
    "summarize": 1.5,
    "constraints": 1.5,
    "alpaca": 1.5,
    "chartqa": 6.0,
    "textvqa": 6.0,
    "coco": 3.0,
}


def _tokens(millions: float) -> int:
    return int(round(millions * 1_000_000))


def _no_json(formatter):
    def wrapped(row: dict):
        if str(row.get("type") or "").strip().lower() == "json":
            return None
        return formatter(row)

    wrapped.__name__ = getattr(formatter, "__name__", "format_synthqa")
    return wrapped


def build_777m_vl_config(**kwargs) -> TeapotVLConfig:
    """Locked 777M teapot shape plus the vision-graft tower defaults."""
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


def set_reasoning_effort_777m_r1(model, phase: str) -> None:
    model.config.reasoning_effort = 1


def freeze_sidecars_777m(model, phase: str) -> None:
    """Keep MiniLM and SigLIP frozen. Projector and LM stay trainable."""
    if hasattr(model, "freeze_sidecars"):
        model.freeze_sidecars()
        return
    embedder = getattr(model, "embedder", None)
    if embedder is not None:
        embedder.requires_grad_(False)
        embedder.eval()
    vision = getattr(model, "vision", None)
    if vision is not None:
        vision.requires_grad_(False)
        vision.eval()


def build_mix() -> list[DatasetSpec]:
    mix = [
        DatasetSpec(source=SQUAD_V2_ANSWERABLE, target_tokens=_tokens(MIX_M["squad_answerable"])),
        DatasetSpec(source=SQUAD_V2_UNANSWERABLE, target_tokens=_tokens(MIX_M["squad_unanswerable"])),
        DatasetSpec(source=SQUAD_V2_CONTRASTIVE, target_tokens=_tokens(MIX_M["squad_contrastive"])),
        DatasetSpec(
            source=SYNTHQA_ANSWERABLE.formatted(_no_json(format_synthqa_answerable)),
            target_tokens=_tokens(MIX_M["synthqa_answerable"]),
        ),
        DatasetSpec(
            source=SYNTHQA_UNANSWERABLE.formatted(_no_json(format_synthqa_unanswerable)),
            target_tokens=_tokens(MIX_M["synthqa_unanswerable"]),
        ),
        DatasetSpec(
            source=SYNTHQA_CONTRASTIVE.formatted(_no_json(format_synthqa_contrastive)),
            target_tokens=_tokens(MIX_M["synthqa_contrastive"]),
        ),
        DatasetSpec(source=HOTPOT, target_tokens=_tokens(MIX_M["hotpot"])),
        DatasetSpec(source=HOTPOT_CONTRASTIVE, target_tokens=_tokens(MIX_M["hotpot_contrastive"])),
        DatasetSpec(source=DROP, target_tokens=_tokens(MIX_M["drop"])),
        DatasetSpec(source=TEAPOT_CHAT, target_tokens=_tokens(MIX_M["teapot_chat"])),
        DatasetSpec(source=ULTRACHAT, target_tokens=_tokens(MIX_M["ultrachat"])),
        DatasetSpec(source=SMOLTALK_OPENHERMES, target_tokens=_tokens(MIX_M["openhermes"])),
        DatasetSpec(source=SMOLTALK_REWRITE, target_tokens=_tokens(MIX_M["rewrite"])),
        DatasetSpec(source=SMOLTALK_SUMMARIZE, target_tokens=_tokens(MIX_M["summarize"])),
        DatasetSpec(source=SMOLTALK_CONSTRAINTS, target_tokens=_tokens(MIX_M["constraints"])),
        DatasetSpec(source=ALPACA, target_tokens=_tokens(MIX_M["alpaca"])),
        DatasetSpec(source=CHARTQA, target_tokens=_tokens(MIX_M["chartqa"])),
        DatasetSpec(source=TEXTVQA, target_tokens=_tokens(MIX_M["textvqa"])),
        DatasetSpec(source=COCO_CAPTIONS, target_tokens=_tokens(MIX_M["coco"])),
    ]
    total = sum(spec.target_tokens for spec in mix)
    if total != TOKEN_BUDGET:
        raise SystemExit(f"mix tokens {total} != budget {TOKEN_BUDGET}")
    qna = (
        MIX_M["squad_answerable"]
        + MIX_M["squad_unanswerable"]
        + MIX_M["squad_contrastive"]
        + MIX_M["synthqa_answerable"]
        + MIX_M["synthqa_unanswerable"]
        + MIX_M["synthqa_contrastive"]
        + MIX_M["hotpot"]
        + MIX_M["hotpot_contrastive"]
        + MIX_M["drop"]
        + MIX_M["teapot_chat"]
    )
    abstain = (
        MIX_M["squad_unanswerable"]
        + MIX_M["squad_contrastive"]
        + MIX_M["synthqa_unanswerable"]
        + MIX_M["synthqa_contrastive"]
        + MIX_M["hotpot_contrastive"]
    )
    share = abstain / qna
    if share > 0.25:
        raise SystemExit(f"abstain share {share:.3f} exceeds 25% of QnA")
    print(f"QnA tokens {qna:.1f}M; abstain {abstain:.1f}M ({share:.1%} of QnA).")
    return mix


def build_eval() -> list[DatasetSpec]:
    return [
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
    ]


def build_config(
    *,
    init_from: str = INIT_FROM,
    output_dir: str = OUTPUT_DIR,
    tokenizer: str | None = None,
) -> TrainingConfig:
    mix = build_mix()
    hooks = [set_reasoning_effort_777m_r1, freeze_sidecars_777m]
    phase = TrainingPhase(
        name="sft",
        token_budget=TOKEN_BUDGET,
        datasets=mix,
        eval_datasets=build_eval(),
        lr=PEAK_LR,
        compile=False,
        checkpoint=CheckpointRule(every_tokens=EVAL_EVERY, every_percent=100.0),
        before_batch=hooks,
        task_eval=True,
        eval_during=True,
        save=True,
        reset_step=True,
    )
    config = TrainingConfig(
        model=ModelConfig(
            model_type="custom",
            hidden_size=1536,
            num_hidden_layers=25,
            num_attention_heads=12,
            num_key_value_heads=3,
            intermediate_size=4608,
            max_position_embeddings=2048,
            custom_config_cls=build_777m_vl_config,
            custom_model_cls=TeapotVLForCausalLM,
        ),
        phases=[phase],
        tokenizer=tokenizer or init_from,
        chat_format="smollm",
        init_from=init_from,
        batch_size=1,
        grad_accum=16,
        weight_decay=0.1,
        sft_lr=PEAK_LR,
        sft_datasets=mix,
        output_dir=output_dir,
        compile=False,
    )
    config.sft_datasets = list(mix)
    config.sft_lr = PEAK_LR
    config.output_dir = output_dir
    config.init_from = init_from
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune the 777M vision-graft checkpoint as an in-context "
            "assistant for formatting, editing, QnA, recommendations, image "
            "questions, and OCR."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=INIT_FROM,
        help="Local VL directory or Hugging Face id. Default teapotai/teapot1large.",
    )
    parser.add_argument(
        "--revision",
        default=INIT_REVISION,
        help="Hub revision when --checkpoint is a repo id. Default vision-graft.",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_DIR,
        help="Run directory. Use a new folder; Hub text checkpoints are not written.",
    )
    return parser.parse_args(argv)


def resolve_checkpoint(checkpoint: str, revision: str | None) -> str:
    path = os.path.expanduser(checkpoint)
    if os.path.isdir(path):
        return path
    hub_id = checkpoint.count("/") == 1 and not checkpoint.startswith((".", "/", "~"))
    if not hub_id:
        raise SystemExit(f"init checkpoint missing: {checkpoint}")
    if checkpoint in {"teapotai/teapot1large", "teapotai/teapot1"} and (revision or "main") == "main":
        raise SystemExit("refusing Hub main; pass --revision vision-graft")
    if checkpoint == "teapotai/teapot1large" and revision != INIT_REVISION:
        raise SystemExit(f"refusing revision {revision!r}; this recipe starts from {INIT_REVISION}")
    from huggingface_hub import snapshot_download

    local = snapshot_download(repo_id=checkpoint, revision=revision)
    return local


def _refuse_output(output_dir: str) -> None:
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
    init_from = resolve_checkpoint(args.checkpoint, args.revision)
    print(
        f"777M vision-graft SFT from {args.checkpoint} revision {args.revision}. "
        f"r=1. MiniLM and SigLIP frozen. LR {PEAK_LR:.1e}. "
        f"{TOKEN_BUDGET // 1_000_000}M tokens, eval every {EVAL_EVERY // 1_000_000}M. "
        f"Output {args.output}."
    )
    for name, share in MIX_M.items():
        print(f"  {name}: {share}M")
    config = build_config(init_from=init_from, output_dir=args.output, tokenizer=init_from)
    trainer = TeapotTrainer(config=config)
    trainer.qualitative = True
    trainer.eval_example_cap = 64
    trainer.lm_eval_batches = 64
    trainer.resume_every_tokens = 5_000_000
    resume_dir = os.path.join(args.output, "checkpoints", "resume", "trainer_state.json")
    fresh = not os.path.isfile(resume_dir)
    if fresh:
        trainer.train(fresh=True, init_from=init_from)
    else:
        print(f"Resuming vision-graft SFT from {resume_dir}")
        trainer.train(fresh=False)


if __name__ == "__main__":
    main()
