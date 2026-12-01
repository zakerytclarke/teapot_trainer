"""Overnight ~13.4M SmolLM2-style pretrain on CUDA 0.

Same tokenizer and 40/15/15/10/10/10 mix as the 66B 2191bc pretrain
(pretrain_63000018944tok). h=128, 16 layers, GQA 2/1, SwiGLU 1024 so FFN
params equal tied embeddings (6.29M each). Total 13.37M. Overtrain to 7.5B
tokens (~785 tok/param) so pretrain plus 20% SQuAD probes finish around 7:00–7:30 AM ET Dec 1.
No Hugging Face publish. Do not edit train.py.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from teapottrainer import (
    CheckpointRule,
    DatasetSpec,
    ModelConfig,
    SQUAD_V2_ANSWERABLE,
    SQUAD_V2_UNANSWERABLE,
    TeapotForCausalLM,
    TeapotTrainer,
    TrainingConfig,
    TrainingPhase,
    build_rag_config,
    cosmopedia,
    dclm_edu,
    fineweb_edu,
    finemath,
    infiwebmath,
    squad_v2,
    stack_edu,
)
from teapottrainer.modeling_teapot import llama_parameter_count, SMOLLM_VOCAB_SIZE
from teapottrainer.phases import fork_phase

ET = ZoneInfo("America/New_York")
REPORT_PATH = Path(
    "/run/user/1000/cursor_agent_stores/bc-db536fae-b41c-44bd-8d6f-169599c115c4/files/docs/tiny-10m-pretrain.md"
)

HIDDEN = 128
LAYERS = 16
HEADS = 2
KV_HEADS = 1
FF = 1024
SEQ_LEN = 2048
LM_PARAMS = llama_parameter_count(SMOLLM_VOCAB_SIZE, HIDDEN, LAYERS, HEADS, KV_HEADS, FF)
EMBED_PARAMS = SMOLLM_VOCAB_SIZE * HIDDEN
FFN_PARAMS = LAYERS * 3 * HIDDEN * FF
ATTN_PARAMS = LAYERS * (HIDDEN * HIDDEN + 2 * HIDDEN * KV_HEADS * (HIDDEN // HEADS) + HIDDEN * HIDDEN)
TOKEN_BUDGET = 10_500_000_000
SFT_TOKENS = 2_000_000
PRETRAIN_LR = 6e-3
SFT_LR = 3e-4
BATCH_SIZE = 32
SFT_BATCH_SIZE = 8
GRAD_ACCUM = 4


def set_reasoning_effort_tiny10m_r1(model, phase: str) -> None:
    model.config.reasoning_effort = 1


def freeze_embedder_tiny10m_r1(model, phase: str) -> None:
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_tiny10m_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._tiny10m_embedder_frozen = True
    n_params = sum(param.numel() for param in embedder.parameters())
    print(f" Frozen teapotembedding ({n_params:,} params). LM-only train {LM_PARAMS:,}.")


def _mix(total: int) -> list[DatasetSpec]:
    # Same shares as train.py pretrain_63000018944tok / 2191bc 66B.
    return [
        DatasetSpec(source=fineweb_edu.train, target_tokens=int(total * 0.40), weight=1.0),
        DatasetSpec(source=dclm_edu.train, target_tokens=int(total * 0.15), weight=1.0),
        DatasetSpec(source=finemath.train, target_tokens=int(total * 0.15), weight=1.0),
        DatasetSpec(source=infiwebmath.train, target_tokens=int(total * 0.10), weight=1.0),
        DatasetSpec(source=stack_edu.train, target_tokens=int(total * 0.10), weight=1.0),
        DatasetSpec(source=cosmopedia.train, target_tokens=int(total * 0.10), weight=1.0),
    ]


def _metric(flat: dict, *keys: str):
    for key in keys:
        if key in flat and flat[key] is not None:
            return flat[key]
    return None


def _append_probe(trainer, checkpoint_name: str) -> None:
    """Append one 20% (or end) probe row. Never touches Hugging Face."""
    base = Path(trainer.output_dir) / "checkpoints" / checkpoint_name
    sft_dir = Path(trainer.output_dir) / "checkpoints" / f"{checkpoint_name}_sft"
    pre_metrics = {}
    sft_metrics = {}
    pre_path = base / "metrics.json"
    sft_path = sft_dir / "metrics.json"
    if pre_path.is_file():
        pre_metrics = json.loads(pre_path.read_text()).get("metrics") or {}
    if sft_path.is_file():
        sft_metrics = json.loads(sft_path.read_text()).get("metrics") or {}
    stats = trainer.phase_stats.get(f"{checkpoint_name}_sft") or {}
    train_stats = trainer.phase_stats.get("pretrain") or {}
    now = datetime.now(ET).strftime("%Y-%m-%d %H:%M ET")
    fw_loss = _metric(pre_metrics, "fineweb-edu/train/loss")
    fw_ppl = math.exp(min(float(fw_loss), 20)) if fw_loss is not None else None
    squad_loss = _metric(pre_metrics, "squad_v2/validation/loss")
    squad_f1 = _metric(
        sft_metrics,
        "squad_v2/validation/answerable_f1",
        "squad_v2/validation/f1",
    )
    squad_em = _metric(
        sft_metrics,
        "squad_v2/validation/answerable_em",
        "squad_v2/validation/em",
    )
    pre_f1 = _metric(pre_metrics, "squad_v2/validation/answerable_f1")
    pre_em = _metric(pre_metrics, "squad_v2/validation/answerable_em")
    line = (
        f"| {checkpoint_name} | {now} | "
        f"{_fmt(train_stats.get('last_loss'))} | "
        f"{_fmt(fw_loss)} | {_fmt(fw_ppl)} | "
        f"{_fmt(squad_loss)} / {_fmt(pre_f1)}/{_fmt(pre_em)} | "
        f"{_fmt(stats.get('last_loss'))} | "
        f"{_fmt(squad_f1)}/{_fmt(squad_em)} |"
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.is_file() else ""
    marker = "<!-- PROBE_ROWS -->"
    if marker in text:
        text = text.replace(marker, line + "\n" + marker, 1)
    else:
        text += "\n" + line + "\n"
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(f" PROBE_REPORT {line}", flush=True)


def _fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


_SQUAD_FORK = None


def probe_squad_sft_tiny10m(trainer, model, tokenizer, checkpoint_name, step) -> None:
    """Short SQuAD-only SFT copy. Shrinks batch so the live pretrain model still fits."""
    old_bs = trainer.config.batch_size
    trainer.config.batch_size = SFT_BATCH_SIZE
    try:
        _SQUAD_FORK(trainer, model, tokenizer, checkpoint_name, step)
    finally:
        trainer.config.batch_size = old_bs
    _append_probe(trainer, checkpoint_name)


def build_config() -> TrainingConfig:
    global _SQUAD_FORK
    checkpoints = CheckpointRule(every_tokens=0, every_percent=20.0)
    squad_probe = TrainingPhase(
        name="sft",
        token_budget=SFT_TOKENS,
        datasets=[
            DatasetSpec(source=SQUAD_V2_ANSWERABLE, target_tokens=1_500_000, weight=1.0),
            DatasetSpec(source=SQUAD_V2_UNANSWERABLE, target_tokens=500_000, weight=1.0),
        ],
        eval_datasets=[DatasetSpec(source=squad_v2.validation, target_tokens=200_000)],
        lr=SFT_LR,
        compile=False,
        checkpoint=CheckpointRule(every_tokens=0, every_percent=100.0),
        before_batch=[set_reasoning_effort_tiny10m_r1, freeze_embedder_tiny10m_r1],
        fork=True,
        fork_required=True,
        fork_from="latest",
        load_fork=False,
        task_eval=False,
        eval_during=False,
        save=False,
    )
    _SQUAD_FORK = fork_phase(squad_probe)
    probe_hook = probe_squad_sft_tiny10m
    return TrainingConfig(
        model=ModelConfig(
            model_type="custom",
            hidden_size=HIDDEN,
            num_hidden_layers=LAYERS,
            num_attention_heads=HEADS,
            num_key_value_heads=KV_HEADS,
            intermediate_size=FF,
            max_position_embeddings=SEQ_LEN,
            custom_config_cls=build_rag_config,
            custom_model_cls=TeapotForCausalLM,
        ),
        phases=[
            TrainingPhase(
                name="pretrain",
                token_budget=TOKEN_BUDGET,
                datasets=_mix(TOKEN_BUDGET),
                eval_datasets=[
                    DatasetSpec(source=fineweb_edu.train, target_tokens=1_000_000),
                    DatasetSpec(source=squad_v2.validation, target_tokens=200_000),
                ],
                lr=PRETRAIN_LR,
                compile=True,
                checkpoint=checkpoints,
                before_batch=[set_reasoning_effort_tiny10m_r1, freeze_embedder_tiny10m_r1],
                on_checkpoint=[probe_hook],
                on_complete=[probe_hook],
                task_eval=False,
                eval_during=True,
                reset_step=True,
                save=True,
            ),
        ],
        tokenizer="HuggingFaceTB/SmolLM2-135M",
        chat_format="smollm",
        init_from=None,
        batch_size=BATCH_SIZE,
        grad_accum=GRAD_ACCUM,
        weight_decay=0.1,
        compile=True,
    )


def main():
    tok_per_param = TOKEN_BUDGET / LM_PARAMS
    print(
        f" tiny-10m LM params {LM_PARAMS:,} ({LM_PARAMS/1e6:.2f}M)  "
        f"budget {TOKEN_BUDGET:,}  {tok_per_param:.0f} tok/param",
        flush=True,
    )
    print(
        f" breakdown embed {EMBED_PARAMS:,}  FFN {FFN_PARAMS:,}  attn {ATTN_PARAMS:,}  "
        f"FFN/embed={FFN_PARAMS/EMBED_PARAMS:.3f}",
        flush=True,
    )
    print(
        f" arch d={HIDDEN} L={LAYERS} Q={HEADS} KV={KV_HEADS} ff={FF} seq={SEQ_LEN}  "
        f"batch {BATCH_SIZE}x{GRAD_ACCUM}  compile  lr {PRETRAIN_LR:.1e}",
        flush=True,
    )
    config = build_config()
    trainer = TeapotTrainer(config=config)
    trainer.eval_example_cap = 200
    trainer.lm_eval_batches = 32
    print(f"Run directory: {trainer.output_dir}", flush=True)
    print(f"Deadline 08:00 ET 2026-12-01. No Hub publish.", flush=True)
    now = datetime.now(ET)
    for speed in (300_000, 290_000, 270_000):
        hours = TOKEN_BUDGET / speed / 3600
        eta = now + timedelta(hours=hours)
        print(
            f" ETA at {speed:,.0f} tok/s: {hours:.2f}h pretrain -> {eta.strftime('%Y-%m-%d %H:%M ET')}",
            flush=True,
        )
    trainer.train(fresh=False)


if __name__ == "__main__":
    main()
