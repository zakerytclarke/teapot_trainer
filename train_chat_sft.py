"""Chat-first SFT from dcbbef 250M r=1. Not the c361db remainder mix.

Do not edit train.py. Do not resume c361db. No 1.0B remainder. No tools,
no smol-summarize/rewrite. Eval at r=1 every 50M (SynthQA F1+unans,
teapot-chat F1, SQuAD F1/EM, plus loss). Stop the run on a val F1/EM drop
or loss uptick vs the previous checkpoint (first 50M vs 250M r=1).
Train still draws r=1,2,4 at 10/3/1.

Unanswerable is hard-capped well under the 41-restart wall (111 train rows,
80,539 tok/epoch, 41*epoch=3,302,099). teapot-chat budget is the 41-cap
(840 train rows, 274,711 tok/epoch, 41*epoch=11,263,151), not 75M.
UltraChat takes that slack. Answerable >= unans+contrast.
"""

import json
import random
from pathlib import Path

from teapottrainer import (
    CheckpointRule,
    DatasetSpec,
    ModelConfig,
    SQUAD_V2_ANSWERABLE,
    SYNTHQA_ANSWERABLE,
    SYNTHQA_CONTRASTIVE,
    SYNTHQA_UNANSWERABLE,
    TeapotForCausalLM,
    TeapotTrainer,
    TrainingConfig,
    TrainingPhase,
    build_rag_config,
    fineweb_edu,
    squad_v2,
    synthqa,
    teapot_chat,
    ultrachat,
)
from teapottrainer.trainer import _unwrap

INIT_FROM = "runs/teapot-SmolLM2-135M-dcbbef/checkpoints/sft_250039453tok_r1"
REASONING_CHOICES = (1, 2, 4)
REASONING_WEIGHTS = (10, 3, 1)

# 111 unans rows * 80,539 tok/epoch. 1.2M ≈ 14.9 epochs, not 41.
SYNTHQA_UNANS_TOKENS = 1_200_000
SYNTHQA_ANSWERABLE_TOKENS = 50_000_000
SYNTHQA_CONTRASTIVE_TOKENS = 36_300_000
# 840 teapot-chat train rows * 327.036905 tok. One pass = 274,711.
# Do not target 75M (that is 273 epochs). Budget is the 41-restart cap.
TEAPOT_CHAT_TOKENS = 41 * 274_711  # 11,263,151
FINEWEB_TOKENS = 15_000_000
SQUAD_ANSWERABLE_TOKENS = 10_000_000
TOKEN_BUDGET = 250_000_000
ULTRACHAT_TOKENS = (
    TOKEN_BUDGET
    - SYNTHQA_ANSWERABLE_TOKENS
    - SYNTHQA_UNANS_TOKENS
    - SYNTHQA_CONTRASTIVE_TOKENS
    - TEAPOT_CHAT_TOKENS
    - FINEWEB_TOKENS
    - SQUAD_ANSWERABLE_TOKENS
)  # 126,236,849 = 62.5M + (75M - 11,263,151)

# Holdout/eval keys reported every 50M. First compare is 250M r=1.
VAL_SLICES = (
    (
        "synthqa",
        "synthqa/test/answerable_f1",
        None,
        "synthqa/test/loss",
    ),
    (
        "teapot-chat",
        "teapot-chat/train/chat_f1",
        None,
        "teapot-chat/train/loss",
    ),
    (
        "squad",
        "squad_v2/validation/answerable_f1",
        "squad_v2/validation/answerable_em",
        "squad_v2/validation/loss",
    ),
)
COLLAPSE_PATH = Path("logs/chat_sft_collapse.json")


def load_init_val_metrics(path: str = INIT_FROM) -> dict[str, float]:
    payload = json.loads(Path(path, "metrics.json").read_text())
    return {key: float(value) for key, value in payload.get("metrics", {}).items()}


def collapse_reasons(now: dict[str, float], prev: dict[str, float]) -> list[str]:
    """Stop if any watched F1/EM falls or loss upticks vs the last val."""
    reasons = []
    for name, f1_key, em_key, loss_key in VAL_SLICES:
        if f1_key and f1_key in now and f1_key in prev and now[f1_key] < prev[f1_key]:
            reasons.append(f"{name} F1 {prev[f1_key]:.6f} -> {now[f1_key]:.6f}")
        if em_key and em_key in now and em_key in prev and now[em_key] < prev[em_key]:
            reasons.append(f"{name} EM {prev[em_key]:.6f} -> {now[em_key]:.6f}")
        if loss_key and loss_key in now and loss_key in prev and now[loss_key] > prev[loss_key]:
            reasons.append(f"{name} loss {prev[loss_key]:.6f} -> {now[loss_key]:.6f}")
    return reasons


def val_report(metrics: dict[str, float]) -> dict[str, float]:
    keys = [
        "synthqa/test/answerable_f1",
        "synthqa/test/unanswerable_abstain",
        "synthqa/test/loss",
        "teapot-chat/train/chat_f1",
        "teapot-chat/train/loss",
        "squad_v2/validation/answerable_f1",
        "squad_v2/validation/answerable_em",
        "squad_v2/validation/loss",
        "loss",
    ]
    return {key: float(metrics[key]) for key in keys if key in metrics}


def set_reasoning_effort_chat_1_2_4(model, phase: str) -> None:
    """Draw r=1,2,4 with weights 10/3/1. Half of wall time is at r=1."""
    name = str(phase or "")
    if name == "sft" or name.endswith("_sft"):
        effort = int(random.choices(REASONING_CHOICES, weights=REASONING_WEIGHTS, k=1)[0])
    else:
        effort = 1
    model.config.reasoning_effort = effort


class ChatSftTrainer(TeapotTrainer):
    """Train 10/3/1. Interior and phase-end eval stay at r=1 so 50M cadence is usable.

    After each eval, compare SynthQA / teapot-chat / SQuAD F1, EM, and loss
    to the previous val (250M r=1 on the first 50M). Exit 0 on a drop so
    the watchdog does not resume past a collapse.
    """

    def run_evaluation_suite(
        self,
        model,
        tokenizer,
        phase_name: str,
        global_step: int,
        update_best: bool = True,
        metric_group: str = "eval",
    ):
        live = _unwrap(model)
        previous = int(getattr(live.config, "reasoning_effort", 1) or 1)
        flat: dict[str, float] = {}
        try:
            live.config.reasoning_effort = 1
            flat = super().run_evaluation_suite(
                model,
                tokenizer,
                f"{phase_name}_r1",
                global_step,
                update_best=update_best,
                metric_group=metric_group,
            ) or {}
            self._check_val_collapse(phase_name, global_step, flat)
            return flat
        finally:
            live.config.reasoning_effort = previous

    def _check_val_collapse(self, phase_name: str, global_step: int, flat: dict[str, float]) -> None:
        report = val_report(flat)
        print(f" VAL_REPORT  {phase_name}  step {global_step}  {json.dumps(report)}")
        prev = getattr(self, "_val_prev", None)
        if prev is None:
            prev = load_init_val_metrics()
        reasons = collapse_reasons(flat, prev)
        self._val_prev = dict(flat)
        if not reasons:
            return
        payload = {
            "phase": phase_name,
            "step": global_step,
            "reasons": reasons,
            "metrics": report,
            "previous": val_report(prev),
        }
        COLLAPSE_PATH.parent.mkdir(parents=True, exist_ok=True)
        COLLAPSE_PATH.write_text(json.dumps(payload, indent=2) + "\n")
        print(f" VAL_COLLAPSE  stopping  {'; '.join(reasons)}")
        raise SystemExit(0)


def build_config() -> TrainingConfig:
    checkpoints = CheckpointRule(every_tokens=50_000_000, every_percent=100.0)
    supervised = TrainingPhase(
        name="sft",
        token_budget=TOKEN_BUDGET,
        datasets=[
            DatasetSpec(
                source=SYNTHQA_ANSWERABLE,
                target_tokens=SYNTHQA_ANSWERABLE_TOKENS,
                weight=50.0,
            ),
            DatasetSpec(
                source=SYNTHQA_UNANSWERABLE,
                target_tokens=SYNTHQA_UNANS_TOKENS,
                weight=1.2,
            ),
            DatasetSpec(
                source=SYNTHQA_CONTRASTIVE,
                target_tokens=SYNTHQA_CONTRASTIVE_TOKENS,
                weight=36.3,
            ),
            DatasetSpec(
                source=teapot_chat.train,
                target_tokens=TEAPOT_CHAT_TOKENS,
                weight=TEAPOT_CHAT_TOKENS / 1_000_000,
            ),
            DatasetSpec(
                source=ultrachat.train,
                target_tokens=ULTRACHAT_TOKENS,
                weight=ULTRACHAT_TOKENS / 1_000_000,
            ),
            DatasetSpec(source=fineweb_edu.train, target_tokens=FINEWEB_TOKENS, weight=15.0),
            DatasetSpec(
                source=SQUAD_V2_ANSWERABLE,
                target_tokens=SQUAD_ANSWERABLE_TOKENS,
                weight=10.0,
            ),
        ],
        eval_datasets=[
            DatasetSpec(source=synthqa.test, target_tokens=200_000),
            DatasetSpec(source=teapot_chat.train, target_tokens=200_000),
            DatasetSpec(source=squad_v2.validation, target_tokens=200_000),
        ],
        lr=6e-4,
        compile=False,
        checkpoint=checkpoints,
        before_batch=[set_reasoning_effort_chat_1_2_4],
        fork=False,
        task_eval=False,
        eval_during=True,
        save=True,
        reset_step=True,
    )
    return TrainingConfig(
        model=ModelConfig(
            model_type="custom",
            hidden_size=768,
            num_hidden_layers=16,
            num_attention_heads=12,
            num_key_value_heads=4,
            intermediate_size=2048,
            max_position_embeddings=2048,
            custom_config_cls=build_rag_config,
            custom_model_cls=TeapotForCausalLM,
        ),
        phases=[supervised],
        tokenizer="HuggingFaceTB/SmolLM2-135M",
        chat_format="smollm",
        init_from=INIT_FROM,
        batch_size=8,
        grad_accum=16,
        lr=6e-4,
        compile=False,
        weight_decay=0.1,
    )


def main():
    config = build_config()
    trainer = ChatSftTrainer(config=config)
    trainer.eval_example_cap = 1000
    trainer.lm_eval_batches = 64
    trainer.train(fresh=False)


if __name__ == "__main__":
    main()
