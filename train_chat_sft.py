"""Chat-first SFT from dcbbef 250M r=1. Not the c361db remainder mix.

Do not edit train.py. Do not resume c361db. No 1.0B remainder. No tools,
no smol-summarize/rewrite. Eval at r=1 every 50M (SynthQA F1+unans,
teapot-chat F1, SQuAD F1). Train still draws r=1,2,4 at 10/3/1.

Unanswerable is hard-capped well under the 41-restart wall (111 train rows,
80,539 tok/epoch, 41*epoch=3,302,099). teapot-chat budget is the 41-cap
(840 train rows, 274,711 tok/epoch, 41*epoch=11,263,151), not 75M.
UltraChat takes that slack. Answerable >= unans+contrast.
"""

import random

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


def set_reasoning_effort_chat_1_2_4(model, phase: str) -> None:
    """Draw r=1,2,4 with weights 10/3/1. Half of wall time is at r=1."""
    name = str(phase or "")
    if name == "sft" or name.endswith("_sft"):
        effort = int(random.choices(REASONING_CHOICES, weights=REASONING_WEIGHTS, k=1)[0])
    else:
        effort = 1
    model.config.reasoning_effort = effort


class ChatSftTrainer(TeapotTrainer):
    """Train 10/3/1. Interior and phase-end eval stay at r=1 so 50M cadence is usable."""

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
        try:
            live.config.reasoning_effort = 1
            return super().run_evaluation_suite(
                model,
                tokenizer,
                f"{phase_name}_r1",
                global_step,
                update_best=update_best,
                metric_group=metric_group,
            )
        finally:
            live.config.reasoning_effort = previous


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
