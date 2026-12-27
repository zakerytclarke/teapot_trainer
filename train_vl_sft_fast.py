"""Fast 12-hour VL SFT on teapot1beta.

The earlier 40M vision run held about 2,700-3,000 text tok/s with 32 image
tokens and batch 1. This recipe keeps that shape, spends 30% of a 60M token
budget on ChartQA, TextVQA, and COCO, and keeps abstain examples near 5% of
the mix so SQuAD does not collapse into refusals.

On that measured pace, 60M tokens is about 7 hours of training. Start, 15M,
30M, 45M, and final evals fit the rest of a 12-hour Colab session.

Usage::

    pip install -e ".[vision]"
    python train_vl_sft_fast.py

Resume after a disconnect with the same working directory::

    trainer.train(fresh=False)
"""

from __future__ import annotations

from teapottrainer import (
    ALPACA,
    CHARTQA,
    CHARTQA_VAL,
    CheckpointRule,
    COCO_CAPTIONS,
    COCO_CAPTIONS_VAL,
    COQA,
    DatasetSpec,
    HERMES_FUNCTION_CALLING,
    HOTPOT,
    HOTPOT_CONTRASTIVE,
    HOTPOT_VAL,
    ModelConfig,
    SMOLTALK_APIGEN_ALIASED,
    SMOLTALK_APIGEN_DECISION,
    SMOLTALK_APIGEN_MISSING,
    SMOLTALK_APIGEN_TEST,
    SMOLTALK_APIGEN_UNRELATED,
    SMOLTALK_CONSTRAINTS,
    SMOLTALK_CONSTRAINTS_TEST,
    SMOLTALK_OPENHERMES,
    SMOLTALK_REWRITE,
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
    WHEN2CALL_ASK,
    WHEN2CALL_REFUSE,
    WHEN2CALL_TEST,
    build_vl_config,
)
from teapottrainer.modeling_teapot_vl import TeapotVLForCausalLM

# 32 matched the fast 40M run. 128 made each image row much longer and the
# progress bar about 3-4x slower, without a clear vision gain by 40M.
NUM_IMAGE_TOKENS = 32
TOKEN_BUDGET = 60_000_000
RESUME_EVERY_TOKENS = 5_000_000


def build_vl_config_32(**kwargs):
    cfg = build_vl_config(**kwargs)
    cfg.num_image_tokens = NUM_IMAGE_TOKENS
    return cfg


def build_config(
    *,
    init_from: str = "teapotai/teapot1beta",
    token_budget: int = TOKEN_BUDGET,
) -> TrainingConfig:
    """Vision-heavy mix that still keeps answerable QA ahead of abstention."""
    sft = TrainingPhase(
        name="vl_sft",
        token_budget=token_budget,
        lr=1e-4,
        compile=False,
        task_eval=True,
        eval_during=True,
        checkpoint=CheckpointRule(every_tokens=15_000_000),
        datasets=[
            # Grounded QnA. Answerable rows outweigh the fixed abstain sentence.
            DatasetSpec(source=TEAPOT_CHAT, target_tokens=7_000_000, weight=7.0),
            DatasetSpec(source=SYNTHQA_ANSWERABLE, target_tokens=5_000_000, weight=5.0),
            DatasetSpec(source=SYNTHQA_UNANSWERABLE, target_tokens=1_200_000, weight=1.2),
            DatasetSpec(source=SYNTHQA_CONTRASTIVE, target_tokens=800_000, weight=0.8),
            DatasetSpec(source=SQUAD_V2_ANSWERABLE, target_tokens=2_500_000, weight=2.5),
            DatasetSpec(source=SQUAD_V2_UNANSWERABLE, target_tokens=400_000, weight=0.4),
            DatasetSpec(source=SQUAD_V2_CONTRASTIVE, target_tokens=300_000, weight=0.3),
            DatasetSpec(source=HOTPOT, target_tokens=1_500_000, weight=1.5),
            DatasetSpec(source=HOTPOT_CONTRASTIVE, target_tokens=300_000, weight=0.3),
            DatasetSpec(source=COQA, target_tokens=1_000_000, weight=1.0),
            # Assistant formatting.
            DatasetSpec(source=ULTRACHAT, target_tokens=4_000_000, weight=4.0),
            DatasetSpec(source=SMOLTALK_OPENHERMES, target_tokens=2_000_000, weight=2.0),
            DatasetSpec(source=SMOLTALK_REWRITE, target_tokens=2_000_000, weight=2.0),
            DatasetSpec(source=SMOLTALK_CONSTRAINTS, target_tokens=2_000_000, weight=2.0),
            DatasetSpec(source=ALPACA, target_tokens=2_000_000, weight=2.0),
            # Tool calling, including when not to call.
            DatasetSpec(source=SMOLTALK_APIGEN_ALIASED, target_tokens=2_500_000, weight=2.5),
            DatasetSpec(source=SMOLTALK_APIGEN_DECISION, target_tokens=1_500_000, weight=1.5),
            DatasetSpec(source=SMOLTALK_APIGEN_MISSING, target_tokens=1_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_APIGEN_UNRELATED, target_tokens=1_000_000, weight=1.0),
            DatasetSpec(source=WHEN2CALL_ASK, target_tokens=1_000_000, weight=1.0),
            DatasetSpec(source=WHEN2CALL_REFUSE, target_tokens=1_000_000, weight=1.0),
            DatasetSpec(source=HERMES_FUNCTION_CALLING, target_tokens=2_000_000, weight=2.0),
            # Vision. 18M tokens, 3x the original 40M run's vision budget.
            DatasetSpec(source=CHARTQA, target_tokens=7_000_000, weight=7.0),
            DatasetSpec(source=TEXTVQA, target_tokens=7_000_000, weight=7.0),
            DatasetSpec(source=COCO_CAPTIONS, target_tokens=4_000_000, weight=4.0),
        ],
        eval_datasets=[
            DatasetSpec(source=TEAPOT_CHAT, target_tokens=200_000),
            DatasetSpec(source=SYNTHQA_TEST, target_tokens=200_000),
            DatasetSpec(source=SQUAD_V2_VAL, target_tokens=200_000),
            DatasetSpec(source=HOTPOT_VAL, target_tokens=100_000),
            DatasetSpec(source=SMOLTALK_APIGEN_TEST, target_tokens=100_000),
            DatasetSpec(source=WHEN2CALL_TEST, target_tokens=100_000),
            DatasetSpec(source=SMOLTALK_CONSTRAINTS_TEST, target_tokens=100_000),
            DatasetSpec(source=CHARTQA_VAL, target_tokens=100_000),
            DatasetSpec(source=TEXTVQA_VAL, target_tokens=100_000),
            DatasetSpec(source=COCO_CAPTIONS_VAL, target_tokens=100_000),
        ],
    )
    return TrainingConfig(
        model=ModelConfig(
            model_type="custom",
            hidden_size=768,
            layers=16,
            heads=12,
            kv_heads=4,
            intermediate=2048,
            seq_len=2048,
            custom_config_cls=build_vl_config_32,
            custom_model_cls=TeapotVLForCausalLM,
        ),
        phases=[sft],
        init_from=init_from,
        tokenizer="teapotai/teapot1beta",
        chat_format="smollm",
        batch_size=1,
        grad_accum=16,
        lr=1e-4,
    )


def main():
    trainer = TeapotTrainer(build_config())
    trainer.qualitative = True
    trainer.eval_example_cap = 64
    trainer.resume_every_tokens = RESUME_EVERY_TOKENS
    trainer.train(fresh=True)


if __name__ == "__main__":
    main()
