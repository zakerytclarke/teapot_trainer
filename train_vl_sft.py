"""~12h VL SFT on teapot1beta: text/assistant primary, vision grafted on.

Usage (Colab or local GPU)::

    pip install -e ".[vision]"
    python train_vl_sft.py

Or import the recipe::

    from train_vl_sft import build_config
    from teapottrainer import TeapotTrainer
    TeapotTrainer(build_config()).train(fresh=True)

``init_from`` defaults to ``teapotai/teapot1beta``. The run builds
``TeapotVLForCausalLM`` (RAG embedder + SigLIP + projector), freezes the
embedder and vision tower, and trains the LM + projector on a text-heavy mix
with ChartQA / TextVQA / COCO. Checkpoints and sample evals use the normal
``TeapotTrainer`` eval suite (teapot-chat, SynthQA, SQuAD, tools, vision).
"""

from __future__ import annotations

from teapottrainer import (
    CHARTQA,
    CHARTQA_VAL,
    CheckpointRule,
    COCO_CAPTIONS,
    COCO_CAPTIONS_VAL,
    DatasetSpec,
    HERMES_FUNCTION_CALLING,
    ModelConfig,
    SMOLTALK_APIGEN,
    SMOLTALK_APIGEN_TEST,
    SMOLTALK_CONSTRAINTS_TEST,
    SMOLTALK_OPENHERMES,
    SQUAD_V2,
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
    build_vl_config,
)
from teapottrainer.modeling_teapot_vl import TeapotVLForCausalLM

# ~40M supervised tokens: text/assistant/tools dominant, vision ~25%.
# On a 5090-class GPU this is sized for about half a day including evals.
TOKEN_BUDGET = 40_000_000


def build_config(
    *,
    init_from: str = "teapotai/teapot1beta",
    token_budget: int = TOKEN_BUDGET,
) -> TrainingConfig:
    """Text-primary VL SFT recipe with the standard teapottrainer eval suite."""
    sft = TrainingPhase(
        name="vl_sft",
        token_budget=token_budget,
        lr=1e-4,
        compile=False,
        task_eval=True,
        eval_during=True,
        checkpoint=CheckpointRule(every_tokens=10_000_000),
        datasets=[
            # --- grounded QnA (primary) ---
            DatasetSpec(source=TEAPOT_CHAT, target_tokens=8_000_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_ANSWERABLE, target_tokens=5_000_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_UNANSWERABLE, target_tokens=3_000_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_CONTRASTIVE, target_tokens=3_000_000, weight=4.0),
            DatasetSpec(source=SQUAD_V2, target_tokens=3_000_000, weight=2.0),
            # --- assistant formatting / editing / recommendations ---
            DatasetSpec(source=ULTRACHAT, target_tokens=4_000_000, weight=2.0),
            DatasetSpec(source=SMOLTALK_OPENHERMES, target_tokens=3_000_000, weight=2.0),
            # --- tool calling ---
            DatasetSpec(source=SMOLTALK_APIGEN, target_tokens=3_000_000, weight=2.0),
            DatasetSpec(source=HERMES_FUNCTION_CALLING, target_tokens=2_000_000, weight=1.5),
            # --- vision (charts, OCR, objects) ---
            DatasetSpec(source=CHARTQA, target_tokens=3_000_000, weight=2.0),
            DatasetSpec(source=TEXTVQA, target_tokens=2_000_000, weight=2.0),
            DatasetSpec(source=COCO_CAPTIONS, target_tokens=1_000_000, weight=1.5),
        ],
        eval_datasets=[
            DatasetSpec(source=TEAPOT_CHAT, target_tokens=200_000),
            DatasetSpec(source=SYNTHQA_TEST, target_tokens=200_000),
            DatasetSpec(source=SQUAD_V2_VAL, target_tokens=200_000),
            DatasetSpec(source=SMOLTALK_APIGEN_TEST, target_tokens=100_000),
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
            custom_config_cls=build_vl_config,
            custom_model_cls=TeapotVLForCausalLM,
        ),
        phases=[sft],
        init_from=init_from,
        tokenizer="teapotai/teapot1beta",
        chat_format="smollm",
        batch_size=1,
        grad_accum=16,
        lr=1e-4,
        # qualitative=True prints sample user/gold/pred at each eval checkpoint
    )


def main():
    config = build_config()
    # Show sample predictions in the eval logs.
    trainer = TeapotTrainer(config)
    trainer.qualitative = True
    trainer.eval_example_cap = 64
    trainer.train(fresh=True)


if __name__ == "__main__":
    main()
