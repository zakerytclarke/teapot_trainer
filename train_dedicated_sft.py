"""Dedicated teapot1 SFT from the 63B base. Not the 2191bc probe mix.

Do not edit train.py. This recipe is a new run: 500M tokens from
pretrain_63000018944tok (base, not _sft). Peak lr 6e-4. Eager. Eval at
250M then 500M. When2Call is eval-only.
"""

import random

from teapottrainer import (
    CheckpointRule,
    DatasetSpec,
    HERMES_FUNCTION_CALLING,
    ModelConfig,
    SMOLTALK_APIGEN_ALIASED,
    SMOLTALK_APIGEN_DECISION,
    SMOLTALK_APIGEN_MISSING,
    SMOLTALK_CONSTRAINTS,
    SMOLTALK_REWRITE,
    SMOLTALK_SUMMARIZE,
    SMOLTALK_SYSTEMCHATS,
    SQUAD_V2_ANSWERABLE,
    SQUAD_V2_CONTRASTIVE,
    SQUAD_V2_UNANSWERABLE,
    SYNTHQA_ANSWERABLE,
    SYNTHQA_CONTRASTIVE,
    SYNTHQA_UNANSWERABLE,
    TeapotForCausalLM,
    TeapotTrainer,
    TrainingConfig,
    TrainingPhase,
    build_rag_config,
    fineweb_edu,
    gsm8k,
    hotpot,
    smoltalk_apigen_aliased,
    smoltalk_apigen_decision,
    smoltalk_constraints,
    squad_v2,
    synthqa,
    teapot_chat,
    ultrachat,
    when2call,
)

INIT_FROM = "runs/teapot-SmolLM2-135M-2191bc/checkpoints/pretrain_63000018944tok"


def set_reasoning_effort(model, phase: str) -> None:
    """Assign ``reasoning_effort`` for this batch. Any model config can hold it.

    Pretrain and eval stay at one pass. A phase named ``sft`` or ending in
    ``_sft`` draws 1 through 10, half of them at 1.
    """
    name = str(phase or "")
    if name == "sft" or name.endswith("_sft"):
        choices = list(range(1, 11))
        weights = [9, *([1] * (len(choices) - 1))]
        effort = int(random.choices(choices, weights=weights, k=1)[0])
    else:
        effort = 1
    model.config.reasoning_effort = effort


def build_config() -> TrainingConfig:
    # 500M first decision. Interior eval at 250M; phase-end eval at 500M.
    checkpoints = CheckpointRule(every_tokens=250_000_000, every_percent=100.0)
    supervised = TrainingPhase(
        name="sft",
        token_budget=500_000_000,
        datasets=[
            DatasetSpec(source=SYNTHQA_ANSWERABLE, target_tokens=12_500_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_UNANSWERABLE, target_tokens=15_000_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_CONTRASTIVE, target_tokens=12_500_000, weight=4.0),
            DatasetSpec(source=teapot_chat.train, target_tokens=40_000_000, weight=4.0),
            DatasetSpec(source=ultrachat.train, target_tokens=82_500_000, weight=4.0),
            DatasetSpec(source=SMOLTALK_SUMMARIZE, target_tokens=30_000_000, weight=4.0),
            DatasetSpec(source=SMOLTALK_REWRITE, target_tokens=30_000_000, weight=4.0),
            DatasetSpec(source=SQUAD_V2_ANSWERABLE, target_tokens=45_000_000, weight=1.0),
            DatasetSpec(source=SQUAD_V2_UNANSWERABLE, target_tokens=40_000_000, weight=1.0),
            DatasetSpec(source=SQUAD_V2_CONTRASTIVE, target_tokens=20_000_000, weight=1.0),
            DatasetSpec(source=hotpot.train, target_tokens=25_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_SYSTEMCHATS, target_tokens=5_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_CONSTRAINTS, target_tokens=5_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_APIGEN_ALIASED, target_tokens=60_000_000, weight=4.0),
            DatasetSpec(source=SMOLTALK_APIGEN_DECISION, target_tokens=7_500_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_APIGEN_MISSING, target_tokens=5_000_000, weight=1.0),
            DatasetSpec(source=HERMES_FUNCTION_CALLING, target_tokens=20_000_000, weight=1.0),
            DatasetSpec(source=gsm8k.train, target_tokens=20_000_000, weight=1.0),
            DatasetSpec(source=fineweb_edu.train, target_tokens=25_000_000, weight=1.0),
        ],
        eval_datasets=[
            DatasetSpec(source=fineweb_edu.train, target_tokens=1_000_000),
            DatasetSpec(source=synthqa.test, target_tokens=200_000),
            DatasetSpec(source=squad_v2.validation, target_tokens=200_000),
            DatasetSpec(source=hotpot.validation, target_tokens=200_000),
            DatasetSpec(source=ultrachat.test, target_tokens=200_000),
            DatasetSpec(source=teapot_chat.train, target_tokens=200_000),
            DatasetSpec(source=SMOLTALK_SUMMARIZE, target_tokens=200_000),
            DatasetSpec(source=SMOLTALK_REWRITE, target_tokens=200_000),
            DatasetSpec(source=smoltalk_apigen_aliased.test, target_tokens=200_000),
            DatasetSpec(source=smoltalk_apigen_decision.test, target_tokens=200_000),
            DatasetSpec(source=smoltalk_constraints.test, target_tokens=200_000),
            DatasetSpec(source=gsm8k.test, target_tokens=200_000),
            # Transfer only. When2Call is not in the train mix.
            DatasetSpec(source=when2call.test, target_tokens=200_000),
        ],
        lr=6e-4,
        compile=False,
        checkpoint=checkpoints,
        before_batch=[set_reasoning_effort],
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
    trainer = TeapotTrainer(config=config)
    trainer.eval_example_cap = 1000
    trainer.lm_eval_batches = 64
    # fresh=False continues checkpoints/resume after a crash. First launch has
    # no resume in this run dir, so init_from loads the 63B base.
    trainer.train(fresh=False)


if __name__ == "__main__":
    main()
