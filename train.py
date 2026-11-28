"""Train a ~480M teapot from scratch for 100B tokens.

The shape is the 24-layer Llama: hidden size 1280, 20 query heads, 5 key/value
heads (GQA, head dim 64), SwiGLU width 3456, RoPE theta 500,000, position
table 2,048. Tied embeddings and the SmolLM vocabulary of 49,152 put the
language model at 479,786,240 parameters. teapotai/teapotembedding is loaded
when the model is built and stays a sidecar; it is not in that 500M count.
Nothing is loaded from 2191bc. The 135M / 66B recipe that launched that run
is frozen in recipes/train_2191bc.py and recipes/2191bc.json.

Pretrain is 100B tokens, one decoder pass, compiled, peaked at 2e-3. The mix
is the same 40/15/15/10/10/10 as 2191bc, scaled to 100B: FineWeb-Edu 40%,
DCLM-Edu 15%, FineMath 15%, InfiWebMath 10%, Stack-Edu 10%, Cosmopedia 10%.
Cosine after 2% warmup (~2B tokens), floor 0.1x peak. AdamW is decoupled,
betas (0.9, 0.95), eps 1e-8, weight decay 0.1 on matrices and 0 on 1D.

Every 20B tokens the trainer saves that base checkpoint, scores the holdouts,
trains a 126.5M supervised probe copy, and then continues the same pretrain
optimizer. There is no 3B-cadence probe and no bridge. The probe mix is the
same 126.5M recipe 2191bc used; it is a transfer read, not the dedicated
post-pretrain SFT. That later job is 1.0-2.0B, QnA-first, and is not this
cosine run. on_complete trains one more probe from the finished 100B weights,
so the copies are at 20B, 40B, 60B, 80B, and 100B.

A crash continues from checkpoints/resume. A supervised copy that already
wrote metrics.json is not trained again. fresh=False is what makes that
resume happen. The first launch still builds a new model, because init_from
is empty.
"""

import random

from teapottrainer import (
    CheckpointRule,
    DatasetSpec,
    HERMES_FUNCTION_CALLING,
    HOTPOT_CONTRASTIVE,
    ModelConfig,
    SMOLTALK_APIGEN_ALIASED,
    SMOLTALK_APIGEN_DECISION,
    SMOLTALK_APIGEN_MISSING,
    SMOLTALK_APIGEN_UNRELATED,
    SMOLTALK_CONSTRAINTS,
    SMOLTALK_METAMATH,
    SMOLTALK_OPENHERMES,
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
    WHEN2CALL_ASK,
    WHEN2CALL_REFUSE,
    alpaca,
    build_rag_config,
    coqa,
    cosmopedia,
    dclm_edu,
    drop,
    fineweb_edu,
    finemath,
    fork_phase,
    gsm8k,
    hotpot,
    infiwebmath,
    smoltalk_apigen_aliased,
    smoltalk_apigen_decision,
    smoltalk_constraints,
    smoltalk_openhermes,
    squad_v2,
    stack_edu,
    synthqa,
    teapot_chat,
    ultrachat,
    when2call,
)


def set_reasoning_effort(model, phase: str) -> None:
    """Assign ``reasoning_effort`` for this batch. Any model config can hold it.

    Pretrain and eval stay at one pass. The bridge draws 1 through 4. A phase
    named ``sft`` or ending in ``_sft`` draws 1 through 10, half of them at 1.
    """
    name = str(phase or "")
    if name == "bridge":
        effort = int(random.randint(1, 4))
    elif name == "sft" or name.endswith("_sft"):
        choices = list(range(1, 11))
        # 9 / 18 of the draws are 1. Each of 2..10 is 1 / 18.
        weights = [9, *([1] * (len(choices) - 1))]
        effort = int(random.choices(choices, weights=weights, k=1)[0])
    else:
        effort = 1
    model.config.reasoning_effort = effort


def build_config() -> TrainingConfig:
    # From-scratch 24-layer Llama. The pack window is the whole position table.
    # Interior checkpoints are every 20B tokens. Percent 100 cannot fire one.
    checkpoints = CheckpointRule(every_tokens=20_000_000_000, every_percent=100.0)
    # 126.5M supervised tokens, the same probe mix as 2191bc. FineWeb replay is
    # 24M. The fork below trains this mix from a saved base and leaves that
    # base's optimizer alone. It is not a trailing SFT phase.
    probe = TrainingPhase(
        name="sft",
        token_budget=126_500_000,
        datasets=[
            DatasetSpec(source=fineweb_edu.train, target_tokens=24_000_000, weight=1.0),
            DatasetSpec(source=ultrachat.train, target_tokens=8_000_000, weight=1.0),
            # One pass after the 5% holdout. The set is about 5M supervised tokens.
            DatasetSpec(source=alpaca.train, target_tokens=5_000_000, weight=1.0),
            # Small sets. Weight 4 keeps them in the draw until their budgets fill.
            DatasetSpec(source=teapot_chat.train, target_tokens=14_000_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_ANSWERABLE, target_tokens=10_000_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_UNANSWERABLE, target_tokens=6_000_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_CONTRASTIVE, target_tokens=6_000_000, weight=4.0),
            DatasetSpec(source=SQUAD_V2_ANSWERABLE, target_tokens=5_000_000, weight=1.0),
            DatasetSpec(source=SQUAD_V2_UNANSWERABLE, target_tokens=2_500_000, weight=1.0),
            DatasetSpec(source=SQUAD_V2_CONTRASTIVE, target_tokens=3_000_000, weight=1.0),
            DatasetSpec(source=hotpot.train, target_tokens=3_000_000, weight=1.0),
            DatasetSpec(source=HOTPOT_CONTRASTIVE, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=drop.train, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=coqa.train, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=gsm8k.train, target_tokens=4_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_METAMATH, target_tokens=6_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_APIGEN_ALIASED, target_tokens=4_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_APIGEN_DECISION, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_APIGEN_MISSING, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_APIGEN_UNRELATED, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=WHEN2CALL_ASK, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=WHEN2CALL_REFUSE, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=HERMES_FUNCTION_CALLING, target_tokens=3_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_CONSTRAINTS, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_SYSTEMCHATS, target_tokens=2_000_000, weight=1.0),
            DatasetSpec(source=SMOLTALK_OPENHERMES, target_tokens=3_000_000, weight=1.0),
        ],
        eval_datasets=[
            DatasetSpec(source=fineweb_edu.train, target_tokens=1_000_000),
            DatasetSpec(source=smoltalk_constraints.test, target_tokens=200_000),
            DatasetSpec(source=smoltalk_apigen_decision.test, target_tokens=200_000),
            DatasetSpec(source=smoltalk_apigen_aliased.test, target_tokens=200_000),
            DatasetSpec(source=when2call.test, target_tokens=200_000),
            DatasetSpec(source=squad_v2.validation, target_tokens=200_000),
            DatasetSpec(source=hotpot.validation, target_tokens=200_000),
            DatasetSpec(source=synthqa.test, target_tokens=200_000),
            DatasetSpec(source=drop.validation, target_tokens=200_000),
            DatasetSpec(source=coqa.validation, target_tokens=200_000),
            DatasetSpec(source=gsm8k.test, target_tokens=200_000),
            DatasetSpec(source=teapot_chat.train, target_tokens=200_000),
            # Loss only. UltraChat has a real test split. OpenHermes and Alpaca
            # are train files, so the scorer uses the same 5% holdout training skips.
            DatasetSpec(source=ultrachat.test, target_tokens=200_000),
            DatasetSpec(source=smoltalk_openhermes.train, target_tokens=200_000),
            DatasetSpec(source=alpaca.train, target_tokens=200_000),
        ],
        lr=6e-4,
        compile=False,
        checkpoint=checkpoints,
        before_batch=[set_reasoning_effort],
        fork=True,
        fork_required=True,
        fork_from="latest",
        load_fork=False,
        task_eval=False,
        eval_during=False,
        save=False,
    )
    copy_at_checkpoint = fork_phase(probe)
    return TrainingConfig(
        model=ModelConfig(
            model_type="custom",
            hidden_size=1280,
            num_hidden_layers=24,
            num_attention_heads=20,
            num_key_value_heads=5,
            intermediate_size=3456,
            max_position_embeddings=2048,
            custom_config_cls=build_rag_config,
            custom_model_cls=TeapotForCausalLM,
        ),
        phases=[
            # 100B tokens. 40/15/15/10/10/10. Compiled, one pass, peak 2e-3.
            TrainingPhase(
                name="pretrain",
                token_budget=100_000_000_000,
                datasets=[
                    DatasetSpec(source=fineweb_edu.train, target_tokens=40_000_000_000, weight=1.0),
                    DatasetSpec(source=dclm_edu.train, target_tokens=15_000_000_000, weight=1.0),
                    DatasetSpec(source=finemath.train, target_tokens=15_000_000_000, weight=1.0),
                    DatasetSpec(source=infiwebmath.train, target_tokens=10_000_000_000, weight=1.0),
                    DatasetSpec(source=stack_edu.train, target_tokens=10_000_000_000, weight=1.0),
                    DatasetSpec(source=cosmopedia.train, target_tokens=10_000_000_000, weight=1.0),
                ],
                eval_datasets=probe.eval_datasets,
                lr=2e-3,
                compile=True,
                checkpoint=checkpoints,
                before_batch=[set_reasoning_effort],
                on_checkpoint=[copy_at_checkpoint],
                on_complete=[copy_at_checkpoint],
                task_eval=False,
                reset_step=True,
                save=True,
            ),
        ],
        tokenizer="HuggingFaceTB/SmolLM2-135M",
        chat_format="smollm",
        init_from=None,
        batch_size=8,
        grad_accum=16,
        weight_decay=0.1,
        sft_lr=6e-4,
        sft_datasets=probe.datasets,
    )


def main():
    config = build_config()
    trainer = TeapotTrainer(config=config)
    # 1,000 rows from each task split. Smaller splits are scored whole.
    trainer.eval_example_cap = 1000
    # 64 sequences of 2,048 tokens. Holdout loss is reported, not an auto-stop.
    trainer.lm_eval_batches = 64
    # fresh=False continues checkpoints/resume when a previous launch died.
    # The first launch has no resume, and init_from is empty, so the model is new.
    trainer.train(fresh=False)


if __name__ == "__main__":
    main()
