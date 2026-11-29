"""Dedicated teapot1 SFT from the 63B base. Not the 2191bc probe mix.

Do not edit train.py. First 250M ran from pretrain_63000018944tok (base,
not _sft) with writing in the mix. 250M wash check: SQuAD F1 0.241 vs
probe 0.650. Writing is frozen: smol-summarize and smol-rewrite train
shares are 0. Remainder is 250M from the 250M checkpoint (not from 0).
Peak lr 6e-4. Eager. Eval F1/EM at r=1, 2, and 4. When2Call is eval-only.

Train draws reasoning_effort in {1, 2, 4} with weights 10/3/1 so half of
wall time is at r=1.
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
from teapottrainer.trainer import _unwrap

# 250M wash-check weights (same snapshot as r2/r4). Not the 63B _sft probe.
INIT_FROM = "runs/teapot-SmolLM2-135M-dcbbef/checkpoints/sft_250039453tok_r1"
REASONING_CHOICES = (1, 2, 4)
REASONING_WEIGHTS = (10, 3, 1)


def set_reasoning_effort_1_2_4(model, phase: str) -> None:
    """Draw r=1,2,4 with weights 10/3/1. Half of wall time is at r=1.

    Cost is proportional to r, so 10*1 + 3*2 + 1*4 = 20 units and r=1 is 10/20.
    """
    name = str(phase or "")
    if name == "sft" or name.endswith("_sft"):
        effort = int(random.choices(REASONING_CHOICES, weights=REASONING_WEIGHTS, k=1)[0])
    else:
        effort = 1
    model.config.reasoning_effort = effort


class DedicatedTrainer(TeapotTrainer):
    """Same loop as TeapotTrainer, with F1/EM scored at r=1, 2, and 4."""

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
        combined: dict[str, float] = {}
        try:
            for effort in REASONING_CHOICES:
                live.config.reasoning_effort = effort
                part = super().run_evaluation_suite(
                    model,
                    tokenizer,
                    f"{phase_name}_r{effort}",
                    global_step,
                    update_best=update_best,
                    metric_group=metric_group,
                )
                for key, value in (part or {}).items():
                    combined[f"r{effort}/{key}"] = value
        finally:
            live.config.reasoning_effort = previous
        return combined


def build_config() -> TrainingConfig:
    # Remainder to 500M. Non-writing shares stay; 250M budget scales them.
    # Phase-end eval at 250M of this stretch (500M total).
    checkpoints = CheckpointRule(every_tokens=250_000_000, every_percent=100.0)
    supervised = TrainingPhase(
        name="sft",
        token_budget=250_000_000,
        datasets=[
            DatasetSpec(source=SYNTHQA_ANSWERABLE, target_tokens=12_500_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_UNANSWERABLE, target_tokens=15_000_000, weight=4.0),
            DatasetSpec(source=SYNTHQA_CONTRASTIVE, target_tokens=12_500_000, weight=4.0),
            DatasetSpec(source=teapot_chat.train, target_tokens=40_000_000, weight=4.0),
            DatasetSpec(source=ultrachat.train, target_tokens=82_500_000, weight=4.0),
            # Writing frozen: smol-summarize / smol-rewrite train shares are 0.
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
        before_batch=[set_reasoning_effort_1_2_4],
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
    trainer = DedicatedTrainer(config=config)
    trainer.eval_example_cap = 1000
    trainer.lm_eval_batches = 64
    # fresh=False continues checkpoints/resume after a crash. First launch has
    # no resume in this run dir, so init_from loads the 63B base.
    trainer.train(fresh=False)


if __name__ == "__main__":
    main()
