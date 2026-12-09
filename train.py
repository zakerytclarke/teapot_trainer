"""Train a ~776.6M shipped teapot (LM + MiniLM) for ~28.7B tokens (4 weeks).

Architecture is exact teapot: TeapotForCausalLM with built-in RAG and looped
recurrence. Only width and depth scale vs 2191bc. RAG encoder is
``sentence-transformers/all-MiniLM-L6-v2`` (Zakery: MiniLM > teapotembedding);
weights ship in the checkpoint safetensors with the LM.

Research-locked shape (docs/777m-arch-research.md):
25 layers, hidden 1536, 12 query / 3 KV heads (GQA 4:1, head dim **128**),
SwiGLU **4608** (3.0×d, multiple of 256), aspect d/L ≈ 61.4, RoPE theta
500,000, pack window 2048, vocab 49,152 tied I/O once.
Measured: LM 753,873,408 + MiniLM 22,713,216 = **776,586,624** shipped.

Attention: HuggingFace Llama SDPA (``_attn_implementation="sdpa"``). Do **not**
install the ``flash_attn`` FA2 package; PyTorch SDPA Flash on the 5090 is the
intended path.

Pretrain: 28.7B tokens, r=1, compiled, peak lr 1.5e-3. Locked mix keeps the
2191bc math core (FineMath 15 + Infi 10 = 25%) and adds StackExchange / peS2o /
tool-format by shaving FineWeb, DCLM, and Cosmopedia:
FW36 / DCLM13 / FineMath15 / Infi10 / Stack10 / Cosmo8 / SE3 / peS2o3 / tools2.
Cosine after 2% warmup, floor 0.1x. Embedder frozen.
Probes every 2.87B (~10% of the horizon): **100M** SFT shaped like the 135M
126.5M probe (PR #30 / recipes/train_2191bc.py): SQuAD+contrastive, Hotpot,
DROP, SynthQA (no json), large teapot-chat, thin UltraChat/writing; QnA
abstain targets ≤25%; false-refusal reported beside abstain. Peak lr 3e-4.
No bridge. Dedicated S4 tools SFT is later, not this cosine job.

Live 2191bc is untouched. The 135M recipe that launched it is frozen in
recipes/train_2191bc.py. Do not push to teapotai/teapot1 main from here.
"""

from teapottrainer import (
    CheckpointRule,
    DatasetSpec,
    EarlyStop,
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
    hermes_lm,
    hotpot,
    infiwebmath,
    pes2o,
    smoltalk_apigen_aliased,
    smoltalk_apigen_aliased_lm,
    smoltalk_constraints,
    squad_v2,
    stack_edu,
    stackexchange,
    synthqa,
    teapot_chat,
    ultrachat,
    when2call,
)

# Exact measured counts from TeapotForCausalLM(build_rag_config(...)).
EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LM_PARAMS = 753_873_408
EMBEDDER_PARAMS = 22_713_216
SHIPPED_PARAMS = LM_PARAMS + EMBEDDER_PARAMS  # 776,586,624

# Live 777M run directory. Probe-mix changes must not fork the resume path.
LIVE_OUTPUT_DIR = "./runs/teapot-SmolLM2-135M-49baab"
PROBE_TOKENS = 100_000_000


def build_777m_rag_config(**kwargs):
    """Same teapot LM recipe as build_rag_config, with MiniLM + SDPA locked."""
    kwargs.setdefault("embedder_name", EMBEDDER_NAME)
    cfg = build_rag_config(**kwargs)
    # Prefer PyTorch SDPA Flash on the 5090; do not install flash_attn (FA2).
    cfg._attn_implementation = "sdpa"
    return cfg


def set_reasoning_effort_777m_r1(model, phase: str) -> None:
    """Force r=1 for pretrain and mid-train probes (product default)."""
    model.config.reasoning_effort = 1


def freeze_embedder_777m(model, phase: str) -> None:
    """Keep MiniLM frozen; weights still ship in every checkpoint safetensors."""
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_777m_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._777m_embedder_frozen = True
    n_params = sum(param.numel() for param in embedder.parameters())
    name = getattr(getattr(model, "config", None), "embedder_name", EMBEDDER_NAME)
    print(f" Frozen {name} ({n_params:,} params). Retriever untrained this run.")


def build_probe_mix() -> list[DatasetSpec]:
    """~100M probe shaped like the 135M 126.5M mix (scaled + abstain clamp).

    UltraChat/writing stay thin vs the old 32M dual-stage probe. Teapot-chat
    and SQuAD(+contrastive) get the product-facing share. QnA abstain targets
    (unanswerable + contrastive) stay ≤25% of QnA tokens. SynthQA formatters
    drop json rows and balance True/False.
    """
    return [
        DatasetSpec(source=fineweb_edu.train, target_tokens=20_000_000, weight=1.0),
        DatasetSpec(source=ultrachat.train, target_tokens=6_300_000, weight=1.0),
        DatasetSpec(source=alpaca.train, target_tokens=4_000_000, weight=1.0),
        DatasetSpec(source=teapot_chat.train, target_tokens=18_000_000, weight=4.0),
        DatasetSpec(source=SYNTHQA_ANSWERABLE, target_tokens=8_000_000, weight=4.0),
        DatasetSpec(source=SYNTHQA_UNANSWERABLE, target_tokens=1_100_000, weight=4.0),
        DatasetSpec(source=SYNTHQA_CONTRASTIVE, target_tokens=1_200_000, weight=4.0),
        DatasetSpec(source=SQUAD_V2_ANSWERABLE, target_tokens=5_000_000, weight=1.0),
        DatasetSpec(source=SQUAD_V2_UNANSWERABLE, target_tokens=1_400_000, weight=1.0),
        DatasetSpec(source=SQUAD_V2_CONTRASTIVE, target_tokens=1_900_000, weight=1.0),
        DatasetSpec(source=hotpot.train, target_tokens=2_400_000, weight=1.0),
        DatasetSpec(source=HOTPOT_CONTRASTIVE, target_tokens=400_000, weight=1.0),
        DatasetSpec(source=drop.train, target_tokens=1_600_000, weight=1.0),
        DatasetSpec(source=coqa.train, target_tokens=1_600_000, weight=1.0),
        DatasetSpec(source=gsm8k.train, target_tokens=3_200_000, weight=1.0),
        DatasetSpec(source=SMOLTALK_METAMATH, target_tokens=4_700_000, weight=1.0),
        DatasetSpec(source=SMOLTALK_APIGEN_ALIASED, target_tokens=3_200_000, weight=1.0),
        DatasetSpec(source=SMOLTALK_APIGEN_DECISION, target_tokens=1_600_000, weight=1.0),
        DatasetSpec(source=SMOLTALK_APIGEN_MISSING, target_tokens=1_600_000, weight=1.0),
        DatasetSpec(source=SMOLTALK_APIGEN_UNRELATED, target_tokens=1_600_000, weight=1.0),
        DatasetSpec(source=WHEN2CALL_ASK, target_tokens=1_600_000, weight=1.0),
        DatasetSpec(source=WHEN2CALL_REFUSE, target_tokens=1_600_000, weight=1.0),
        DatasetSpec(source=HERMES_FUNCTION_CALLING, target_tokens=2_400_000, weight=1.0),
        DatasetSpec(source=SMOLTALK_CONSTRAINTS, target_tokens=1_600_000, weight=1.0),
        DatasetSpec(source=SMOLTALK_SYSTEMCHATS, target_tokens=1_600_000, weight=1.0),
        DatasetSpec(source=SMOLTALK_OPENHERMES, target_tokens=2_400_000, weight=1.0),
    ]


def build_probe_eval() -> list[DatasetSpec]:
    """Existing 777M suite + DROP/GSM8K/When2Call held out like 2191bc."""
    return [
        DatasetSpec(source=fineweb_edu.train, target_tokens=1_000_000),
        DatasetSpec(source=smoltalk_constraints.test, target_tokens=200_000),
        DatasetSpec(source=smoltalk_apigen_aliased.test, target_tokens=200_000),
        DatasetSpec(source=when2call.test, target_tokens=200_000),
        DatasetSpec(source=squad_v2.validation, target_tokens=200_000),
        DatasetSpec(source=hotpot.validation, target_tokens=200_000),
        DatasetSpec(source=synthqa.test, target_tokens=200_000),
        DatasetSpec(source=drop.validation, target_tokens=200_000),
        DatasetSpec(source=gsm8k.test, target_tokens=200_000),
        DatasetSpec(source=teapot_chat.train, target_tokens=200_000),
        DatasetSpec(source=ultrachat.test, target_tokens=200_000),
    ]


def build_config() -> TrainingConfig:
    # ~10% of 28.7B. Eleven probes including on_complete at the cosine end.
    checkpoints = CheckpointRule(every_tokens=2_870_000_000, every_percent=100.0)
    hooks = [set_reasoning_effort_777m_r1, freeze_embedder_777m]
    probe_datasets = build_probe_mix()
    assert sum(spec.target_tokens for spec in probe_datasets) == PROBE_TOKENS
    probe = TrainingPhase(
        name="sft",
        token_budget=PROBE_TOKENS,
        datasets=probe_datasets,
        eval_datasets=build_probe_eval(),
        lr=3e-4,
        compile=False,
        checkpoint=checkpoints,
        before_batch=hooks,
        fork=True,
        fork_required=True,
        fork_from="latest",
        load_fork=False,
        task_eval=False,
        eval_during=False,
        save=False,
    )
    copy_at_checkpoint = fork_phase(probe)
    config = TrainingConfig(
        model=ModelConfig(
            model_type="custom",
            hidden_size=1536,
            num_hidden_layers=25,
            num_attention_heads=12,
            num_key_value_heads=3,
            intermediate_size=4608,
            max_position_embeddings=2048,
            custom_config_cls=build_777m_rag_config,
            custom_model_cls=TeapotForCausalLM,
        ),
        phases=[
            TrainingPhase(
                name="pretrain",
                token_budget=28_700_000_000,
                datasets=[
                    DatasetSpec(source=fineweb_edu.train, target_tokens=10_332_000_000, weight=1.0),
                    DatasetSpec(source=dclm_edu.train, target_tokens=3_731_000_000, weight=1.0),
                    DatasetSpec(source=finemath.train, target_tokens=4_305_000_000, weight=1.0),
                    DatasetSpec(source=infiwebmath.train, target_tokens=2_870_000_000, weight=1.0),
                    DatasetSpec(source=stack_edu.train, target_tokens=2_870_000_000, weight=1.0),
                    DatasetSpec(source=cosmopedia.train, target_tokens=2_296_000_000, weight=1.0),
                    DatasetSpec(source=stackexchange.train, target_tokens=861_000_000, weight=1.0),
                    DatasetSpec(source=pes2o.train, target_tokens=861_000_000, weight=1.0),
                    DatasetSpec(source=hermes_lm.train, target_tokens=287_000_000, weight=1.0),
                    DatasetSpec(source=smoltalk_apigen_aliased_lm.train, target_tokens=287_000_000, weight=1.0),
                ],
                eval_datasets=probe.eval_datasets,
                lr=1.5e-3,
                compile=True,
                checkpoint=checkpoints,
                early_stop=EarlyStop(
                    metric="fineweb",
                    window_tokens=20_000_000_000,
                    min_delta=0.02,
                    patience=1,
                ),
                before_batch=hooks,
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
        # Research lock preferred 22×6; live 5090 OOMed at 22×6 and 20×7 after
        # compile warmup (~30 GB). Final §5.2 fallback: 16×8×2048 = 262,144
        # global tokens/step (matches e2e 8×16 global).
        batch_size=16,
        grad_accum=8,
        weight_decay=0.1,
        sft_lr=3e-4,
        sft_datasets=probe.datasets,
        output_dir=LIVE_OUTPUT_DIR,
    )
    # ``_mirror_phases`` clears ``sft_datasets`` when there is no trailing sft
    # phase. Restore the probe mix so resume hashes and readers still see it.
    config.sft_datasets = list(probe.datasets)
    config.sft_lr = 3e-4
    config.output_dir = LIVE_OUTPUT_DIR
    return config


def main():
    print(
        f"777M teapot launch: LM {LM_PARAMS:,} + {EMBEDDER_NAME} "
        f"{EMBEDDER_PARAMS:,} = {SHIPPED_PARAMS:,} shipped "
        f"({SHIPPED_PARAMS / 1e6:.3f}M). Arch 25L / d1536 / 12q3kv / hd128 / "
        f"ff4608 · SDPA. r=1. pack 16×8×2048. "
        f"Mix FW36/DCLM13/FM15/Infi10/Stack10/Cosmo8/SE3/peS2o3/tools2. "
        f"Probe SFT {PROBE_TOKENS // 1_000_000}M (135M-shaped)."
    )
    config = build_config()
    trainer = TeapotTrainer(config=config)
    # Probe evals capped near the e2e plan (~200 rows/family).
    trainer.eval_example_cap = 200
    trainer.lm_eval_batches = 64
    trainer.train(fresh=False)


if __name__ == "__main__":
    main()
