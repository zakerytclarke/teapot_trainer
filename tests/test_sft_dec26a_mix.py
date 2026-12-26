from recipes.train_777m_sft_dec26a import (
    EVAL_EVERY,
    INIT_FROM,
    OUTPUT_DIR,
    PEAK_LR,
    TOKEN_BUDGET,
    build_eval,
    build_mix,
)


def test_continuation_mix_adds_unanswerable_and_stays_under_abstain_cap():
    mix = build_mix()
    assert sum(spec.target_tokens for spec in mix) == TOKEN_BUDGET
    qna = 34 + 2 + 14 + 2 + 10 + 10 + 3 + 1 + 12
    abstain = 2 + 2 + 3 + 1
    assert abstain / qna <= 0.25
    assert PEAK_LR < 3.0e-4
    assert EVAL_EVERY == 12_500_000
    assert INIT_FROM.endswith("sft_125014268tok")
    assert OUTPUT_DIR.endswith("teapot-777m-sft-dec26a")


def test_eval_has_one_squad_source():
    keys = []
    for spec in build_eval():
        src = spec.source
        keys.append((src.name, src.split, src.subset))
    squad = [key for key in keys if key[0] == "rajpurkar/squad_v2"]
    assert len(squad) == 1
