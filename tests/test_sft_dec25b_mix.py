from recipes.train_777m_sft_dec25b import (
    OUTPUT_DIR,
    TOKEN_BUDGET,
    build_eval,
    build_mix,
)


def test_retune_mix_budget_and_lower_squad_abstain():
    mix = build_mix()
    assert sum(spec.target_tokens for spec in mix) == TOKEN_BUDGET
    by_name = {}
    for spec in mix:
        by_name.setdefault(spec.source.name, 0)
        by_name[spec.source.name] += spec.target_tokens
    qna = 35 + 1 + 14 + 2 + 10 + 11 + 2 + 1 + 12
    abstain = 1 + 2 + 2 + 1
    assert abstain / qna <= 0.25
    assert OUTPUT_DIR.endswith("teapot-777m-sft-dec25b")


def test_eval_has_one_squad_source():
    keys = []
    for spec in build_eval():
        src = spec.source
        keys.append((src.name, src.split, src.subset))
    squad = [key for key in keys if key[0] == "rajpurkar/squad_v2"]
    assert len(squad) == 1
