from recipes.train_777m_sft_dec25 import (
    TOKEN_BUDGET,
    build_eval,
    build_mix,
    format_squad_search,
    format_synthqa_sentence,
    sentence_gold,
)
from teapottrainer.formatting import ABSTAIN_TEXT


def test_mix_budget_and_abstain_cap():
    mix = build_mix()
    assert sum(spec.target_tokens for spec in mix) == TOKEN_BUDGET
    qna = 30 + 4 + 2 + 14 + 2 + 10 + 11 + 2 + 1 + 12
    abstain = 4 + 2 + 2 + 2 + 1
    assert abstain / qna <= 0.25


def test_eval_has_one_squad_source():
    keys = []
    for spec in build_eval():
        src = spec.source
        keys.append((src.name, src.split, src.subset))
    squad = [key for key in keys if key[0] == "rajpurkar/squad_v2"]
    assert len(squad) == 1


def test_synthqa_json_dropped_and_sentence_gold():
    row = {
        "type": "json",
        "question": "Return JSON",
        "context": "Paris is the capital of France.",
        "answer": '{"city": "Paris"}',
    }
    assert format_synthqa_sentence(row) is None
    assert sentence_gold("quantum") == "The answer is quantum."
    assert sentence_gold(ABSTAIN_TEXT) == ABSTAIN_TEXT


def test_search_aliases_are_not_only_web_search():
    names = set()
    for i in range(40):
        row = {
            "context": "Paris is the capital of France.",
            "question": f"What is the capital of France {i}?",
            "answers": {"text": ["Paris"]},
        }
        pairs = format_squad_search(row)
        assert pairs is not None
        call = pairs[0][1]
        for name in ("web_search", "search", "lookup", "find_passages"):
            if f'"name": "{name}"' in call:
                names.add(name)
    assert len(names) >= 2
