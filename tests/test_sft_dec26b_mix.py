from teapottrainer.chat_formats import use_chat_format

from recipes.train_777m_sft_dec26b import (
    ABSTAIN_QNA_CAP,
    DEC26A_UNANSWERABLE,
    EVAL_EVERY,
    FALSE_REFUSAL_STOP,
    INIT_FROM,
    MIX_M,
    OUTPUT_DIR,
    PEAK_LR,
    TOKEN_BUDGET,
    build_eval,
    build_mix,
    format_squad_contrastive_pair,
    format_synthqa_contrastive_pair,
)
from teapottrainer.formatting import ABSTAIN_TEXT


def test_short_run_pairs_abstain_and_stays_under_caps():
    mix = build_mix()
    assert sum(spec.target_tokens for spec in mix) == TOKEN_BUDGET
    assert MIX_M["squad_unanswerable"] <= DEC26A_UNANSWERABLE["squad_unanswerable"]
    assert MIX_M["synthqa_unanswerable"] <= DEC26A_UNANSWERABLE["synthqa_unanswerable"]
    qna = (
        MIX_M["squad_answerable"]
        + MIX_M["squad_unanswerable"]
        + MIX_M["squad_contrastive_pair"]
        + MIX_M["hotpot"]
        + MIX_M["hotpot_contrastive"]
        + MIX_M["drop"]
        + MIX_M["synthqa_answerable"]
        + MIX_M["synthqa_unanswerable"]
        + MIX_M["synthqa_contrastive"]
        + MIX_M["synthqa_contrastive_pair"]
        + MIX_M["teapot_chat"]
    )
    abstain = (
        MIX_M["squad_unanswerable"]
        + MIX_M["squad_contrastive_pair"] / 2
        + MIX_M["hotpot_contrastive"]
        + MIX_M["synthqa_unanswerable"]
        + MIX_M["synthqa_contrastive"]
        + MIX_M["synthqa_contrastive_pair"] / 2
    )
    assert abstain / qna <= ABSTAIN_QNA_CAP
    assert PEAK_LR == 3.0e-5
    assert EVAL_EVERY == 2_500_000
    assert TOKEN_BUDGET == 5_000_000
    assert FALSE_REFUSAL_STOP == 0.15
    assert INIT_FROM.endswith("sft_125014268tok")
    assert OUTPUT_DIR.endswith("teapot-777m-sft-dec26b")
    assert sum(MIX_M.values()) == 150


def test_contrastive_pair_keeps_answer_and_abstain_on_one_passage():
    squad_row = {
        "context": "Geneva is the center of the Calvinist movement. The river is nearby.",
        "question": "What Swiss city was the center of the Calvinist movement?",
        "answers": {"text": ["Geneva"]},
    }
    synth_row = {
        "type": "qa",
        "context": "Mark Rothko sold No. 6 in 2014 at the evening sale.",
        "question": "When was the painting sold?",
        "answer": "2014",
    }
    with use_chat_format("smollm"):
        squad = format_squad_contrastive_pair(squad_row)
        synth = format_synthqa_contrastive_pair(synth_row)
    assert squad is not None and len(squad) == 2
    assert "Geneva" in squad[0][1]
    assert squad[1][1] == ABSTAIN_TEXT
    assert squad_row["context"] in squad[0][0] and squad_row["context"] in squad[1][0]

    assert synth is not None and len(synth) == 2
    assert "2014" in synth[0][1]
    assert synth[1][1] == ABSTAIN_TEXT
    assert synth_row["context"] in synth[0][0] and synth_row["context"] in synth[1][0]


def test_eval_has_one_squad_source():
    keys = []
    for spec in build_eval():
        src = spec.source
        keys.append((src.name, src.split, src.subset))
    squad = [key for key in keys if key[0] == "rajpurkar/squad_v2"]
    assert len(squad) == 1
