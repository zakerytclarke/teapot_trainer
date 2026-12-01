"""Three context formats, the QnA row rules and the per-format eval scorer. CPU only."""

from collections import Counter

import pytest

import train_qa_formats as q
from teapottrainer.chat_formats import _SMOLLM, use_chat_format
from teapottrainer.formatting import ABSTAIN_TEXT, render_prompt
from teapottrainer.metrics import is_abstention, token_f1
from teapottrainer.qa_formats import (
    CONTEXT_FORMATS,
    answer_chunk_index,
    balance_copies,
    boolean_label,
    boolean_template,
    canonical_label,
    document_chunks,
    echoes_question,
    group_chunks,
    in_group_holdout,
    looks_json,
    noisy_question,
    pick_format,
    qa_messages,
    snippet_chunks,
    split_paragraphs,
    synthqa_row_kind,
)

DOC = (
    "**Job Title: Barista**\n\n"
    "The cafe is on Main Street and opens at 7 a.m.\n\n"
    "**Pay:**\n\n"
    "The hourly wage is $18.\n\n"
    "**Benefits:**\n\n"
    "Staff get free coffee and two weeks of paid leave."
)


@pytest.fixture
def smollm():
    with use_chat_format("smollm") as fmt:
        yield fmt


@pytest.fixture
def char_fit(monkeypatch):
    """Character-count stand-in for the tokenizer fit check."""
    monkeypatch.setattr(q.clean, "_fits", lambda p, a: bool(p.strip()) and bool(a.strip()) and (len(p) + len(a)) // 3 < 2048)
    monkeypatch.setattr(q, "_SYNTHQA_TRAIN_DOCS", ["Other shop.\n\nThe bakery opens at 6 a.m."])
    monkeypatch.setattr(q, "_SYNTHQA_COUNTS", {"yn": {"Yes": 30, "No": 10}, "tf": {"TRUE": 10, "FALSE": 10}})
    monkeypatch.setattr(q, "_SYNTHQA_BOOL_KEEP", set())
    monkeypatch.setattr(q, "_SYNTHQA_BOOL_INDEX", set())
    monkeypatch.setattr(q, "_HOTPOT_BOOL_KEEP", set())
    monkeypatch.setattr(q, "_HOTPOT_BOOL_INDEX", set())


def _synth_row(question, answer, kind, context=DOC):
    return {"context": context, "question": question, "answer": answer, "type": kind}


def _pair_shape(prompt: str) -> str:
    if "<|im_start|>tool" in prompt:
        return "tool"
    if prompt.count("<|im_start|>user") == 2:
        return "separate"
    return "inline"


def _train_side_doc():
    for i in range(200):
        doc = DOC + f"\n\nRef {i}."
        if not q.synthqa_is_dev(doc):
            return doc
    raise AssertionError("no train-side doc")


def _dev_doc():
    for i in range(200):
        doc = DOC + f"\n\nRef {i}."
        if q.synthqa_is_dev(doc):
            return doc
    raise AssertionError("no dev doc")


# --- shapes and rendering ---------------------------------------------------


def test_three_shapes():
    chunks = ["Chunk one.", "Chunk two."]
    tool = qa_messages("SYS", chunks, "Q?", "tool")
    assert [m["role"] for m in tool] == ["system", "tool", "tool", "user"]
    assert tool[-1]["content"] == "Q?"
    separate = qa_messages("SYS", chunks, "Q?", "separate")
    assert [m["role"] for m in separate] == ["system", "user", "user"]
    assert separate[1]["content"] == "Context:\nChunk one.\n\nChunk two." and separate[2]["content"] == "Q?"
    inline = qa_messages("SYS", chunks, "Q?", "inline")
    assert [m["role"] for m in inline] == ["system", "user"]
    assert inline[1]["content"] == "Context:\nChunk one.\n\nChunk two.\n\nQuestion: Q?"
    assert [m["role"] for m in qa_messages("SYS", [], "Q?", "tool")] == ["system", "user"]
    with pytest.raises(ValueError):
        qa_messages("SYS", chunks, "Q?", "xml")


def test_smollm_renders_tool_turns_verbatim(smollm):
    prompt = render_prompt(qa_messages("SYS", ["A.", "B."], "Q?", "tool"))
    assert prompt == (
        "<|im_start|>system\nSYS<|im_end|>\n"
        "<|im_start|>tool\nA.<|im_end|>\n"
        "<|im_start|>tool\nB.<|im_end|>\n"
        "<|im_start|>user\nQ?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_formats_without_tool_role_get_tool_result_user_turns():
    with use_chat_format("plain"):
        prompt = render_prompt(qa_messages("SYS", ["A."], "Q?", "tool"))
    assert "User: Tool result:\nA." in prompt and prompt.endswith("Assistant:\n")


def test_smollm_template_matches_teapot1_hub_template():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("teapotai/teapot1", revision="sft-6a73e9-2m")
    except Exception:
        pytest.skip("teapot1 tokenizer not cached")
    messages = qa_messages("SYS", ["A.", "B."], "Q?", "tool")
    with use_chat_format("smollm"):
        ours = render_prompt(messages)
    assert tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) == ours
    assert tok.chat_template == _SMOLLM


def test_tool_turns_are_masked_in_the_loss(smollm):
    transformers = pytest.importorskip("transformers")
    from teapottrainer.datasets import encode_pair

    try:
        tok = transformers.AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    except Exception:
        pytest.skip("SmolLM2 tokenizer not cached")
    prompt = render_prompt(qa_messages("SYS", ["The wage is $18."], "What is the wage?", "tool"))
    encoded = encode_pair(tok, prompt, "The wage is $18.", 2048)
    supervised = tok.decode([t for t, label in zip(encoded["input_ids"], encoded["labels"]) if label != -100])
    assert supervised == "The wage is $18.<|im_end|>"


# --- chunking ---------------------------------------------------------------


def test_headings_stay_with_their_body_and_chunks_respect_the_cap():
    paragraphs = split_paragraphs(DOC)
    assert paragraphs[0].startswith("**Job Title: Barista**\nThe cafe")
    assert any(p.startswith("**Pay:**\nThe hourly wage") for p in paragraphs)
    chunks = document_chunks(DOC, max_chars=80)
    assert len(chunks) >= 3 and all(len(c) <= 80 or "\n\n" not in c for c in chunks)
    assert "".join(chunks).replace("\n", "") == "".join(paragraphs).replace("\n", "")
    assert group_chunks(["x" * 500], max_chars=10) == ["x" * 500]


def test_snippet_contexts_split_on_lines():
    context = "Snippet one about tea.\nSnippet two about water.\nSnippet three."
    assert snippet_chunks(context, max_chars=30) == ["Snippet one about tea.", "Snippet two about water.", "Snippet three."]
    assert snippet_chunks(context, max_chars=1000) == [context]


def test_answer_chunk_index_needs_a_unique_hit():
    chunks = ["The wage is $18.", "Open at 7 a.m.", "Free coffee."]
    assert answer_chunk_index(chunks, "$18") == 0
    assert answer_chunk_index(chunks + ["Also $18."], "$18") is None
    assert answer_chunk_index(chunks, "tea") is None


# --- question noise, echo, JSON -------------------------------------------


def test_question_noise_rate_and_determinism():
    keys = [f"k{i}" for i in range(2000)]
    question = "What is the hourly wage for the barista position?"
    changed = sum(noisy_question(question, key) != question for key in keys)
    assert 0.15 < changed / len(keys) < 0.25
    assert all(noisy_question(question, key) == noisy_question(question, key) for key in keys[:50])
    assert noisy_question(question, "k", rate=0.0) == question


def test_echo_detection():
    assert echoes_question("What is Gustav's last name?", "What is Gustav's last name?")
    assert echoes_question("Waht is the temperature to brew green tea at?", "Waht is the temperature to brew green tea?")
    assert echoes_question("can dogs eat grapes", "Can dogs eat grapes? While some dogs can eat grapes, others cannot.")
    assert not echoes_question("What is the monthly fee?", "The monthly fee is $10.")
    assert not echoes_question("And on mars?", "Can you please clarify what you'd like to know about Mars?")
    assert not echoes_question("hi", "Hi, how can I help?")


def test_json_detection():
    assert looks_json('{"Best Bagels": ["B bagels"]}')
    assert looks_json('[{"price": 6}]')
    assert looks_json('Here: {apparel: ["mat"]}')
    assert not looks_json("The wage is $18.")


# --- booleans ---------------------------------------------------------------


def test_boolean_labels_and_templates():
    assert boolean_label("FALSE") == "false" and boolean_label("Yes.") == "yes"
    assert boolean_label("No, it should not be taken with Advil.") is None
    assert boolean_label("No, it should not.", allow_explanation=True) == "no"
    assert boolean_template("True or False: The wage is $18.") == "tf"
    assert boolean_template("Is the wage $18? (Yes/No)") == "yn"
    assert canonical_label("true", "tf") == "TRUE" and canonical_label("false", "yn") == "No"


def test_balance_copies_equalizes_labels():
    counts = {"Yes": 300, "No": 100}
    emitted = Counter()
    for i in range(300):
        emitted["Yes"] += balance_copies("Yes", counts, f"y{i}")
    for i in range(100):
        emitted["No"] += balance_copies("No", counts, f"n{i}")
    assert emitted["Yes"] == 300 and emitted["No"] == 300
    odd = sum(balance_copies("No", {"Yes": 250, "No": 100}, f"n{i}") for i in range(1000))
    assert 2300 < odd < 2700


# --- SynthQA row rules ------------------------------------------------------


def test_synthqa_row_kind():
    assert synthqa_row_kind(_synth_row("List the perks in json.", '{"perks": []}', "json")) is None
    assert synthqa_row_kind(_synth_row("Give perks in JSON format", "Coffee", "extraction")) is None
    assert synthqa_row_kind(_synth_row("Perks?", '{"perks": ["coffee"]}', "boolean")) is None
    assert synthqa_row_kind(_synth_row("Wage?", "Sorry, I am unable to answer this.", "extraction")) == "unanswerable"
    assert synthqa_row_kind(_synth_row("Wage?", "", "qa")) == "unanswerable"
    assert synthqa_row_kind(_synth_row("Is it $18? (Yes/No)", "Yes", "boolean")) == "boolean"
    assert synthqa_row_kind(_synth_row("Can I bring a dog?", "No, dogs are not allowed in the cafe.", "boolean")) == "qa"
    assert synthqa_row_kind(_synth_row("Extract the wage.", "$18", "extraction")) == "extraction"
    long_gold = "The hourly wage offered for the barista position at the cafe is $18."
    assert synthqa_row_kind(_synth_row("Extract the wage.", long_gold, "extraction")) is None
    assert synthqa_row_kind(_synth_row("What does the job pay?", long_gold, "extraction")) == "qa"


def test_answerable_rows_come_out_in_all_three_formats(char_fit, smollm):
    row = _synth_row("What is the hourly wage?", "The hourly wage is $18.", "qa", _train_side_doc())
    pairs = q.format_synthqa_answerable_fmt(row)
    assert len(pairs) == 3
    shapes = {_pair_shape(p) for p, _ in pairs}
    assert shapes == set(CONTEXT_FORMATS)
    assert all(answer == "The hourly wage is $18." for _, answer in pairs)


def test_dev_contexts_never_reach_training(char_fit, smollm):
    row = _synth_row("What is the hourly wage?", "The hourly wage is $18.", "qa", _dev_doc())
    assert q.format_synthqa_answerable_fmt(row) is None
    assert q.format_synthqa_boolean_fmt(_synth_row("Is it $18? (Yes/No)", "Yes", "boolean", _dev_doc())) is None
    assert q.format_synthqa_unanswerable_fmt(_synth_row("Tips?", "", "unanswerable", _dev_doc())) is None
    assert all(not q.synthqa_is_dev(doc) for doc in q._SYNTHQA_TRAIN_DOCS)


def test_echoing_golds_are_dropped(char_fit, smollm):
    row = _synth_row("What is the hourly wage?", "What is the hourly wage? It is $18.", "qa", _train_side_doc())
    assert q.format_synthqa_answerable_fmt(row) is None


def test_boolean_majority_is_downsampled_to_fifty_fifty(char_fit, smollm):
    doc = _train_side_doc()
    no_pairs = [q.format_synthqa_boolean_fmt(_synth_row(f"Is the wage ${i}? (Yes/No)", "no", "boolean", doc)) or [] for i in range(60)]
    yes_pairs = [q.format_synthqa_boolean_fmt(_synth_row(f"Is the wage ${i}? (Yes/No)", "yes", "boolean", doc)) or [] for i in range(60)]
    # 30/10 fixture: keep every No, keep Yes with p=1/3. Each kept row is all 3 formats.
    assert all(len(p) in {0, 3} for p in yes_pairs + no_pairs)
    assert sum(len(p) for p in no_pairs) == 180
    assert 40 <= sum(len(p) for p in yes_pairs) <= 80
    yes_shapes = Counter()
    for pairs in yes_pairs:
        for prompt, answer in pairs:
            yes_shapes[_pair_shape(prompt)] += 1
            assert answer == "Yes"
    if yes_shapes:
        assert yes_shapes["tool"] == yes_shapes["separate"] == yes_shapes["inline"]
    pairs = q.format_synthqa_boolean_fmt(_synth_row("True or False: The wage is $18.", "true", "boolean", doc))
    assert pairs and {answer for _, answer in pairs} == {"TRUE"}
    assert {_pair_shape(p) for p, _ in pairs} == set(CONTEXT_FORMATS)


def test_boolean_gold_matches_question_framing(char_fit, smollm):
    doc = _train_side_doc()
    yn = q.format_synthqa_boolean_fmt(_synth_row("Is the wage $18? (Yes/No)", "no", "boolean", doc))
    tf = q.format_synthqa_boolean_fmt(_synth_row("True or False: The wage is $18.", "true", "boolean", doc))
    assert yn and {_pair_shape(p) for p, _ in yn} == set(CONTEXT_FORMATS)
    assert all(answer == "No" for _, answer in yn)
    assert tf and {_pair_shape(p) for p, _ in tf} == set(CONTEXT_FORMATS)
    assert all(answer == "TRUE" for _, answer in tf)


def test_unanswerable_formatter_drops_extraction_nearmiss(char_fit, smollm):
    filler = " ".join(["The cafe roasts its own beans every morning."] * 18)
    long_doc = f"{filler}\n\nThe hourly wage is $18.\n\n{filler}\n\n{filler}"
    assert len(document_chunks(long_doc)) >= 3 and not q.synthqa_is_dev(long_doc)
    assert q.format_synthqa_unanswerable_fmt(_synth_row("Extract the hourly wage.", "$18", "extraction", long_doc)) is None
    pairs = q.format_synthqa_unanswerable_fmt(_synth_row("Tips?", "", "unanswerable", _train_side_doc()))
    assert pairs and pairs[0][1] == ABSTAIN_TEXT


def test_squad_unanswerable_stays_gold_only(char_fit, smollm, monkeypatch):
    monkeypatch.setattr(q.clean, "_index_squad", lambda: None)
    monkeypatch.setattr(q.clean, "_SQUAD_BY_TITLE", {"Tea": ["Tea came from China.", "Green tea is brewed at 80C."]})
    row = {"title": "Tea", "context": "Tea came from China.", "question": "What temperature is green tea brewed at?", "answers": {"text": []}}
    (prompt, answer), = q.format_squad_unanswerable_fmt(row)
    assert answer == ABSTAIN_TEXT and "80C" not in prompt
    short = {"title": "Tea", "context": "Tea came from China.", "question": "Where did tea come from?", "answers": {"text": ["China"]}}
    (prompt, answer), = q.format_squad_short_fmt(short)
    assert answer == "China" and "Where did tea come from?".lower()[:8] in prompt.lower()
    (prompt, answer), = q.format_squad_answerable_fmt(short)
    assert answer == "China" and "80C" not in prompt


def test_hotpot_keeps_every_supporting_paragraph(char_fit, smollm):
    row = {
        "question": "Were Ed Wood and Scott Derrickson of the same nationality?",
        "answer": "yes",
        "context": {
            "title": ["Ed Wood", "Scott Derrickson", "Doctor Strange"],
            "sentences": [["Ed Wood was an American filmmaker."], ["Scott Derrickson is an American director."], ["A 2016 film."]],
        },
        "supporting_facts": {"title": ["Ed Wood", "Scott Derrickson"], "sent_id": [0, 0]},
    }
    pairs = q.format_hotpot_fmt(row)
    assert len(pairs) == 3 and {answer for _, answer in pairs} == {"Yes"}
    assert {_pair_shape(p) for p, _ in pairs} == set(CONTEXT_FORMATS)
    assert all("Ed Wood\n" in p and "Scott Derrickson\n" in p for p, _ in pairs)


def test_teapot_holdout_is_grouped_by_query():
    queries = [f"what is teapot {i}" for i in range(500)]
    held = {qq for qq in queries if q.teapot_is_holdout(qq)}
    assert 25 < len(held) < 80
    assert all(q.teapot_is_holdout(qq.upper() + "?") == (qq in held) for qq in queries)
    assert in_group_holdout("ctx", 0.15, "a") == in_group_holdout("ctx", 0.15, "a")


def test_in_run_evals_leave_synthqa_test_out():
    names = [name for name, *_ in q.eval_families()]
    assert "synthqa_test" not in names
    assert "hotpot_bool" in names
    assert "synthqa_bool" in names
    assert [name for name, *_ in q.eval_families(include_test=True)][0] == "synthqa_test"


def test_format_shares_follow_the_target():
    picks = Counter(pick_format(f"k{i}") for i in range(4000))
    assert abs(picks["tool"] / 4000 - 0.40) < 0.03
    assert abs(picks["separate"] / 4000 - 0.25) < 0.03
    assert abs(picks["inline"] / 4000 - 0.35) < 0.03


# --- mix --------------------------------------------------------------------


def test_mixes_fill_the_budget_and_cap_abstain():
    eval_share = q.eval_unanswerable_share()
    for mix, budget in ((q.MIX_CONTINUE, 24_000_000), (q.MIX_FRESH, 120_000_000)):
        assert q.mix_tokens(mix) == budget
        assert q.abstain_share(mix) <= eval_share
        assert q.abstain_share(mix) <= q.MAX_ABSTAIN_SHARE
        assert "synthqa_json" not in mix and not any("json" in name for name in mix)
    scaled = q._scale_mix(q.MIX_CONTINUE, 8_000_000)
    assert q.mix_tokens(scaled) == 8_000_000
    assert q.abstain_share(scaled) <= eval_share
    assert q.MIX_CONTINUE["squad_unanswerable"][1] == 300_000
    writing = sum(tokens for _, tokens, _ in q.STAGE2_WRITING.values())
    stage2 = dict(q.MIX_CONTINUE)
    src, tokens, flag = stage2["ultrachat"]
    stage2["ultrachat"] = (src, tokens - writing, flag)
    stage2.update(q.STAGE2_WRITING)
    assert q.mix_tokens(stage2) == 24_000_000
    assert q.abstain_share(stage2) == pytest.approx(q.abstain_share(q.MIX_CONTINUE))


def test_stage2_keeps_the_4m_writing_carve_when_budget_shrinks(monkeypatch):
    monkeypatch.setattr(q, "STAGE", 2)
    monkeypatch.setattr(q, "TOKEN_BUDGET", 8_000_000)
    mix = q.active_mix()
    writing = sum(tokens for name, (_, tokens, _) in mix.items() if name in q.STAGE2_WRITING)
    assert writing == 4_000_000
    assert q.mix_tokens(mix) == 8_000_000
    assert q.clean.USER_INSTR_RATE == 1.0


def test_stage2_keeps_qnA_abstain_share_after_writing(monkeypatch):
    monkeypatch.setattr(q, "STAGE", 2)
    monkeypatch.setattr(q, "TOKEN_BUDGET", 24_000_000)
    mix = q.active_mix()
    writing = sum(tokens for name, (_, tokens, _) in mix.items() if name in q.STAGE2_WRITING)
    qna = sum(tokens for name, (_, tokens, _) in mix.items() if name not in q.NON_QNA and name not in q.STAGE2_WRITING)
    abstain = sum(tokens for _, tokens, is_abstain in mix.values() if is_abstain)
    assert writing == 4_000_000
    assert q.mix_tokens(mix) == 24_000_000
    assert abstain / (qna + writing) == pytest.approx(q.abstain_share(q.MIX_CONTINUE), abs=0.005)
    assert mix["squad_unanswerable"][1] > q.MIX_CONTINUE["squad_unanswerable"][1]


# --- scorer -----------------------------------------------------------------


def test_is_abstention_matches_paraphrased_refusals():
    for text in (
        "The location does not contain the answer.",
        "I am sorry but I don't have any information on that",
        "I apologize, but I don't have information on the temperature.",
        "The context does not answer the question.",
        "I don't have enough information to provide a full answer.",
        "The context does not include the full list of companies that Maxeda has been owned by.",
        ABSTAIN_TEXT,
    ):
        assert is_abstention(text), text
    for text in ("Paris is the capital of France.", "No.", "The wage is $18.", "There is no pool."):
        assert not is_abstention(text), text


def test_thousands_separators_do_not_split_numbers():
    assert token_f1("$2,000", "2000") == 1.0
    assert token_f1("50,000 people", "50000 people") == 1.0


def test_score_items_reports_refusal_echo_json_and_booleans():
    items = [
        {"question": "Is it $18? (Yes/No)", "golds": ["Yes"], "kind": "boolean", "unanswerable": False},
        {"question": "True or False: it opens at 9.", "golds": ["FALSE"], "kind": "boolean", "unanswerable": False},
        {"question": "Extract the wage.", "golds": ["$18"], "kind": "extraction", "unanswerable": False},
        {"question": "What is the cafe's name?", "golds": ["The cafe is Bean."], "kind": "qa", "unanswerable": False},
        {"question": "Tips?", "golds": [ABSTAIN_TEXT], "kind": "unanswerable", "unanswerable": True},
    ]
    preds = ["Yes.", "True", "The hourly wage is $18 per hour.", "What is the cafe's name?", '{"tips": 5}']
    out = q.score_items(items, preds)
    assert out["boolean_acc"] == 0.5
    assert out["boolean_yes_gold"] == 0.5
    assert out["boolean_yes_pred"] == 1.0
    assert out["boolean_yes_gap"] == 0.5
    assert out["false_refusal"] == 0.0
    assert out["unanswerable_abstain"] == 0.0
    assert out["extraction_len_ratio"] == 7.0
    assert out["echo_rate"] == pytest.approx(0.2) and out["json_rate"] == pytest.approx(0.2)


def test_selection_gates_on_dev_refusals_and_reasoning_floors():
    def flat(dev_f1, refusal, abstain, hotpot):
        out = {}
        for fmt in CONTEXT_FORMATS:
            out[f"synthqa_dev/{fmt}/answerable_f1"] = dev_f1
            out[f"synthqa_dev/{fmt}/false_refusal"] = refusal
            out[f"synthqa_dev/{fmt}/unanswerable_abstain"] = abstain
            out[f"hotpot/{fmt}/answerable_f1"] = hotpot
        return out

    base = flat(0.40, 0.05, 0.70, 0.50)
    assert q.selection(flat(0.45, 0.05, 0.70, 0.50), base, stage=1, arm="fresh") == (pytest.approx(0.45), "ok")
    assert q.selection(flat(0.50, 0.20, 0.70, 0.50), base, stage=1, arm="fresh")[0] is None
    assert q.selection(flat(0.50, 0.05, 0.30, 0.50), base, stage=1, arm="fresh")[0] is None
    assert q.selection(flat(0.50, 0.05, 0.70, 0.45), base, stage=1, arm="fresh")[0] is None

    stage1_best = flat(0.50, 0.05, 0.70, 0.50)
    assert q.selection(flat(0.385, 0.05, 0.70, 0.50), base, stage=1, arm="fresh")[0] is not None
    assert q.selection(flat(0.485, 0.05, 0.70, 0.50), stage1_best, stage=2, arm="fresh")[0] is None
    assert q.selection(flat(0.50, 0.05, 0.70, 0.50), stage1_best, stage=2, arm="fresh")[0] is not None
    echoing = flat(0.50, 0.05, 0.70, 0.50)
    for fmt in CONTEXT_FORMATS:
        stage1_best[f"synthqa_dev/{fmt}/echo_rate"] = 0.01
        echoing[f"synthqa_dev/{fmt}/echo_rate"] = 0.05
    assert "echo_rate" in q.selection(echoing, stage1_best, stage=2, arm="fresh")[1]
    refusing = dict(flat(0.50, 0.05, 0.70, 0.50), **{"smoltalk/smol-rewrite/train/writing_abstain": 0.02})
    assert q.selection(refusing, stage1_best, stage=2, arm="fresh") == (None, "writing abstain flagged")


def test_continue_arm_selects_on_clean_families_and_guards_dev():
    def flat(squad, hotpot, squad_refusal=0.05, dev_f1=0.95, dev_refusal=0.0, bool_acc=0.55, yes_gap=0.05):
        out = {}
        for fmt in CONTEXT_FORMATS:
            out[f"squad/{fmt}/answerable_f1"] = squad
            out[f"squad/{fmt}/false_refusal"] = squad_refusal
            out[f"squad/{fmt}/unanswerable_abstain"] = 0.70
            out[f"hotpot/{fmt}/answerable_f1"] = hotpot
            out[f"hotpot_bool/{fmt}/boolean_acc"] = bool_acc
            out[f"hotpot_bool/{fmt}/boolean_yes_gap"] = yes_gap
            out[f"synthqa_dev/{fmt}/answerable_f1"] = dev_f1
            out[f"synthqa_dev/{fmt}/false_refusal"] = dev_refusal
        return out

    base = flat(0.60, 0.40)
    assert q.selection(flat(0.70, 0.50), base, stage=1, arm="continue") == (pytest.approx(0.60), "ok")
    assert q.selection(flat(0.70, 0.50, squad_refusal=0.20), base, stage=1, arm="continue")[0] is None
    assert "synthqa_dev answerable_f1" in q.selection(flat(0.70, 0.50, dev_f1=0.90), base, stage=1, arm="continue")[1]
    assert "synthqa_dev false_refusal" in q.selection(flat(0.70, 0.50, dev_refusal=0.05), base, stage=1, arm="continue")[1]
    assert "hotpot_bool boolean_acc" in q.selection(flat(0.70, 0.50, bool_acc=0.40), base, stage=1, arm="continue")[1]
    assert "hotpot_bool boolean_yes_gap" in q.selection(flat(0.70, 0.50, yes_gap=0.20), base, stage=1, arm="continue")[1]
    # Stage 2: SQuAD+Hotpot still selects; F1/FR/boolean floors are vs the stage-1 best.
    pick = flat(0.66, 0.31, squad_refusal=0.13, bool_acc=0.64)
    ok, reason = q.selection(flat(0.65, 0.31, squad_refusal=0.13, bool_acc=0.64), pick, stage=2, arm="continue")
    assert ok == pytest.approx(0.48) and reason == "ok"
    assert "squad false_refusal" in q.selection(flat(0.66, 0.31, squad_refusal=0.16, bool_acc=0.64), pick, stage=2, arm="continue")[1]
    assert "hotpot_bool boolean_acc" in q.selection(flat(0.66, 0.31, squad_refusal=0.13, bool_acc=0.60), pick, stage=2, arm="continue")[1]
    assert "squad answerable_f1" in q.selection(flat(0.63, 0.31, squad_refusal=0.13, bool_acc=0.64), pick, stage=2, arm="continue")[1]
    low_unans = flat(0.66, 0.31, squad_refusal=0.13, bool_acc=0.64)
    for fmt in CONTEXT_FORMATS:
        low_unans[f"squad/{fmt}/unanswerable_abstain"] = 0.50
    assert "squad unanswerable_abstain" in q.selection(low_unans, pick, stage=2, arm="continue")[1]


def test_synthqa_bool_eval_is_held_out_and_balanced():
    from collections import defaultdict

    rows = q.synthqa_bool_rows()
    assert rows
    counts = defaultdict(Counter)
    for row in rows:
        context = q._as_text(row.get("context"))
        assert q.synthqa_is_dev(context)
        question = q._as_text(row.get("question"))
        gold = canonical_label(boolean_label(q._as_text(row.get("answer"))), boolean_template(question))
        counts[boolean_template(question)][gold] += 1
    for template, labels in counts.items():
        pos = labels.get("Yes", 0) + labels.get("TRUE", 0)
        neg = labels.get("No", 0) + labels.get("FALSE", 0)
        assert pos == neg and pos > 0, (template, dict(labels))


def test_stage2_puts_every_writing_instruction_in_the_user_turn(monkeypatch):
    monkeypatch.setattr(q.clean, "USER_INSTR_RATE", 0.60)
    q.use_stage2_instructions()
    assert q.clean.USER_INSTR_RATE == 1.0
    assert all(q.clean._use_user_instruction(f"row {i}") for i in range(200))
