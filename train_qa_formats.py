"""In-context QnA across three context formats, from sft-6a73e9-2m.

Stage 1 of docs/in-context-qa-proposal.md. Existing data only: SynthQA (no
JSON), SQuAD v2, HotpotQA distractor, teapot-chat, UltraChat. Every QnA row is
rendered as one of three prompt shapes (``teapottrainer.qa_formats``):

* tool: one ``role: tool`` message per context chunk, then the question;
* separate: context user message, then a question user message;
* inline: ``Context: ... Question: ...`` in one user message.

Data rules: JSON dropped everywhere; SynthQA dev split grouped by context
(never trained); teapot-chat holdout grouped by normalized query; Yes/No
rebalanced by resampling the minority label; extraction golds kept only when
short; sentence golds that echo the question dropped; 20% of questions get
typo / lowercase / no-"?" noise with the gold unchanged; abstain targets held
under 25% of QnA tokens.

Stage 2 (writing) is off unless QA_STAGE=2; see the gate in the proposal.
r=1, embedder frozen, every example fits in 2048. Never push HF main.

    QA_ARM=continue (default): init runs/init/sft-6a73e9-2m, LR 3e-5, 24M tokens
    QA_ARM=fresh: init the 63B base, LR 3e-4, 120M tokens
    QA_INIT=<path> overrides the init directory.
    QA_LR, QA_TOKENS, QA_EVAL_EVERY override the arm defaults (mix scales to QA_TOKENS).

    python train_qa_formats.py mix              print and check the mix
    python train_qa_formats.py baseline         score the init (all families, SynthQA test included)
    python train_qa_formats.py                  train; in-run evals leave SynthQA test out
    python train_qa_formats.py eval <ckpt>      validation families only (no SynthQA test)
    python train_qa_formats.py soup <a> <b> <out>  average two checkpoints
    python train_qa_formats.py score <ckpt>     score a chosen checkpoint once, SynthQA test included
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import train_clean_sft as clean
from teapottrainer import (
    HOTPOT,
    HOTPOT_VAL,
    SQUAD_V2,
    SQUAD_V2_VAL,
    SYNTHQA,
    SYNTHQA_TEST,
    CheckpointRule,
    DatasetSpec,
    ModelConfig,
    TeapotForCausalLM,
    TrainingConfig,
    TrainingPhase,
    build_rag_config,
    teapot_chat,
)
from teapottrainer.datasets import _SPAN_WEIGHT, _STOP_WEIGHT
from teapottrainer.evals import _generate
from teapottrainer.formatting import ABSTAIN_TEXT, ANSWER_SYSTEM, RAG_SYSTEM, _as_text, render_prompt
from teapottrainer.metrics import best_span_scores, is_abstention, token_f1
from teapottrainer.qa_formats import (
    CONTEXT_FORMATS,
    DEFAULT_FORMAT_SHARES,
    asks_short_answer,
    boolean_label,
    boolean_template,
    canonical_label,
    document_chunks,
    echoes_question,
    hotpot_blocks,
    in_group_holdout,
    keyed_rng,
    looks_json,
    noisy_question,
    normalized_query,
    order_documents,
    pick_format,
    qa_messages,
    short_ask,
    snippet_chunks,
    stable01,
    synthqa_row_kind,
)
from teapottrainer.trainer import _unwrap

AGENT_SYSTEM = clean.AGENT_SYSTEM
SEQ_LEN = clean.SEQ_LEN

ARM = os.environ.get("QA_ARM", "continue").strip().lower()
STAGE = int(os.environ.get("QA_STAGE", "1"))
if ARM not in {"continue", "fresh"}:
    raise SystemExit(f"QA_ARM must be continue or fresh, got {ARM!r}")
CONTINUE_INIT = "runs/init/sft-6a73e9-2m"  # huggingface-cli download teapotai/teapot1 --revision sft-6a73e9-2m
FRESH_INIT = "runs/teapot-SmolLM2-135M-2191bc/checkpoints/pretrain_63000018944tok"
INIT_FROM = os.environ.get("QA_INIT") or (CONTINUE_INIT if ARM == "continue" else FRESH_INIT)


def _env_num(name: str, default, cast):
    raw = os.environ.get(name)
    return cast(raw) if raw not in (None, "") else default


PEAK_LR = _env_num("QA_LR", 3e-5 if ARM == "continue" else 3e-4, float)
TOKEN_BUDGET = _env_num("QA_TOKENS", 24_000_000 if ARM == "continue" else 120_000_000, int)
EVAL_EVERY_TOKENS = _env_num("QA_EVAL_EVERY", 4_000_000 if ARM == "continue" else 20_000_000, int)

FORMAT_SHARES = dict(DEFAULT_FORMAT_SHARES)
QUESTION_NOISE_RATE = 0.20
SYNTHQA_DEV_RATIO = 0.15  # 20 of 156 train contexts, ~12% of rows
TEAPOT_HOLDOUT_RATIO = 0.10
MAX_ABSTAIN_SHARE = 0.25
SQUAD_SHORT_MAX_WORDS = 4
EVAL_BATCH = 16

RUN_LOG_DIR = Path("logs/qa_formats")
EVAL_JSONL = RUN_LOG_DIR / "eval.jsonl"
WRONG_JSONL = RUN_LOG_DIR / "wrong.jsonl"
BASELINE_JSON = RUN_LOG_DIR / f"baseline_{ARM}_stage{STAGE}.json"


# ---------------------------------------------------------------------------
# Splits


def synthqa_is_dev(context: str) -> bool:
    return in_group_holdout(context or "", SYNTHQA_DEV_RATIO, salt="synthqa-dev")


def teapot_is_holdout(query: str) -> bool:
    return in_group_holdout(normalized_query(query), TEAPOT_HOLDOUT_RATIO, salt="teapot-holdout")


_SYNTHQA_TRAIN_DOCS: list[str] | None = None


def synthqa_train_docs() -> list[str]:
    """Distinct SynthQA train contexts outside the dev split. Distractor pool."""
    global _SYNTHQA_TRAIN_DOCS
    if _SYNTHQA_TRAIN_DOCS is None:
        _SYNTHQA_TRAIN_DOCS = [doc for doc in clean._synthqa_passages() if not synthqa_is_dev(doc)]
    return _SYNTHQA_TRAIN_DOCS


_SYNTHQA_COUNTS: dict[str, dict[str, int]] | None = None
_SYNTHQA_BOOL_KEEP: set[str] | None = None
_SYNTHQA_BOOL_INDEX: set[str] | None = None
_HOTPOT_BOOL_KEEP: set[str] | None = None
_HOTPOT_BOOL_INDEX: set[str] | None = None


def synthqa_label_counts() -> dict[str, dict[str, int]]:
    """Boolean label counts per template over SynthQA train outside dev."""
    global _SYNTHQA_COUNTS
    if _SYNTHQA_COUNTS is None:
        counts: dict[str, Counter] = defaultdict(Counter)
        for row in clean.open_dataset(SYNTHQA, streaming=False):
            if synthqa_is_dev(_as_text(row.get("context"))) or synthqa_row_kind(row) != "boolean":
                continue
            label = boolean_label(_as_text(row.get("answer")))
            template = boolean_template(_as_text(row.get("question")))
            counts[template][canonical_label(label, template)] += 1
        _SYNTHQA_COUNTS = {k: dict(v) for k, v in counts.items()}
    return _SYNTHQA_COUNTS


def _keep_downsampled(label: str, counts: dict[str, int], key: str) -> bool:
    """Keep every minority row; drop majority rows so labels match in expectation."""
    present = {k: v for k, v in counts.items() if v > 0}
    if label not in present:
        return True
    lo, hi = min(present.values()), max(present.values())
    if present[label] < hi or lo == hi:
        return True
    return stable01("keep|" + key) < lo / hi


def synthqa_boolean_keep() -> set[str]:
    """Train boolean questions kept so each template is exactly 50/50. Majority is downsampled."""
    global _SYNTHQA_BOOL_KEEP, _SYNTHQA_BOOL_INDEX
    if _SYNTHQA_BOOL_KEEP is None:
        buckets: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"pos": [], "neg": []})
        index: set[str] = set()
        for row in clean.open_dataset(SYNTHQA, streaming=False):
            if synthqa_is_dev(_as_text(row.get("context"))) or synthqa_row_kind(row) != "boolean":
                continue
            question = _as_text(row.get("question"))
            gold = canonical_label(boolean_label(_as_text(row.get("answer"))), boolean_template(question))
            side = "pos" if gold in {"Yes", "TRUE"} else "neg"
            buckets[boolean_template(question)][side].append(question)
            index.add(question)
        keep: set[str] = set()
        for template, sides in buckets.items():
            n = min(len(sides["pos"]), len(sides["neg"]))
            rng = keyed_rng(f"bool-keep|{template}")
            for side in ("pos", "neg"):
                keys = list(sides[side])
                rng.shuffle(keys)
                keep.update(keys[:n])
        _SYNTHQA_BOOL_KEEP = keep
        _SYNTHQA_BOOL_INDEX = index
    return _SYNTHQA_BOOL_KEEP


def _keep_synthqa_boolean(question: str, gold: str, template: str) -> bool:
    keep = synthqa_boolean_keep()
    index = _SYNTHQA_BOOL_INDEX or set()
    if question in index:
        return question in keep
    return _keep_downsampled(gold, synthqa_label_counts().get(template, {}), question)


def hotpot_boolean_keep() -> set[str]:
    """Hotpot Yes/No questions kept at exactly 50/50. Majority is downsampled."""
    global _HOTPOT_BOOL_KEEP, _HOTPOT_BOOL_INDEX
    if _HOTPOT_BOOL_KEEP is None:
        yes, no = [], []
        for row in clean.open_dataset(HOTPOT, streaming=False):
            question = str(row.get("question") or "").strip()
            gold = _hotpot_gold(row)
            if gold == "Yes":
                yes.append(question)
            elif gold == "No":
                no.append(question)
        n = min(len(yes), len(no))
        rng = keyed_rng("hotpot-bool-keep")
        rng.shuffle(yes)
        rng.shuffle(no)
        _HOTPOT_BOOL_KEEP = set(yes[:n] + no[:n])
        _HOTPOT_BOOL_INDEX = set(yes + no)
    return _HOTPOT_BOOL_KEEP


# ---------------------------------------------------------------------------
# Rendering


def render_qa(system: str, chunks: list[str], question: str, fmt: str) -> str:
    return render_prompt(qa_messages(system, chunks, question, fmt))


def fit_qa(
    system: str,
    gold_chunks: list[str],
    question: str,
    answer: str,
    fmt: str,
    key: str,
    distractor_docs: list[list[str]] | None = None,
) -> tuple[str, str] | None:
    """Prompt with as many distractor documents as fit in 2048. Gold chunks are never dropped."""
    docs = [doc for doc in (distractor_docs or []) if doc]
    while True:
        chunks = order_documents(gold_chunks, docs, key) if docs else list(gold_chunks)
        prompt = render_qa(system, chunks, question, fmt)
        if clean._fits_est(prompt, answer) and clean._fits(prompt, answer):
            return prompt, answer
        if not docs:
            return None
        docs = docs[:-1]


def formats_for(key: str, n: int) -> list[str]:
    """``n`` formats for one row, starting at the keyed pick and cycling."""
    first = pick_format(key, FORMAT_SHARES)
    start = CONTEXT_FORMATS.index(first)
    return [CONTEXT_FORMATS[(start + i) % len(CONTEXT_FORMATS)] for i in range(n)]


def _synthqa_distractors(context: str, key: str) -> list[list[str]]:
    rng = keyed_rng("distract|" + key)
    if rng.random() < 0.5:
        return []
    pool = [doc for doc in synthqa_train_docs() if doc != context]
    if not pool:
        return []
    return [document_chunks(pool[rng.randrange(len(pool))])]


# ---------------------------------------------------------------------------
# SynthQA


def _synthqa_pairs(row: dict, answer: str, n_formats: int, salt: str, question: str | None = None):
    context = _as_text(row.get("context"))
    question = question or _as_text(row.get("question"))
    chunks = document_chunks(context)
    pairs = []
    for i, fmt in enumerate(formats_for(salt + question, n_formats)):
        key = f"{salt}|{question}|{fmt}|{i}"
        asked = noisy_question(question, key, QUESTION_NOISE_RATE)
        pair = fit_qa(AGENT_SYSTEM, chunks, asked, answer, fmt, key, _synthqa_distractors(context, key))
        if pair is not None:
            pairs.append(pair)
    return pairs or None


def format_synthqa_answerable_fmt(row: dict):
    """Sentence QA and short extraction in all three formats; summaries once."""
    if synthqa_is_dev(_as_text(row.get("context"))):
        return None
    kind = synthqa_row_kind(row)
    if kind not in {"qa", "extraction", "summarization"}:
        return None
    question = _as_text(row.get("question"))
    answer = _as_text(row.get("answer"))
    if echoes_question(question, answer):
        return None
    n_formats = 1 if kind == "summarization" else len(CONTEXT_FORMATS)
    return _synthqa_pairs(row, answer, n_formats, salt="sq-ans")


def format_synthqa_boolean_fmt(row: dict):
    """Label-only golds, exactly 50/50 per template per format by downsampling the majority.

    Every kept row goes out in all three formats once. Upsampling the minority
    repeated the same No/FALSE questions and overshot Yes on Hotpot val (0.74 vs 0.51).
    """
    if synthqa_is_dev(_as_text(row.get("context"))) or synthqa_row_kind(row) != "boolean":
        return None
    question = _as_text(row.get("question"))
    template = boolean_template(question)
    gold = canonical_label(boolean_label(_as_text(row.get("answer"))), template)
    if not _keep_synthqa_boolean(question, gold, template):
        return None
    return _synthqa_pairs(row, gold, len(CONTEXT_FORMATS), salt="sq-bool")


def format_synthqa_unanswerable_fmt(row: dict):
    """True unanswerable rows only.

    Chunk-removed extraction near-misses used the same abstain sentence as
    SQuAD eval. On C 1M→8M those rows' abstain rate rose 0.05→0.21 while
    SynthQA answerable, Hotpot, and teapot-chat did not, so they are dropped.
    """
    context = _as_text(row.get("context"))
    if synthqa_is_dev(context) or synthqa_row_kind(row) != "unanswerable":
        return None
    return _synthqa_pairs(row, ABSTAIN_TEXT, 1, salt="sq-unans")


# ---------------------------------------------------------------------------
# SQuAD


def _squad_same_title(row: dict, key: str, n: int) -> list[list[str]]:
    clean._index_squad()
    gold = str(row.get("context") or "").strip()
    title = str(row.get("title") or "").strip()
    pool = [p for p in (clean._SQUAD_BY_TITLE or {}).get(title, []) if p != gold]
    rng = keyed_rng("squad-d|" + key)
    rng.shuffle(pool)
    return [[p] for p in pool[: rng.randint(0, n)]]


def _squad_spans(row: dict) -> list[str]:
    return [str(t).strip() for t in (row.get("answers") or {}).get("text") or [] if str(t).strip()]


def format_squad_span_fmt(row: dict):
    """SQuAD v2 span or abstain under RAG_SYSTEM, gold-only like eval.

    Same-title extras on answerable rows made gold-only eval look more like
    the unanswerable train rows than the answerable ones.
    """
    context = str(row.get("context") or "").strip()
    question = str(row.get("question") or "").strip()
    if not context or not question:
        return None
    spans = _squad_spans(row)
    answer = spans[0] if spans else ABSTAIN_TEXT
    fmt = pick_format("squad|" + question, FORMAT_SHARES)
    key = f"squad|{question}|{fmt}"
    pair = fit_qa(RAG_SYSTEM, [context], noisy_question(question, key, QUESTION_NOISE_RATE), answer, fmt, key)
    return [pair] if pair else None


def format_squad_answerable_fmt(row: dict):
    return format_squad_span_fmt(row) if _squad_spans(row) else None


def format_squad_unanswerable_fmt(row: dict):
    return None if _squad_spans(row) else format_squad_span_fmt(row)


def format_squad_short_fmt(row: dict):
    """Explicit short-answer ask under the sentence system. Gold is the bare span."""
    spans = _squad_spans(row)
    if not spans or len(spans[0].split()) > SQUAD_SHORT_MAX_WORDS:
        return None
    context = str(row.get("context") or "").strip()
    question = str(row.get("question") or "").strip()
    if not context or not question:
        return None
    asked = short_ask(question, question)
    fmt = pick_format("squad-short|" + question, FORMAT_SHARES)
    key = f"squad-short|{question}|{fmt}"
    pair = fit_qa(AGENT_SYSTEM, [context], noisy_question(asked, key, QUESTION_NOISE_RATE), spans[0], fmt, key)
    return [pair] if pair else None


# ---------------------------------------------------------------------------
# HotpotQA


def _hotpot_gold(row: dict) -> str:
    answer = str(row.get("answer") or "").strip()
    label = boolean_label(answer)
    return canonical_label(label, "yn") if label in {"yes", "no"} else answer


def format_hotpot_fmt(row: dict):
    """Each Hotpot paragraph is a chunk, in keyed order. Yes/No rows go out in all three formats at 50/50."""
    supporting, distractors = hotpot_blocks(row)
    question = str(row.get("question") or "").strip()
    answer = _hotpot_gold(row)
    if not supporting or not question or not answer:
        return None
    if answer in {"Yes", "No"}:
        keep = hotpot_boolean_keep()
        index = _HOTPOT_BOOL_INDEX or set()
        if question in index and question not in keep:
            return None
    n_formats = len(CONTEXT_FORMATS) if answer in {"Yes", "No"} else 1
    pairs = []
    for i, fmt in enumerate(formats_for("hotpot|" + question, n_formats)):
        key = f"hotpot|{question}|{fmt}|{i}"
        pair = fit_qa(
            ANSWER_SYSTEM,
            [],
            noisy_question(question, key, QUESTION_NOISE_RATE),
            answer,
            fmt,
            key,
            [[block] for block in supporting + distractors],
        )
        if pair is not None and all(block.split("\n", 1)[0] in pair[0] for block in supporting):
            pairs.append(pair)
    return pairs or None


def format_hotpot_hardneg_fmt(row: dict):
    """Supporting paragraphs removed, abstain under the sentence system. Dropped if the answer string remains."""
    supporting, distractors = hotpot_blocks(row)
    question = str(row.get("question") or "").strip()
    answer = str(row.get("answer") or "").strip()
    if not supporting or not distractors or not question or boolean_label(answer):
        return None
    if answer.lower() in " ".join(distractors).lower():
        return None
    fmt = pick_format("hotpot-neg|" + question, FORMAT_SHARES)
    key = f"hotpot-neg|{question}|{fmt}"
    pair = fit_qa(AGENT_SYSTEM, [], question, ABSTAIN_TEXT, fmt, key, [[b] for b in distractors])
    return [pair] if pair else None


# ---------------------------------------------------------------------------
# teapot-chat

TEAPOT_DEFAULT_SYSTEM = 'You are Teapot. If a user asks who you are, reply "I am Teapot".'
_TEAPOT_SEEN: Counter = Counter()
_TEAPOT_DUPES: Counter | None = None


def _teapot_key(row: dict) -> str:
    return normalized_query(_as_text(row.get("query"))) + "\n" + _as_text(row.get("response")).strip()


def _teapot_dupe_counts() -> Counter:
    global _TEAPOT_DUPES
    if _TEAPOT_DUPES is None:
        _TEAPOT_DUPES = Counter(_teapot_key(row) for row in clean.open_dataset(teapot_chat.train, streaming=False))
    return _TEAPOT_DUPES


def teapot_pair(row: dict, fmt: str) -> tuple[str, str] | None:
    query = _as_text(row.get("query"))
    response = _as_text(row.get("response"))
    if not query or not response or looks_json(response):
        return None
    system = _as_text(row.get("system_prompt")) or TEAPOT_DEFAULT_SYSTEM
    chunks = snippet_chunks(_as_text(row.get("context")))
    prompt = render_qa(system, chunks, query, fmt)
    if not (clean._fits_est(prompt, response) and clean._fits(prompt, response)):
        return None
    return prompt, response


def format_teapot_fmt(row: dict):
    """Training side of the query-grouped split; one emission per exact duplicate group per pass."""
    query = _as_text(row.get("query"))
    if not query or teapot_is_holdout(query):
        return None
    key = _teapot_key(row)
    seen = _TEAPOT_SEEN[key]
    _TEAPOT_SEEN[key] += 1
    if seen % max(_teapot_dupe_counts().get(key, 1), 1):
        return None
    pair = teapot_pair(row, pick_format("teapot|" + key, FORMAT_SHARES))
    return [pair] if pair else None


# ---------------------------------------------------------------------------
# Sources and mix

SYNTHQA_ANS_FMT = SYNTHQA.formatted(format_synthqa_answerable_fmt, token_loss_weight_fn=_SPAN_WEIGHT)
SYNTHQA_BOOL_FMT = SYNTHQA.formatted(format_synthqa_boolean_fmt, token_loss_weight_fn=_SPAN_WEIGHT)
SYNTHQA_UNANS_FMT = SYNTHQA.formatted(format_synthqa_unanswerable_fmt, token_loss_weight_fn=_SPAN_WEIGHT)
SQUAD_ANS_FMT = SQUAD_V2.formatted(format_squad_answerable_fmt, token_loss_weight_fn=_SPAN_WEIGHT)
SQUAD_UNANS_FMT = SQUAD_V2.formatted(format_squad_unanswerable_fmt, token_loss_weight_fn=_SPAN_WEIGHT)
SQUAD_SHORT_FMT = SQUAD_V2.formatted(format_squad_short_fmt, token_loss_weight_fn=_SPAN_WEIGHT)
HOTPOT_FMT = HOTPOT.formatted(format_hotpot_fmt, token_loss_weight_fn=_SPAN_WEIGHT)
HOTPOT_HARDNEG_FMT = HOTPOT.formatted(format_hotpot_hardneg_fmt, token_loss_weight_fn=_SPAN_WEIGHT)
TEAPOT_FMT = teapot_chat.train.formatted(format_teapot_fmt, token_loss_weight_fn=_STOP_WEIGHT)
ULTRACHAT = clean.ULTRACHAT_FIT

# Token targets. Examples per pass, passes and row counts are in the proposal (§2).
# Abstain families (third field True) are held under MAX_ABSTAIN_SHARE of QnA tokens.
MIX_CONTINUE: dict[str, tuple[object, int, bool]] = {
    "synthqa_answerable": (SYNTHQA_ANS_FMT, 5_800_000, False),
    "synthqa_boolean": (SYNTHQA_BOOL_FMT, 1_300_000, False),
    "synthqa_unanswerable": (SYNTHQA_UNANS_FMT, 600_000, True),
    "squad_answerable": (SQUAD_ANS_FMT, 4_100_000, False),
    "squad_short": (SQUAD_SHORT_FMT, 500_000, False),
    "squad_unanswerable": (SQUAD_UNANS_FMT, 300_000, True),
    "hotpot": (HOTPOT_FMT, 3_500_000, False),
    "hotpot_hardneg": (HOTPOT_HARDNEG_FMT, 600_000, True),
    "teapot_chat": (TEAPOT_FMT, 1_200_000, False),
    "ultrachat": (ULTRACHAT, 6_100_000, False),
}
MIX_FRESH: dict[str, tuple[object, int, bool]] = {
    "synthqa_answerable": (SYNTHQA_ANS_FMT, 15_000_000, False),
    "synthqa_boolean": (SYNTHQA_BOOL_FMT, 2_000_000, False),
    "synthqa_unanswerable": (SYNTHQA_UNANS_FMT, 1_500_000, True),
    "squad_answerable": (SQUAD_ANS_FMT, 15_000_000, False),
    "squad_short": (SQUAD_SHORT_FMT, 3_000_000, False),
    "squad_unanswerable": (SQUAD_UNANS_FMT, 5_500_000, True),
    "hotpot": (HOTPOT_FMT, 12_000_000, False),
    "hotpot_hardneg": (HOTPOT_HARDNEG_FMT, 2_000_000, True),
    "teapot_chat": (TEAPOT_FMT, 2_000_000, False),
    "ultrachat": (ULTRACHAT, 57_000_000, False),
    "fineweb_replay": (clean.fineweb_edu.train, 5_000_000, False),
}
NON_QNA = {"ultrachat", "fineweb_replay"}

# Stage 2 adds writing on top of a QnA mix that passed. Off by default.
STAGE2_WRITING: dict[str, tuple[object, int, bool]] = {
    "smol_summarize": (clean.SUMMARIZE_FIT, 1_000_000, False),
    "smol_rewrite": (clean.REWRITE_FIT, 1_500_000, False),
    "explore_rewrite": (clean.EXPLORE_REWRITE, 1_000_000, False),
    "explore_reformat": (clean.EXPLORE_REFORMAT, 500_000, False),
}


def use_stage2_instructions() -> None:
    """Stage-2 writing puts every rewrite and summarize instruction in the user turn.

    A bare user text that the model learns to rewrite is how a question gets
    echoed back with its typos fixed, so the system-side 40% packing is off.
    """
    clean.USER_INSTR_RATE = 1.0


def _scale_mix(mix: dict[str, tuple], budget: int) -> dict[str, tuple]:
    """Keep family shares when QA_TOKENS is shorter than the recipe mix."""
    used = sum(tokens for _, tokens, _ in mix.values())
    if used == budget:
        return mix
    if used <= 0:
        raise ValueError("mix is empty")
    out = {name: (src, int(round(tokens * budget / used)), flag) for name, (src, tokens, flag) in mix.items()}
    drift = budget - sum(t for _, t, _ in out.values())
    if drift:
        name = max(out, key=lambda n: out[n][1])
        src, tokens, flag = out[name]
        out[name] = (src, tokens + drift, flag)
    return out


def _boost_stage2_abstain(mix: dict[str, tuple]) -> dict[str, tuple]:
    """Writing always answers. Keep abstain / (QnA+writing) at the stage-1 QnA share.

    Carving 4M of UltraChat for rewrite/summarize does not change the QnA
    abstain *ratio*, but it does add always-answer tokens. Steal leftover
    UltraChat into SQuAD unanswerable (same RAG_SYSTEM + abstain sentence as
    the SQuAD val that writing washed out).
    """
    stage1 = abstain_share(MIX_CONTINUE if ARM == "continue" else MIX_FRESH)
    writing = sum(tokens for name, (_, tokens, _) in mix.items() if name in STAGE2_WRITING)
    qna = sum(tokens for name, (_, tokens, _) in mix.items() if name not in NON_QNA and name not in STAGE2_WRITING)
    abstain = sum(tokens for _, tokens, is_abstain in mix.values() if is_abstain)
    if writing <= 0 or stage1 >= 1:
        return mix
    extra = int(round((stage1 * (qna + writing) - abstain) / (1.0 - stage1)))
    if extra <= 0:
        return mix
    src_u, u_tokens, u_flag = mix["ultrachat"]
    take = min(max(extra, 0), u_tokens)
    if take <= 0:
        return mix
    mix["ultrachat"] = (src_u, u_tokens - take, u_flag)
    src, tokens, flag = mix["squad_unanswerable"]
    mix["squad_unanswerable"] = (src, tokens + take, flag)
    return mix


def active_mix() -> dict[str, tuple[object, int, bool]]:
    mix = dict(MIX_CONTINUE if ARM == "continue" else MIX_FRESH)
    if STAGE >= 2:
        use_stage2_instructions()
        writing = sum(tokens for _, tokens, _ in STAGE2_WRITING.values())
        src, tokens, abstain = mix["ultrachat"]
        mix["ultrachat"] = (src, max(tokens - writing, 0), abstain)
        qna_budget = TOKEN_BUDGET - writing
        if qna_budget < 0:
            raise ValueError(f"writing mix {writing:,} larger than budget {TOKEN_BUDGET:,}")
        # Keep the 4M writing carve fixed; scale only QnA / leftover UltraChat.
        mix = _scale_mix(mix, qna_budget)
        mix.update(STAGE2_WRITING)
        return _boost_stage2_abstain(mix)
    return _scale_mix(mix, TOKEN_BUDGET)


def mix_tokens(mix: dict | None = None) -> int:
    return sum(tokens for _, tokens, _ in (mix or active_mix()).values())


def abstain_share(mix: dict | None = None) -> float:
    mix = mix or active_mix()
    qna = sum(tokens for name, (_, tokens, _) in mix.items() if name not in NON_QNA and name not in STAGE2_WRITING)
    abstain = sum(tokens for name, (_, tokens, is_abstain) in mix.items() if is_abstain)
    return abstain / qna if qna else 0.0


def eval_unanswerable_share() -> float:
    """Unanswerable fraction of in-run eval rows (SQuAD 50%, SynthQA dev ~17%, Hotpot 0%)."""
    dev = synthqa_eval_rows("dev")
    n = len(dev) + 200 + 100 + 80
    u = sum(1 for row in dev if synthqa_row_kind(row) == "unanswerable") + 100
    return u / n if n else 0.0


def check_mix() -> None:
    mix = active_mix()
    used = mix_tokens(mix)
    if used != TOKEN_BUDGET:
        raise ValueError(f"mix uses {used:,} tokens, budget {TOKEN_BUDGET:,}")
    share = abstain_share(mix)
    if share > MAX_ABSTAIN_SHARE:
        raise ValueError(f"abstain share {share:.3f} over {MAX_ABSTAIN_SHARE}")
    eval_share = eval_unanswerable_share()
    if share > eval_share:
        raise ValueError(f"abstain share {share:.3f} over eval unanswerable share {eval_share:.3f}")
    print(f" mix ({ARM}, stage {STAGE}, {used:,} tokens, abstain {share:.1%} of QnA, eval unans {eval_share:.1%}):")
    for name, (_, tokens, is_abstain) in mix.items():
        print(f"  {name}: {tokens:,} ({100.0 * tokens / used:.1f}%){'  abstain' if is_abstain else ''}")


def mix_datasets() -> list[DatasetSpec]:
    return [
        DatasetSpec(source=src, target_tokens=tokens, weight=max(tokens / 1_000_000, 0.01))
        for src, tokens, _ in active_mix().values()
        if tokens > 0
    ]


# ---------------------------------------------------------------------------
# Per-format evals


def synthqa_eval_rows(split: str) -> list[dict]:
    """``test`` is SynthQA test; ``dev`` is the context-grouped dev slice of train.

    Rows are typed with ``synthqa_row_kind``, so JSON is dropped and refusal golds
    count as unanswerable on both splits.
    """
    src = SYNTHQA_TEST if split == "test" else SYNTHQA
    rows = []
    for row in clean.open_dataset(src, streaming=False):
        row = dict(row)
        context = _as_text(row.get("context"))
        if not context or not _as_text(row.get("question")):
            continue
        if split == "dev" and not synthqa_is_dev(context):
            continue
        if synthqa_row_kind(row) is None:
            continue
        rows.append(row)
    return rows


def synthqa_bool_rows() -> list[dict]:
    """Held-out SynthQA boolean val from dev-split train contexts (never trained here).

    No leftover train context is unused: every non-dev context already has
    answerable rows. Official test is reserved for the one-shot final score.
    Existing boolean questions on the context-grouped dev split are balanced
    50/50 per template, same shape as ``hotpot_bool``.
    """
    buckets: dict[str, dict[str, list[dict]]] = {
        "yn": {"pos": [], "neg": []},
        "tf": {"pos": [], "neg": []},
    }
    for row in synthqa_eval_rows("dev"):
        if synthqa_row_kind(row) != "boolean":
            continue
        question = _as_text(row.get("question"))
        label = boolean_label(_as_text(row.get("answer")))
        if not label:
            continue
        template = boolean_template(question)
        gold = canonical_label(label, template)
        side = "pos" if gold in {"Yes", "TRUE"} else "neg"
        buckets[template][side].append(row)
    rng = keyed_rng("synthqa-bool-eval")
    out: list[dict] = []
    for sides in buckets.values():
        n = min(len(sides["pos"]), len(sides["neg"]))
        for side in ("pos", "neg"):
            rows = list(sides[side])
            rng.shuffle(rows)
            out.extend(rows[:n])
    return out


def synthqa_eval_item(row: dict, fmt: str) -> dict | None:
    kind = synthqa_row_kind(row)
    if kind is None:
        return None
    answer = _as_text(row.get("answer"))
    unanswerable = kind == "unanswerable"
    gold = ABSTAIN_TEXT if unanswerable else answer
    prompt = render_qa(AGENT_SYSTEM, document_chunks(_as_text(row.get("context"))), _as_text(row.get("question")), fmt)
    if not clean._fits(prompt, gold):
        return None
    return {
        "prompt": prompt,
        "golds": [gold],
        "question": _as_text(row.get("question")),
        "kind": "unanswerable" if unanswerable else kind,
        "unanswerable": unanswerable,
    }


def squad_eval_item(row: dict, fmt: str) -> dict | None:
    spans = _squad_spans(row)
    question = str(row.get("question") or "").strip()
    prompt = render_qa(RAG_SYSTEM, [str(row.get("context") or "")], question, fmt)
    gold = spans[0] if spans else ABSTAIN_TEXT
    if not clean._fits(prompt, gold):
        return None
    return {"prompt": prompt, "golds": spans or [ABSTAIN_TEXT], "question": question,
            "kind": "span" if spans else "unanswerable", "unanswerable": not spans}


def hotpot_eval_item(row: dict, fmt: str) -> dict | None:
    context = row.get("context") or {}
    blocks = [
        f"{title}\n{' '.join(s.strip() for s in sents)}".strip()
        for title, sents in zip(context.get("title") or [], context.get("sentences") or [])
    ]
    question = str(row.get("question") or "").strip()
    gold = _hotpot_gold(row)
    prompt = render_qa(ANSWER_SYSTEM, blocks, question, fmt)
    if not clean._fits(prompt, gold):
        return None
    return {"prompt": prompt, "golds": [gold], "question": question,
            "kind": "boolean" if gold in {"Yes", "No"} else "span", "unanswerable": False}


def teapot_eval_rows() -> list[dict]:
    rows, seen = [], set()
    for row in clean.open_dataset(teapot_chat.train, streaming=False):
        query = _as_text(row.get("query"))
        if not query or not teapot_is_holdout(query):
            continue
        key = _teapot_key(row)
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(row))
    return rows


def teapot_eval_item(row: dict, fmt: str) -> dict | None:
    pair = teapot_pair(row, fmt)
    if pair is None:
        return None
    return {"prompt": pair[0], "golds": [pair[1]], "question": _as_text(row.get("query")),
            "kind": "chat", "unanswerable": False}


def score_items(items: list[dict], preds: list[str]) -> dict[str, float]:
    """F1, false refusal, abstain, boolean accuracy, length ratio, echo and JSON rates."""
    ans_f1, ans_abstain, unans_abstain, answered = [], [], [], []
    by_kind: dict[str, list[float]] = defaultdict(list)
    bool_acc, yes_gold, yes_pred, ext_pred_words, ext_gold_words = [], [], [], [], []
    echo, json_out = [], []
    for item, pred in zip(items, preds):
        abstained = is_abstention(pred)
        echo.append(1.0 if echoes_question(item["question"], pred) else 0.0)
        json_out.append(1.0 if looks_json(pred) else 0.0)
        if item["unanswerable"]:
            unans_abstain.append(1.0 if abstained else 0.0)
            continue
        _em, f1, _ = best_span_scores(pred, item["golds"])
        ans_f1.append(f1)
        ans_abstain.append(1.0 if abstained else 0.0)
        by_kind[item["kind"]].append(f1)
        if not abstained:
            answered.append(f1)
        if item["kind"] == "boolean":
            gold = boolean_label(item["golds"][0]) or ""
            got = boolean_label(pred, allow_explanation=True) or ""
            same = {"true": "yes", "false": "no"}
            gold_n, got_n = same.get(gold, gold), same.get(got, got)
            bool_acc.append(1.0 if gold_n == got_n and got_n else 0.0)
            yes_gold.append(1.0 if gold_n == "yes" else 0.0)
            if got_n in {"yes", "no"}:
                yes_pred.append(1.0 if got_n == "yes" else 0.0)
        if item["kind"] == "extraction":
            ext_pred_words.append(len(pred.split()))
            ext_gold_words.append(max(len(item["golds"][0].split()), 1))
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    out: dict[str, float] = {}
    if ans_f1:
        out["answerable_f1"] = mean(ans_f1)
        out["false_refusal"] = mean(ans_abstain)
        out["support_answerable"] = float(len(ans_f1))
    if answered:
        out["answerable_f1_answered"] = mean(answered)
    if unans_abstain:
        out["unanswerable_abstain"] = mean(unans_abstain)
        out["support_unanswerable"] = float(len(unans_abstain))
    for kind, scores in by_kind.items():
        out[f"f1_{kind}"] = mean(scores)
    if bool_acc:
        out["boolean_acc"] = mean(bool_acc)
    if yes_gold:
        out["boolean_yes_gold"] = mean(yes_gold)
    if yes_pred:
        out["boolean_yes_pred"] = mean(yes_pred)
        if yes_gold:
            out["boolean_yes_gap"] = abs(out["boolean_yes_pred"] - out["boolean_yes_gold"])
    if ext_pred_words:
        out["extraction_len_ratio"] = mean(ext_pred_words) / mean(ext_gold_words)
    if echo:
        out["echo_rate"] = mean(echo)
        out["json_rate"] = mean(json_out)
    return out


def eval_families(include_test: bool = False) -> list[tuple[str, callable, callable, int]]:
    """In-run evals leave SynthQA test out; it is scored once, by ``score``, on the chosen checkpoint."""
    def squad_rows():
        rows = list(clean.open_dataset(SQUAD_V2_VAL, streaming=False))
        rng = keyed_rng("squad-eval")
        ans = [r for r in rows if _squad_spans(r)]
        unans = [r for r in rows if not _squad_spans(r)]
        rng.shuffle(ans)
        rng.shuffle(unans)
        return ans[:100] + unans[:100]

    def hotpot_rows():
        rows = list(clean.open_dataset(HOTPOT_VAL, streaming=False))
        keyed_rng("hotpot-eval").shuffle(rows)
        return rows[:100]

    def hotpot_bool_rows():
        """Held-out Hotpot Yes/No; SynthQA dev booleans are memorized for F1."""
        yes, no = [], []
        for row in clean.open_dataset(HOTPOT_VAL, streaming=False):
            gold = _hotpot_gold(row)
            (yes if gold == "Yes" else no if gold == "No" else []).append(row)
        rng = keyed_rng("hotpot-bool-eval")
        rng.shuffle(yes)
        rng.shuffle(no)
        n = 40
        return yes[:n] + no[:n]

    families = [
        ("synthqa_dev", lambda: synthqa_eval_rows("dev"), synthqa_eval_item, 160),
        ("squad", squad_rows, squad_eval_item, 64),
        ("hotpot", hotpot_rows, hotpot_eval_item, 48),
        ("hotpot_bool", hotpot_bool_rows, hotpot_eval_item, 8),
        ("synthqa_bool", synthqa_bool_rows, synthqa_eval_item, 8),
        ("teapot_chat", teapot_eval_rows, teapot_eval_item, 160),
    ]
    if include_test:
        families.insert(0, ("synthqa_test", lambda: synthqa_eval_rows("test"), synthqa_eval_item, 160))
    return families


def format_mean(flat: dict[str, float], family: str, metric: str) -> float | None:
    values = [flat[f"{family}/{fmt}/{metric}"] for fmt in CONTEXT_FORMATS if f"{family}/{fmt}/{metric}" in flat]
    return sum(values) / len(values) if values else None


# Selection is on dev only. Floors keep a dev gain from costing refusals or reasoning.
# 6a73e9-2m trained on every SynthQA train context, so on the dev split it scores
# 0.96 F1 with no false refusals: memorized, not a selection signal. The continue arm
# selects on the clean SQuAD and Hotpot validation sets and keeps dev as a forgetting
# guard; the fresh arm, which never saw the dev contexts, selects on dev.
SELECT_FAMILIES = {"continue": ("squad", "hotpot"), "fresh": ("synthqa_dev",)}
GATE_FAMILY = {"continue": "squad", "fresh": "synthqa_dev"}
FALSE_REFUSAL_MAX = 0.10
UNANS_ABSTAIN_MIN = 0.55
# 6a73e9-2m starts at SQuAD false refusal 0.153, so the continue arm gates on
# "no worse than the init" and leaves the absolute targets to the pass criteria.
ABSOLUTE_GATES = {"continue": False, "fresh": True}
# (family, metric, allowed change vs baseline, +1 = may not fall more than slack, -1 = may not rise more than slack)
STAGE1_FLOORS = {
    "continue": (
        ("hotpot", "answerable_f1", 0.02, 1),
        ("squad", "answerable_f1", 0.02, 1),
        ("squad", "false_refusal", 0.0, -1),
        ("squad", "unanswerable_abstain", 0.03, 1),
        ("synthqa_dev", "answerable_f1", 0.03, 1),
        ("synthqa_dev", "false_refusal", 0.03, -1),
        ("hotpot_bool", "boolean_acc", 0.02, 1),
        ("hotpot_bool", "boolean_yes_gap", 0.08, -1),
        ("synthqa_bool", "boolean_acc", 0.02, 1),
        ("synthqa_bool", "boolean_yes_gap", 0.08, -1),
    ),
    "fresh": (
        ("hotpot", "answerable_f1", 0.02, 1),
        ("squad", "answerable_f1", 0.02, 1),
    ),
}
# Stage 2 compares against the stage-1 best (scored into the baseline file) and is stricter.
# F1 slacks are the proposal §7 numbers. Echo / SQuAD FR may not rise; unanswerable
# abstain may not fall more than 0.02 (writing must not teach “always answer”);
# boolean holds within the stage-1 slacks. writing_abstain is a hard flag below.
STAGE2_FLOORS = (
    ("synthqa_dev", "answerable_f1", 0.01, 1),
    ("hotpot", "answerable_f1", 0.01, 1),
    ("squad", "answerable_f1", 0.02, 1),
    ("synthqa_dev", "false_refusal", 0.02, -1),
    ("squad", "false_refusal", 0.0, -1),
    ("squad", "unanswerable_abstain", 0.02, 1),
    ("synthqa_dev", "echo_rate", 0.01, -1),
    ("teapot_chat", "echo_rate", 0.01, -1),
    ("hotpot_bool", "boolean_acc", 0.02, 1),
    ("synthqa_bool", "boolean_acc", 0.02, 1),
    ("synthqa_bool", "boolean_yes_gap", 0.08, -1),
)


def selection(
    flat: dict[str, float], baseline: dict[str, float] | None, stage: int | None = None, arm: str | None = None
) -> tuple[float | None, str]:
    stage = STAGE if stage is None else stage
    arm = ARM if arm is None else arm
    scores = [format_mean(flat, family, "answerable_f1") for family in SELECT_FAMILIES[arm]]
    if any(v is None for v in scores):
        return None, "no selection F1"
    gate = GATE_FAMILY[arm]
    refusal = format_mean(flat, gate, "false_refusal") or 0.0
    abstain = format_mean(flat, gate, "unanswerable_abstain")
    if ABSOLUTE_GATES[arm] and refusal > FALSE_REFUSAL_MAX:
        return None, f"{gate} false refusal {refusal:.3f} > {FALSE_REFUSAL_MAX}"
    if ABSOLUTE_GATES[arm] and abstain is not None and abstain < UNANS_ABSTAIN_MIN:
        return None, f"{gate} unanswerable abstain {abstain:.3f} < {UNANS_ABSTAIN_MIN}"
    if baseline:
        for family, metric, slack, direction in STAGE2_FLOORS if stage >= 2 else STAGE1_FLOORS[arm]:
            now, base = format_mean(flat, family, metric), format_mean(baseline, family, metric)
            if now is None or base is None:
                continue
            if direction > 0 and now < base - slack:
                return None, f"{family} {metric} {now:.3f} < baseline {base:.3f} - {slack}"
            if direction < 0 and now > base + slack:
                return None, f"{family} {metric} {now:.3f} > baseline {base:.3f} + {slack}"
    if stage >= 2:
        if clean.writing_abstain_flagged(flat):
            return None, "writing abstain flagged"
        if clean.explore_copy_flagged(flat):
            return None, "Explore copy flagged"
    return sum(scores) / len(scores), "ok"


def qa_metrics(model, tokenizer, device, cap: int = 400, include_test: bool = False) -> dict[str, float]:
    """Every eval family in every context format, plus per-family means and format spread."""
    flat: dict[str, float] = {}
    for family, load_rows, make_item, max_new in eval_families(include_test):
        rows = load_rows()
        for fmt in CONTEXT_FORMATS:
            items = [it for it in (make_item(row, fmt) for row in rows[:cap]) if it]
            preds: list[str] = []
            for start in range(0, len(items), EVAL_BATCH):
                batch = items[start : start + EVAL_BATCH]
                preds.extend(_generate(model, tokenizer, [it["prompt"] for it in batch], max_new, SEQ_LEN, device))
            for name, value in score_items(items, preds).items():
                flat[f"{family}/{fmt}/{name}"] = value
            dump_wrong(family, fmt, items, preds)
        for metric in ("answerable_f1", "false_refusal", "unanswerable_abstain", "boolean_acc",
                       "boolean_yes_pred", "boolean_yes_gold", "boolean_yes_gap", "echo_rate", "json_rate"):
            mean = format_mean(flat, family, metric)
            if mean is not None:
                flat[f"{family}/mean/{metric}"] = mean
        f1s = [flat.get(f"{family}/{fmt}/answerable_f1") for fmt in CONTEXT_FORMATS]
        f1s = [v for v in f1s if v is not None]
        if f1s:
            flat[f"{family}/format_spread"] = max(f1s) - min(f1s)
    return flat


def dump_wrong(family: str, fmt: str, items: list[dict], preds: list[str]) -> None:
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    with WRONG_JSONL.open("a", encoding="utf-8") as handle:
        shown = 0
        for item, pred in zip(items, preds):
            _em, f1, _ = best_span_scores(pred, item["golds"])
            if f1 >= 0.5 or shown >= 8:
                continue
            shown += 1
            handle.write(json.dumps({"family": family, "format": fmt, "question": item["question"],
                                     "gold": item["golds"][0], "pred": pred, "f1": f1}, ensure_ascii=False) + "\n")


def load_baseline() -> dict[str, float] | None:
    if BASELINE_JSON.exists():
        return json.loads(BASELINE_JSON.read_text()).get("metrics")
    return None


def _score_named_family(model, tokenizer, device, family_name: str, cap: int = 400) -> dict[str, float]:
    flat: dict[str, float] = {}
    for family, load_rows, make_item, max_new in eval_families():
        if family != family_name:
            continue
        rows = load_rows()
        for fmt in CONTEXT_FORMATS:
            items = [it for it in (make_item(row, fmt) for row in rows[:cap]) if it]
            preds: list[str] = []
            for start in range(0, len(items), EVAL_BATCH):
                batch = items[start : start + EVAL_BATCH]
                preds.extend(_generate(model, tokenizer, [it["prompt"] for it in batch], max_new, SEQ_LEN, device))
            for name, value in score_items(items, preds).items():
                flat[f"{family}/{fmt}/{name}"] = value
        for metric in ("answerable_f1", "false_refusal", "boolean_acc", "boolean_yes_pred",
                       "boolean_yes_gold", "boolean_yes_gap"):
            mean = format_mean(flat, family, metric)
            if mean is not None:
                flat[f"{family}/mean/{metric}"] = mean
    return flat


def ensure_boolean_baseline(device: str | None = None) -> dict[str, float] | None:
    """Score boolean val families on the init without touching SynthQA test."""
    current = load_baseline()
    if current is None:
        return None
    missing = [name for name in ("hotpot_bool", "synthqa_bool") if not any(key.startswith(name + "/") for key in current)]
    if not missing:
        return current
    import torch
    from transformers import AutoTokenizer
    from teapottrainer.chat_formats import push_chat_format

    push_chat_format("smollm")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(INIT_FROM, trust_remote_code=True)
    clean.set_tokenizer(tokenizer)
    model = TeapotForCausalLM.from_pretrained(INIT_FROM).to(device)
    model.config.reasoning_effort = 1
    model.eval()
    extra: dict[str, float] = {}
    for name in missing:
        extra.update(_score_named_family(model, tokenizer, device, name))
    current.update(extra)
    payload = json.loads(BASELINE_JSON.read_text())
    payload["metrics"] = current
    BASELINE_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    acc = current.get("hotpot_bool/mean/boolean_acc")
    pred = current.get("hotpot_bool/mean/boolean_yes_pred")
    gold = current.get("hotpot_bool/mean/boolean_yes_gold")
    print(f" merged boolean val into baseline  hotpot_acc={acc}  yes_pred={pred}  yes_gold={gold}  synthqa_acc={current.get('synthqa_bool/mean/boolean_acc')}")
    del model
    return current


def average_checkpoints(paths: list[str], out: str) -> None:
    """Cheap uniform average of floating weights. Tokenizer copied from the first path."""
    import torch
    from transformers import AutoTokenizer

    if len(paths) < 2:
        raise SystemExit("soup needs at least two checkpoints")
    models = [TeapotForCausalLM.from_pretrained(path) for path in paths]
    acc = {key: value.detach().float().clone() for key, value in models[0].state_dict().items() if value.is_floating_point()}
    for model in models[1:]:
        other = model.state_dict()
        for key in acc:
            acc[key] += other[key].detach().float()
    merged = models[0].state_dict()
    scale = 1.0 / len(models)
    for key, value in acc.items():
        merged[key] = (value * scale).to(merged[key].dtype)
    models[0].load_state_dict(merged)
    Path(out).mkdir(parents=True, exist_ok=True)
    models[0].save_pretrained(out)
    AutoTokenizer.from_pretrained(paths[0], trust_remote_code=True).save_pretrained(out)
    print(f" wrote soup of {len(paths)} checkpoints to {out}")


class QaFormatsTrainer(clean.CleanSftTrainer):
    """Per-format QnA evals every EVAL_EVERY_TOKENS; best checkpoint by SynthQA dev F1."""

    baseline: dict[str, float] | None = None
    best_dev: float | None = None

    def qa_metrics(self, model, tokenizer) -> dict[str, float]:
        return qa_metrics(model, tokenizer, self.device, self.eval_example_cap)

    def run_evaluation_suite(self, model, tokenizer, phase_name, global_step, update_best=True, metric_group="eval"):
        live = _unwrap(model)
        previous = int(getattr(live.config, "reasoning_effort", 1) or 1)
        try:
            live.config.reasoning_effort = 1
            snapshot = str(Path(self.output_dir) / "checkpoints" / f"{phase_name}_at_eval")
            self._save_chat = True
            self._save_weights(live, tokenizer, snapshot)
            flat = self.qa_metrics(live, tokenizer)
            if STAGE >= 2:
                flat.update(self._writing_metrics(live, tokenizer))
            if self.baseline is None:
                self.baseline = load_baseline()
                if self.baseline is None:
                    print(f" no {BASELINE_JSON}; floors are not applied until `python train_qa_formats.py baseline` runs")
            score, reason = selection(flat, self.baseline)
            is_best = score is not None and (self.best_dev is None or score > self.best_dev)
            if is_best:
                self.best_dev = score
                best_dir = str(Path(self.output_dir) / "checkpoints" / "sft_best_dev")
                self._save_weights(live, tokenizer, best_dir)
                Path(best_dir, "metrics.json").write_text(json.dumps({"step": global_step, "dev_f1": score, "metrics": flat}, indent=2) + "\n")
            elif Path(snapshot).exists():
                shutil.rmtree(snapshot, ignore_errors=True)
            print(f" QA_EVAL {phase_name} step {global_step} dev_f1={score if score is not None else 'gated'} ({reason}){'  BEST' if is_best else ''}")
            for key in sorted(flat):
                if "/mean/" in key or key.endswith("format_spread"):
                    print(f"   {key}: {flat[key]:.3f}")
            RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
            with EVAL_JSONL.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"phase": phase_name, "step": global_step, "arm": ARM, "stage": STAGE,
                                         "dev_f1": score, "gate": reason, "best": is_best, "metrics": flat}) + "\n")
            self._log_metrics(phase_name, global_step, flat, group=metric_group)
            return flat
        finally:
            live.config.reasoning_effort = previous


def set_reasoning_effort_qa_formats_r1(model, phase: str) -> None:
    """Force r=1. Unique qualname so this run does not resume 6a73e9."""
    model.config.reasoning_effort = 1


def freeze_embedder_qa_formats_r1(model, phase: str) -> None:
    """Freeze teapotembedding. Unique qualname; this run does not train retrieval."""
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_clean_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._clean_embedder_frozen = True
    print(f" Frozen teapotembedding ({sum(p.numel() for p in embedder.parameters()):,} params).")


def build_config() -> TrainingConfig:
    phase = TrainingPhase(
        name="sft",
        token_budget=TOKEN_BUDGET,
        datasets=mix_datasets(),
        eval_datasets=[],
        lr=PEAK_LR,
        compile=False,
        checkpoint=CheckpointRule(every_tokens=EVAL_EVERY_TOKENS, every_percent=100.0),
        before_batch=[set_reasoning_effort_qa_formats_r1, freeze_embedder_qa_formats_r1],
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
        phases=[phase],
        tokenizer="HuggingFaceTB/SmolLM2-135M",
        chat_format="smollm",
        init_from=INIT_FROM,
        batch_size=8,
        grad_accum=16,
        lr=PEAK_LR,
        compile=False,
        weight_decay=0.1,
        eval_every_tokens=EVAL_EVERY_TOKENS,
        eval_every_percent=100.0,
    )


def score_checkpoint(path: str, out: Path, include_test: bool, device: str | None = None) -> dict[str, float]:
    import torch
    from transformers import AutoTokenizer
    from teapottrainer.chat_formats import push_chat_format

    push_chat_format("smollm")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    clean.set_tokenizer(tokenizer)
    model = TeapotForCausalLM.from_pretrained(path).to(device)
    model.config.reasoning_effort = 1
    model.eval()
    flat = qa_metrics(model, tokenizer, device, include_test=include_test)
    if STAGE >= 2:
        clean.cache_eval_holdouts()
        flat.update(clean.score_writing_checkpoint(path, device=device))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoint": path, "metrics": flat}, indent=2) + "\n")
    for key in sorted(flat):
        if "/mean/" in key or key.endswith("format_spread"):
            print(f"   {key}: {flat[key]:.3f}")
    print(f" wrote {out}")
    return flat


def score_baseline(device: str | None = None) -> dict[str, float]:
    """Score INIT_FROM before training, SynthQA test included. Selection floors read this."""
    flat = score_checkpoint(INIT_FROM, BASELINE_JSON, include_test=True, device=device)
    BASELINE_JSON.write_text(json.dumps({"init": INIT_FROM, "metrics": flat}, indent=2) + "\n")
    return flat


def main():
    import sys

    if sys.argv[1:] == ["baseline"]:
        score_baseline()
        return
    if sys.argv[1:] == ["mix"]:
        check_mix()
        return
    if len(sys.argv) == 3 and sys.argv[1] == "score":
        path = sys.argv[2]
        score_checkpoint(path, RUN_LOG_DIR / f"score_{Path(path).name}_stage{STAGE}.json", include_test=True)
        return
    if len(sys.argv) == 3 and sys.argv[1] == "eval":
        path = sys.argv[2]
        score_checkpoint(path, RUN_LOG_DIR / f"eval_{Path(path).name}_stage{STAGE}.json", include_test=False)
        return
    if len(sys.argv) >= 4 and sys.argv[1] == "soup":
        *ckpts, out = sys.argv[2:]
        average_checkpoints(ckpts, out)
        return
    from transformers import AutoTokenizer
    from teapottrainer.chat_formats import push_chat_format

    push_chat_format("smollm")
    tokenizer = AutoTokenizer.from_pretrained(INIT_FROM, trust_remote_code=True)
    clean.set_tokenizer(tokenizer)
    check_mix()
    if STAGE >= 2:
        clean.cache_eval_holdouts()
    if load_baseline() is None:
        raise SystemExit(f"run `python train_qa_formats.py baseline` first ({BASELINE_JSON} missing)")
    ensure_boolean_baseline()
    print(f" init {INIT_FROM}  lr {PEAK_LR}  budget {TOKEN_BUDGET:,}  eval every {EVAL_EVERY_TOKENS:,}")
    clean.reset_mixture_length_stats()
    trainer = QaFormatsTrainer(config=build_config())
    trainer.eval_example_cap = 400
    trainer.train(fresh=True)


if __name__ == "__main__":
    main()
