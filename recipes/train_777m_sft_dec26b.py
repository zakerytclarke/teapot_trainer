"""Short 777M SFT continuation after the Dec 26a 12.5M false-refusal stop.

Starts from sft_125014268tok, the QnA keep. Does not resume dec26a or dec25b,
and does not start from the dec26a 12.5M weights. Architecture and frozen
MiniLM stay as saved. r=1 only. New run directory.

Unanswerable shares stay at the Dec 25b levels, below the failed Dec 26a mix.
The lever is contrastive pairs: each added abstain row, gold
``The context does not contain the answer.``, is emitted with an answerable
row from the same passage whose gold answer is in that passage. Abstain stays
at or below 9% of QnA. Learning rate is 3e-5. Budget is 5M, eval at 2.5M and
at the end.

Optimizer resume files are not written. The disk cannot hold the trainer's
double resume rewrite beside the eval checkpoints. A crash restarts from the
keep checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from teapottrainer import (  # noqa: E402
    CheckpointRule,
    DatasetSourceConfig,
    DatasetSpec,
    HERMES_FUNCTION_CALLING,
    HOTPOT_CONTRASTIVE,
    ModelConfig,
    SMOLTALK_REWRITE,
    SMOLTALK_SUMMARIZE,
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
    drop,
    fineweb_edu,
    gsm8k,
    hotpot,
    smoltalk_apigen_aliased,
    smoltalk_openhermes,
    squad_v2,
    synthqa,
    teapot_chat,
    ultrachat,
)
from teapottrainer.evals import evaluate_source  # noqa: E402
from teapottrainer.formatting import (  # noqa: E402
    ABSTAIN_TEXT,
    DECISION_RULES,
    _as_text,
    _hotpot_context,
    _synthqa_boolean_polarity,
    _synthqa_is_json,
    _tool_call_text,
    contrastive_question,
    format_gsm8k,
    format_hermes,
    format_squad,
    format_squad_answerable,
    format_squad_unanswerable,
    format_synthqa_answerable,
    format_synthqa_unanswerable,
    render_prompt,
)
from train import (  # noqa: E402
    LIVE_OUTPUT_DIR,
    build_777m_rag_config,
    freeze_embedder_777m,
    set_reasoning_effort_777m_r1,
)

INIT_FROM = os.path.join(
    "runs",
    "teapot-777m-sft-dec25b",
    "checkpoints",
    "sft_125014268tok",
)
OUTPUT_DIR = "./runs/teapot-777m-sft-dec26b"
TOKEN_BUDGET = 5_000_000
EVAL_EVERY = 2_500_000
PEAK_LR = 3.0e-5
FALSE_REFUSAL_STOP = 0.15
ABSTAIN_QNA_CAP = 0.09
PROTECTED_INIT = os.path.abspath(INIT_FROM)
MIN_FREE_BYTES = 16 * 1024**3

SENTENCE_SYSTEM = (
    "Answer the question using only the context. "
    "Reply in a short useful sentence. "
    f"If the context does not contain the answer, reply exactly: {ABSTAIN_TEXT}"
)

EXPLORE_REWRITE = DatasetSourceConfig(
    name="Wanfq/Explore_Instruct_Rewriting_32k",
    split="train",
    is_sft=True,
    chat_template_fn=lambda row: format_explore_rewrite(row),
)

SMOLTALK_REWRITE_TEST = SMOLTALK_REWRITE.model_copy(update={"split": "test"})
SMOLTALK_SUMMARIZE_TEST = SMOLTALK_SUMMARIZE.model_copy(update={"split": "test"})

SEARCH_NAMES = ("web_search", "search", "lookup", "find_passages")


def _digest(text: str) -> int:
    return hashlib.sha256(text.encode()).digest()[0]


def context_format(key: str) -> str:
    slot = _digest(key) % 100
    if slot < 40:
        return "tool"
    if slot < 65:
        return "separate"
    return "inline"


def sentence_gold(answer: str) -> str:
    text = (answer or "").strip()
    if not text:
        return ABSTAIN_TEXT
    if text == ABSTAIN_TEXT:
        return text
    lowered = text.lower().rstrip(".")
    if lowered in {"yes", "no", "true", "false"}:
        return text
    if text[-1] in ".!?":
        return text
    return f"The answer is {text}."


def _chunks(context: str, limit: int = 900) -> list[str]:
    parts = [part.strip() for part in (context or "").split("\n\n") if part.strip()]
    if not parts:
        text = (context or "").strip()
        return [text] if text else []
    merged: list[str] = []
    buf = ""
    for part in parts:
        if buf and len(buf) + 2 + len(part) > limit:
            merged.append(buf)
            buf = part
        else:
            buf = part if not buf else f"{buf}\n\n{part}"
    if buf:
        merged.append(buf)
    return merged


def qna_prompt(context: str, question: str, system: str, key: str) -> str:
    fmt = context_format(key)
    if fmt == "tool":
        messages = [{"role": "system", "content": system}]
        for chunk in _chunks(context):
            messages.append({"role": "tool", "content": chunk})
        messages.append({"role": "user", "content": question})
        return render_prompt(messages)
    if fmt == "separate":
        return render_prompt(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": context},
                {"role": "user", "content": question},
            ]
        )
    user = f"Context:\n{context}\n\nQuestion: {question}"
    return render_prompt(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    )


_SYNTHQA_TRUE = 242
_SYNTHQA_FALSE = 141


def _keep_synthqa_boolean(row: dict, answer: str) -> bool:
    polarity = _synthqa_boolean_polarity(answer)
    if polarity is None:
        return True
    if polarity == "false":
        return True
    digest = int(
        hashlib.sha256(
            f"{row.get('question') or ''}\n{row.get('context') or ''}".encode()
        ).hexdigest()[:8],
        16,
    )
    return (digest % _SYNTHQA_TRUE) < _SYNTHQA_FALSE


def _hotpot_yes_no(answer: str) -> str | None:
    lowered = (answer or "").strip().lower()
    if lowered in {"yes", "true"}:
        return "true"
    if lowered in {"no", "false"}:
        return "false"
    return None


def _keep_hotpot_boolean(row: dict, answer: str) -> bool:
    polarity = _hotpot_yes_no(answer)
    if polarity is None:
        return True
    digest = hashlib.sha256(
        f"{row.get('question') or ''}\n{row.get('answer') or ''}".encode()
    ).digest()[0]
    want_true = digest % 2 == 0
    return (polarity == "true") == want_true


def format_squad_sentence(row: dict) -> tuple[str, str] | None:
    base = format_squad_answerable(row) or format_squad_unanswerable(row)
    if base is None:
        texts = (row.get("answers") or {}).get("text") or []
        answer = texts[0].strip() if texts else ABSTAIN_TEXT
    else:
        answer = base[1]
    context = str(row.get("context") or "").strip()
    question = str(row.get("question") or "").strip()
    if not context or not question:
        return None
    gold = ABSTAIN_TEXT if answer == ABSTAIN_TEXT or not answer else sentence_gold(answer)
    key = f"squad\n{question}\n{context[:240]}"
    return qna_prompt(context, question, SENTENCE_SYSTEM, key), gold


def format_squad_answerable_sentence(row: dict) -> tuple[str, str] | None:
    if format_squad_answerable(row) is None:
        return None
    return format_squad_sentence(row)


def format_squad_unanswerable_sentence(row: dict) -> tuple[str, str] | None:
    if format_squad_unanswerable(row) is None:
        return None
    return format_squad_sentence(row)


def format_squad_contrastive_sentence(row: dict) -> tuple[str, str] | None:
    context = str(row.get("context") or "").strip()
    texts = (row.get("answers") or {}).get("text") or []
    answer = next((str(text).strip() for text in texts if str(text).strip()), "")
    asked = contrastive_question(context, answer)
    if not context or not asked:
        return None
    key = f"squad-c\n{asked}\n{context[:240]}"
    return qna_prompt(context, asked, SENTENCE_SYSTEM, key), ABSTAIN_TEXT


def _answer_in_passage(context: str, answer: str) -> bool:
    needle = (answer or "").strip()
    haystack = context or ""
    return bool(needle) and needle.lower() in haystack.lower()


def format_squad_contrastive_pair(row: dict) -> list[tuple[str, str]] | None:
    """Same SQuAD passage: answerable sentence, then an abstain contrast."""
    context = str(row.get("context") or "").strip()
    texts = (row.get("answers") or {}).get("text") or []
    answer = next((str(text).strip() for text in texts if str(text).strip()), "")
    question = str(row.get("question") or "").strip()
    if not context or not question or not _answer_in_passage(context, answer):
        return None
    asked = contrastive_question(context, answer)
    if not asked:
        return None
    key = f"squad-pair\n{context[:240]}"
    answerable = (qna_prompt(context, question, SENTENCE_SYSTEM, key), sentence_gold(answer))
    abstain = (qna_prompt(context, asked, SENTENCE_SYSTEM, key), ABSTAIN_TEXT)
    return [answerable, abstain]


def format_hotpot_sentence(row: dict, *, balance: bool = True) -> tuple[str, str] | None:
    context = _hotpot_context(row)
    question = str(row.get("question") or "").strip()
    answer = str(row.get("answer") or "").strip()
    if not context or not question or not answer:
        return None
    if balance and not _keep_hotpot_boolean(row, answer):
        return None
    key = f"hotpot\n{question}\n{context[:240]}"
    return qna_prompt(context, question, SENTENCE_SYSTEM, key), sentence_gold(answer)


def format_hotpot_sentence_eval(row: dict) -> tuple[str, str] | None:
    return format_hotpot_sentence(row, balance=False)


def format_hotpot_contrastive_sentence(row: dict) -> tuple[str, str] | None:
    context = _hotpot_context(row)
    asked = contrastive_question(context, str(row.get("answer") or ""))
    if not context or not asked:
        return None
    key = f"hotpot-c\n{asked}\n{context[:240]}"
    return qna_prompt(context, asked, SENTENCE_SYSTEM, key), ABSTAIN_TEXT


def format_drop_sentence(row: dict) -> tuple[str, str] | None:
    spans = [_as_text(span) for span in ((row.get("answers_spans") or {}).get("spans") or [])]
    spans = [span for span in spans if span]
    passage = _as_text(row.get("passage"))
    question = _as_text(row.get("question"))
    if not spans or not passage or not question:
        return None
    key = f"drop\n{question}\n{passage[:240]}"
    return qna_prompt(passage, question, SENTENCE_SYSTEM, key), sentence_gold(spans[0])


def format_synthqa_sentence(row: dict, *, balance: bool = True) -> tuple[str, str] | None:
    if _synthqa_is_json(row):
        return None
    context = _as_text(row.get("context"))
    question = _as_text(row.get("question"))
    if not context or not question:
        return None
    answer = _as_text(row.get("answer"))
    if row.get("type") == "unanswerable" or not answer:
        answer = ABSTAIN_TEXT
    elif (
        balance
        and str(row.get("type") or "").strip().lower() == "boolean"
        and not _keep_synthqa_boolean(row, answer)
    ):
        return None
    gold = ABSTAIN_TEXT if answer == ABSTAIN_TEXT else sentence_gold(answer)
    key = f"synthqa\n{question}\n{context[:240]}"
    return qna_prompt(context, question, SENTENCE_SYSTEM, key), gold


def format_synthqa_sentence_eval(row: dict) -> tuple[str, str] | None:
    return format_synthqa_sentence(row, balance=False)


def format_synthqa_answerable_sentence(row: dict) -> tuple[str, str] | None:
    if format_synthqa_answerable(row) is None:
        return None
    return format_synthqa_sentence(row)


def format_synthqa_unanswerable_sentence(row: dict) -> tuple[str, str] | None:
    if format_synthqa_unanswerable(row) is None:
        return None
    return format_synthqa_sentence(row)


def format_synthqa_contrastive_sentence(row: dict) -> tuple[str, str] | None:
    if _synthqa_is_json(row):
        return None
    if row.get("type") == "unanswerable" or not _as_text(row.get("answer")):
        return None
    context = _as_text(row.get("context"))
    asked = contrastive_question(context, _as_text(row.get("answer")))
    if not context or not asked:
        return None
    key = f"synthqa-c\n{asked}\n{context[:240]}"
    return qna_prompt(context, asked, SENTENCE_SYSTEM, key), ABSTAIN_TEXT


def format_synthqa_contrastive_pair(row: dict) -> list[tuple[str, str]] | None:
    """Same SynthQA passage: answerable sentence, then an abstain contrast."""
    if format_synthqa_answerable_sentence(row) is None:
        return None
    context = _as_text(row.get("context"))
    question = _as_text(row.get("question"))
    answer = _as_text(row.get("answer"))
    if not context or not question or not _answer_in_passage(context, answer):
        return None
    asked = contrastive_question(context, answer)
    if not asked:
        return None
    key = f"synthqa-pair\n{context[:240]}"
    gold = sentence_gold(answer)
    if gold == ABSTAIN_TEXT:
        return None
    answerable = (qna_prompt(context, question, SENTENCE_SYSTEM, key), gold)
    abstain = (qna_prompt(context, asked, SENTENCE_SYSTEM, key), ABSTAIN_TEXT)
    return [answerable, abstain]


def format_teapot_chat_formats(row: dict) -> tuple[str, str] | None:
    system = _as_text(row.get("system_prompt")) or (
        'You are Teapot. If a user asks who you are, reply "I am Teapot".'
    )
    query = _as_text(row.get("query"))
    response = _as_text(row.get("response"))
    if not query or not response:
        return None
    context = _as_text(row.get("context"))
    if not context:
        prompt = render_prompt(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": query},
            ]
        )
        return prompt, response
    key = f"teapot\n{query}\n{context[:240]}"
    return qna_prompt(context, query, system, key), response


def _user_turn_rewrite(instruction: str, text: str, output: str) -> tuple[str, str] | None:
    instruction = (instruction or "").strip()
    text = (text or "").strip()
    output = (output or "").strip()
    if not instruction or not text or not output:
        return None
    user = f"{instruction}\n\n{text}"
    prompt = render_prompt(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user},
        ]
    )
    return prompt, output


def format_smol_rewrite_user(row: dict) -> tuple[str, str] | None:
    messages = row.get("messages") or []
    system = user = answer = ""
    for message in messages:
        role = str(message.get("role") or "")
        content = _as_text(message.get("content"))
        if role == "system" and content and not system:
            system = content
        elif role == "user" and content and not user:
            user = content
        elif role == "assistant" and content and not answer:
            answer = content
    return _user_turn_rewrite(system or "Rewrite the following text.", user, answer)


def format_smol_summarize_user(row: dict) -> tuple[str, str] | None:
    return format_smol_rewrite_user(row)


def _search_name(question: str) -> str:
    return SEARCH_NAMES[_digest(question) % len(SEARCH_NAMES)]


def _search_tools(name: str) -> str:
    return json.dumps(
        [
            {
                "name": name,
                "description": "Search for passages relevant to the query.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        ],
        ensure_ascii=False,
    )


def search_system(name: str) -> str:
    return (
        f"{DECISION_RULES}\n\n"
        f"You have access to the following tools:\n<tools>{_search_tools(name)}</tools>\n"
        f"Call {name} before answering a factual question. "
        "After the tool result, reply in a short useful sentence using only that result. "
        f"If the result does not contain the answer, reply exactly: {ABSTAIN_TEXT}"
    )


def search_tool_pairs(question: str, context: str, gold: str) -> list[tuple[str, str]] | None:
    """Two turns: call the aliased search tool, then answer from the returned passage."""
    question = (question or "").strip()
    context = (context or "").strip()
    gold = (gold or "").strip()
    if not question or not context or not gold:
        return None
    name = _search_name(question)
    system = search_system(name)
    call = _tool_call_text([{"name": name, "arguments": {"query": question}}])
    first = render_prompt(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
    )
    second = render_prompt(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
            {"role": "assistant", "content": call},
            {"role": "tool", "content": context},
        ]
    )
    if not first or not second:
        return None
    return [(first, call), (second, gold)]


def format_squad_search(row: dict) -> list[tuple[str, str]] | None:
    context = str(row.get("context") or "").strip()
    question = str(row.get("question") or "").strip()
    texts = (row.get("answers") or {}).get("text") or []
    answer = next((str(text).strip() for text in texts if str(text).strip()), "")
    gold = sentence_gold(answer) if answer else ABSTAIN_TEXT
    return search_tool_pairs(question, context, gold)


def format_hotpot_search(row: dict) -> list[tuple[str, str]] | None:
    context = _hotpot_context(row)
    question = str(row.get("question") or "").strip()
    answer = str(row.get("answer") or "").strip()
    if not answer:
        return None
    return search_tool_pairs(question, context, sentence_gold(answer))


def format_synthqa_search(row: dict) -> list[tuple[str, str]] | None:
    pair = format_synthqa_sentence(row, balance=True)
    if pair is None:
        return None
    context = _as_text(row.get("context"))
    question = _as_text(row.get("question"))
    return search_tool_pairs(question, context, pair[1])


def format_explore_rewrite(row: dict) -> tuple[str, str] | None:
    return _user_turn_rewrite(
        _as_text(row.get("instruction")),
        _as_text(row.get("input")),
        _as_text(row.get("output")),
    )


# Dec 25b shares, scaled to this 5M continuation. Unanswerable stays at the
# Dec 25b counts, below Dec 26a. Each added abstain share is half of a
# contrastive pair whose other half is an answerable row from the same passage.
# UltraChat drops by 2 so QnA can hold those pairs and abstain stays <= 9%.
MIX_M = {
    "ultrachat": 14,
    "openhermes": 6,
    "fineweb": 4,
    "squad_answerable": 34,
    "squad_unanswerable": 1,
    "squad_contrastive_pair": 2,
    "hotpot": 14,
    "hotpot_contrastive": 2,
    "drop": 10,
    "synthqa_answerable": 10,
    "synthqa_unanswerable": 2,
    "synthqa_contrastive": 1,
    "synthqa_contrastive_pair": 2,
    "teapot_chat": 12,
    "squad_search": 6,
    "hotpot_search": 3,
    "synthqa_search": 3,
    "rewrite": 3,
    "summarize": 3,
    "explore": 2,
    "gsm8k": 6,
    "hermes": 4,
    "apigen": 6,
}

# Dec 26a unanswerable shares. This run must not go above them.
DEC26A_UNANSWERABLE = {"squad_unanswerable": 2, "synthqa_unanswerable": 3}


def _tokens(millions: float) -> int:
    return int(round(millions * TOKEN_BUDGET / 150))


def build_mix() -> list[DatasetSpec]:
    """50M continuation. Abstain stays under 25% of in-context QnA tokens."""
    mix = [
        DatasetSpec(source=ultrachat.train, target_tokens=_tokens(MIX_M["ultrachat"])),
        DatasetSpec(source=smoltalk_openhermes.train, target_tokens=_tokens(MIX_M["openhermes"])),
        DatasetSpec(source=fineweb_edu.train, target_tokens=_tokens(MIX_M["fineweb"])),
        DatasetSpec(
            source=SQUAD_V2_ANSWERABLE.formatted(format_squad_answerable_sentence),
            target_tokens=_tokens(MIX_M["squad_answerable"]),
        ),
        DatasetSpec(
            source=SQUAD_V2_UNANSWERABLE.formatted(format_squad_unanswerable_sentence),
            target_tokens=_tokens(MIX_M["squad_unanswerable"]),
        ),
        DatasetSpec(
            source=squad_v2.train.formatted(format_squad_contrastive_pair),
            target_tokens=_tokens(MIX_M["squad_contrastive_pair"]),
        ),
        DatasetSpec(
            source=hotpot.train.formatted(format_hotpot_sentence),
            target_tokens=_tokens(MIX_M["hotpot"]),
        ),
        DatasetSpec(
            source=HOTPOT_CONTRASTIVE.formatted(format_hotpot_contrastive_sentence),
            target_tokens=_tokens(MIX_M["hotpot_contrastive"]),
        ),
        DatasetSpec(
            source=drop.train.formatted(format_drop_sentence),
            target_tokens=_tokens(MIX_M["drop"]),
        ),
        DatasetSpec(
            source=SYNTHQA_ANSWERABLE.formatted(format_synthqa_answerable_sentence),
            target_tokens=_tokens(MIX_M["synthqa_answerable"]),
        ),
        DatasetSpec(
            source=SYNTHQA_UNANSWERABLE.formatted(format_synthqa_unanswerable_sentence),
            target_tokens=_tokens(MIX_M["synthqa_unanswerable"]),
        ),
        DatasetSpec(
            source=SYNTHQA_CONTRASTIVE.formatted(format_synthqa_contrastive_sentence),
            target_tokens=_tokens(MIX_M["synthqa_contrastive"]),
        ),
        DatasetSpec(
            source=synthqa.train.formatted(format_synthqa_contrastive_pair),
            target_tokens=_tokens(MIX_M["synthqa_contrastive_pair"]),
        ),
        DatasetSpec(
            source=teapot_chat.train.formatted(format_teapot_chat_formats),
            target_tokens=_tokens(MIX_M["teapot_chat"]),
        ),
        DatasetSpec(
            source=squad_v2.train.formatted(format_squad_search),
            target_tokens=_tokens(MIX_M["squad_search"]),
        ),
        DatasetSpec(
            source=hotpot.train.formatted(format_hotpot_search),
            target_tokens=_tokens(MIX_M["hotpot_search"]),
        ),
        DatasetSpec(
            source=synthqa.train.formatted(format_synthqa_search),
            target_tokens=_tokens(MIX_M["synthqa_search"]),
        ),
        DatasetSpec(
            source=SMOLTALK_REWRITE.formatted(format_smol_rewrite_user),
            target_tokens=_tokens(MIX_M["rewrite"]),
        ),
        DatasetSpec(
            source=SMOLTALK_SUMMARIZE.formatted(format_smol_summarize_user),
            target_tokens=_tokens(MIX_M["summarize"]),
        ),
        DatasetSpec(source=EXPLORE_REWRITE, target_tokens=_tokens(MIX_M["explore"])),
        DatasetSpec(source=gsm8k.train.formatted(format_gsm8k), target_tokens=_tokens(MIX_M["gsm8k"])),
        DatasetSpec(source=HERMES_FUNCTION_CALLING.formatted(format_hermes), target_tokens=_tokens(MIX_M["hermes"])),
        DatasetSpec(source=smoltalk_apigen_aliased.train, target_tokens=_tokens(MIX_M["apigen"])),
    ]
    total = sum(spec.target_tokens for spec in mix)
    if total != TOKEN_BUDGET:
        mix[3].target_tokens += TOKEN_BUDGET - total
        total = sum(spec.target_tokens for spec in mix)
    if total != TOKEN_BUDGET:
        raise SystemExit(f"mix tokens {total} != budget {TOKEN_BUDGET}")
    if MIX_M["squad_unanswerable"] > DEC26A_UNANSWERABLE["squad_unanswerable"]:
        raise SystemExit("SQuAD unanswerable share is above the Dec 26a mix")
    if MIX_M["synthqa_unanswerable"] > DEC26A_UNANSWERABLE["synthqa_unanswerable"]:
        raise SystemExit("SynthQA unanswerable share is above the Dec 26a mix")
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
    # Each pair share is half answerable and half abstain.
    abstain = (
        MIX_M["squad_unanswerable"]
        + MIX_M["squad_contrastive_pair"] / 2
        + MIX_M["hotpot_contrastive"]
        + MIX_M["synthqa_unanswerable"]
        + MIX_M["synthqa_contrastive"]
        + MIX_M["synthqa_contrastive_pair"] / 2
    )
    share = abstain / qna
    if share > ABSTAIN_QNA_CAP:
        raise SystemExit(f"abstain share {share:.3f} exceeds 9% of QnA")
    print(
        f"QnA share {qna}/150; abstain {abstain}/150 ({share:.1%} of QnA). "
        f"LR {PEAK_LR:.1e}. Contrastive pairs keep the answerable gold in the same passage. "
        "Search-tool rows answer from the returned passage, not from memory."
    )
    return mix


def build_eval() -> list[DatasetSpec]:
    # One SQuAD eval only. A second squad_v2/validation spec overwrites the
    # first in metrics.json because both share the same source key.
    return [
        DatasetSpec(source=fineweb_edu.train, target_tokens=1_000_000),
        DatasetSpec(source=squad_v2.validation.formatted(format_squad_sentence), target_tokens=200_000),
        DatasetSpec(source=hotpot.validation.formatted(format_hotpot_sentence_eval), target_tokens=200_000),
        DatasetSpec(source=synthqa.test.formatted(format_synthqa_sentence_eval), target_tokens=200_000),
        DatasetSpec(source=drop.validation.formatted(format_drop_sentence), target_tokens=200_000),
        DatasetSpec(source=teapot_chat.train.formatted(format_teapot_chat_formats), target_tokens=200_000),
        DatasetSpec(source=ultrachat.test, target_tokens=200_000),
        DatasetSpec(source=SMOLTALK_REWRITE_TEST.formatted(format_smol_rewrite_user), target_tokens=200_000),
        DatasetSpec(source=SMOLTALK_SUMMARIZE_TEST.formatted(format_smol_summarize_user), target_tokens=200_000),
        DatasetSpec(source=gsm8k.test.formatted(format_gsm8k), target_tokens=200_000),
        DatasetSpec(source=smoltalk_apigen_aliased.test, target_tokens=200_000),
    ]


def _metric(flat: dict, *needles: str) -> float | None:
    for key, value in flat.items():
        lowered = key.lower()
        if all(needle in lowered for needle in needles):
            return float(value)
    return None


class RollbackStop(SystemExit):
    """Holdout QnA dropped. Best checkpoint is already saved."""


def _trained_rows(path: str) -> list[dict]:
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return [
        row
        for row in rows
        if "sft_start" not in str(row.get("phase") or row.get("checkpoint") or "")
        and not str(row.get("phase") or "").endswith("_start")
    ]


def _qna_score(metrics: dict) -> float:
    squad_c = _metric(metrics, "squad", "answerable_contains") or 0.0
    squad_f1 = _metric(metrics, "squad", "answerable_f1") or 0.0
    synth = _metric(metrics, "synthqa", "answerable_f1") or 0.0
    hotpot_c = _metric(metrics, "hotpot", "contains") or 0.0
    fr = _metric(metrics, "squad", "false_refusal") or 0.0
    return 0.40 * squad_c + 0.20 * squad_f1 + 0.20 * synth + 0.20 * hotpot_c - 0.25 * fr


def maybe_save_best_qna(trainer, checkpoint_name: str) -> None:
    path = os.path.join(trainer.output_dir, "metrics.jsonl")
    trained = _trained_rows(path)
    if not trained:
        return
    latest = trained[-1].get("metrics") or trained[-1]
    score = _qna_score(latest)
    best_path = os.path.join(trainer.output_dir, "best_qna.json")
    prev = None
    if os.path.isfile(best_path):
        with open(best_path, encoding="utf-8") as handle:
            prev = json.load(handle)
    if prev is not None and score < float(prev.get("score") or -1):
        print(f"best_qna stays {prev.get('checkpoint')} score {prev.get('score'):.4f}")
        return
    payload = {
        "checkpoint": checkpoint_name,
        "score": score,
        "squad_contains": _metric(latest, "squad", "answerable_contains"),
        "squad_f1": _metric(latest, "squad", "answerable_f1"),
        "squad_false_refusal": _metric(latest, "squad", "false_refusal"),
        "synthqa_f1": _metric(latest, "synthqa", "answerable_f1"),
        "hotpot_contains": _metric(latest, "hotpot", "contains"),
    }
    with open(best_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"saved best_qna {checkpoint_name} score {score:.4f}")


def sidecar_probe_squad(trainer, model, tokenizer, checkpoint_name: str) -> None:
    """Score the probe's span-style SQuAD prompt. Does not overwrite official metrics."""
    src = squad_v2.validation.formatted(format_squad)
    result = evaluate_source(
        model,
        tokenizer,
        src,
        device=trainer.device,
        seq_len=trainer.m_cfg.seq_len,
        max_examples=min(100, int(trainer.eval_example_cap)),
        seed=trainer.config.seed,
        holdout_ratio=trainer.config.holdout_ratio,
    )
    metrics = result.get("metrics") or {}
    row = {"checkpoint": checkpoint_name, "metrics": metrics}
    out = os.path.join(trainer.output_dir, "probe_squad.jsonl")
    with open(out, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    print(
        " probe-format SQuAD "
        f"F1 {metrics.get('answerable_f1')} EM {metrics.get('answerable_em')} "
        f"contains {metrics.get('answerable_contains')} "
        f"false_refusal {metrics.get('false_refusal')} "
        f"unans_abstain {metrics.get('unanswerable_abstain')}"
    )


def _start_false_refusal(path: str) -> float | None:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            phase = str(row.get("phase") or row.get("checkpoint") or "")
            if "start" not in phase:
                continue
            metrics = row.get("metrics") or row
            return _metric(metrics, "squad", "false_refusal")
    return None


def rollback_if_regressed(trainer, model, tokenizer, checkpoint_name, step) -> None:
    maybe_save_best_qna(trainer, checkpoint_name)
    try:
        sidecar_probe_squad(trainer, model, tokenizer, checkpoint_name)
    except Exception as exc:  # keep training if the sidecar eval fails
        print(f" probe-format SQuAD sidecar failed: {exc}")
    path = os.path.join(trainer.output_dir, "metrics.jsonl")
    rows = _trained_rows(path)
    if not rows:
        rows = []
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
    if not rows:
        return
    latest = rows[-1].get("metrics") or rows[-1]
    reasons = []
    fr = _metric(latest, "squad", "false_refusal")
    trained = "start" not in str(checkpoint_name)
    if trained and fr is not None and fr > FALSE_REFUSAL_STOP:
        reasons.append(f"squad false_refusal {fr:.4f} above {FALSE_REFUSAL_STOP:.2f}")
    # The 5M eval is the phase-end hook. Unanswerable abstain still 0 with a
    # rising false-refusal means the pairs did not teach abstain and already
    # cost answerable refusals.
    final = str(checkpoint_name) in {"sft", "sft_end"} or str(checkpoint_name).endswith("_end")
    if final:
        unans = _metric(latest, "squad", "unanswerable_abstain")
        start_fr = _start_false_refusal(path)
        if unans is not None and unans == 0.0 and fr is not None and start_fr is not None and fr > start_fr:
            reasons.append(
                f"squad unanswerable abstain still 0 at 5M and false_refusal rose {start_fr:.4f} -> {fr:.4f}"
            )
    # Correct sentence answers are graded on CPU after the eval. A count below
    # 70 stops the service from outside this hook.
    if not reasons:
        print(f"Holdout check passed at {checkpoint_name}.")
        return
    best = os.path.join(trainer.output_dir, "checkpoints", "best")
    print("ROLLBACK STOP: " + "; ".join(reasons))
    print(f"Keeping best checkpoint at {best}")
    raise RollbackStop(2)


def build_config() -> TrainingConfig:
    mix = build_mix()
    hooks = [set_reasoning_effort_777m_r1, freeze_embedder_777m]
    phase = TrainingPhase(
        name="sft",
        token_budget=TOKEN_BUDGET,
        datasets=mix,
        eval_datasets=build_eval(),
        lr=PEAK_LR,
        compile=False,
        checkpoint=CheckpointRule(every_tokens=EVAL_EVERY, every_percent=100.0),
        before_batch=hooks,
        on_checkpoint=[rollback_if_regressed],
        on_complete=[rollback_if_regressed],
        task_eval=True,
        eval_during=True,
        save=True,
        reset_step=True,
    )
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
        phases=[phase],
        tokenizer="HuggingFaceTB/SmolLM2-135M",
        chat_format="smollm",
        init_from=INIT_FROM,
        batch_size=4,
        grad_accum=32,
        weight_decay=0.1,
        sft_lr=PEAK_LR,
        sft_datasets=mix,
        output_dir=OUTPUT_DIR,
    )
    config.sft_datasets = list(mix)
    config.sft_lr = PEAK_LR
    config.output_dir = OUTPUT_DIR
    config.init_from = INIT_FROM
    return config


def main():
    if not os.path.isfile(os.path.join(INIT_FROM, "config.json")):
        raise SystemExit(f"start checkpoint missing: {INIT_FROM}")
    if "pretrain_end" in os.path.abspath(INIT_FROM) or "pretrain_sft" in os.path.abspath(INIT_FROM):
        raise SystemExit("refusing to start from a pretrain checkpoint")
    if "2191bc" in os.path.abspath(INIT_FROM):
        raise SystemExit("refusing to start from 2191bc")
    if os.path.abspath(INIT_FROM) != PROTECTED_INIT:
        raise SystemExit("init checkpoint path changed")
    if os.path.abspath(OUTPUT_DIR).startswith(os.path.abspath(LIVE_OUTPUT_DIR)):
        raise SystemExit("run directory must stay outside the pretrain run")
    if "teapot-777m-sft-dec25b" in os.path.abspath(OUTPUT_DIR):
        raise SystemExit("refusing to write into the stopped dec25b run")
    if "teapot-777m-sft-dec26a" in os.path.abspath(OUTPUT_DIR):
        raise SystemExit("refusing to write into the stopped dec26a run")
    if "teapot-777m-sft-dec24" in os.path.abspath(OUTPUT_DIR):
        raise SystemExit("refusing to write into the stopped dec24 run")
    if os.path.abspath(OUTPUT_DIR).rstrip("/").endswith("teapot-777m-sft-dec25"):
        raise SystemExit("refusing to write into the stopped dec25 run")
    print(
        f"777M dedicated SFT from {INIT_FROM}. r=1. MiniLM frozen. "
        f"LR {PEAK_LR:.1e}. {TOKEN_BUDGET // 1_000_000}M tokens, "
        f"eval every {EVAL_EVERY / 1_000_000:.1f}M. Output {OUTPUT_DIR}."
    )
    for name, share in MIX_M.items():
        print(f"  {name}: {share}/150")
    config = build_config()
    disk = os.statvfs(".")
    free = disk.f_bavail * disk.f_frsize
    if free < MIN_FREE_BYTES:
        raise SystemExit(f"refusing to start: {free} bytes free, need {MIN_FREE_BYTES}")
    trainer = TeapotTrainer(config=config)
    trainer.eval_example_cap = 200
    trainer.lm_eval_batches = 64
    # Resume files are about 8.5G and the trainer writes a second copy during
    # each eval. That rewrite does not fit beside the eval checkpoints.
    _train_phase = trainer._train_phase

    def _train_phase_without_resume(*args, **kwargs):
        kwargs["persist_resume"] = False
        return _train_phase(*args, **kwargs)

    trainer._train_phase = _train_phase_without_resume
    resume_dir = os.path.join(OUTPUT_DIR, "checkpoints", "resume", "trainer_state.json")
    fresh = not os.path.isfile(resume_dir)
    if fresh:
        trainer.train(fresh=True, init_from=INIT_FROM)
    else:
        print(f"Resuming dedicated SFT from {resume_dir}")
        trainer.train(fresh=False)


if __name__ == "__main__":
    main()
