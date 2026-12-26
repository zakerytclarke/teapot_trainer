"""Dedicated 777M SFT retune after the Dec 25 50M SQuAD rollback.

Starts from the 28.63B base, not pretrain_sft, not dec24, and not the stopped
dec25 25M/50M checkpoints. Architecture and frozen MiniLM stay as saved. r=1
only. New run directory.

One mix change versus dec25: SQuAD unanswerable 4M -> 1M, SQuAD contrastive
2M -> 0, and those 5M tokens go to SQuAD answerable 30M -> 35M. The 50M
failure was SQuAD false-refusal 0.74 with contains 0.14, while SynthQA
false-refusal stayed 0.038.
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

INIT_FROM = os.path.join(LIVE_OUTPUT_DIR, "checkpoints", "pretrain_end")
OUTPUT_DIR = "./runs/teapot-777m-sft-dec25b"
TOKEN_BUDGET = 150_000_000
EVAL_EVERY = 25_000_000
PEAK_LR = 3.0e-4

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


def build_mix() -> list[DatasetSpec]:
    """150M QnA-first mix. Abstain stays under 25% of in-context QnA tokens."""
    mix = [
        DatasetSpec(source=ultrachat.train, target_tokens=16_000_000),
        DatasetSpec(source=smoltalk_openhermes.train, target_tokens=6_000_000),
        DatasetSpec(source=fineweb_edu.train, target_tokens=4_000_000),
        DatasetSpec(
            source=SQUAD_V2_ANSWERABLE.formatted(format_squad_answerable_sentence),
            target_tokens=35_000_000,
        ),
        DatasetSpec(
            source=SQUAD_V2_UNANSWERABLE.formatted(format_squad_unanswerable_sentence),
            target_tokens=1_000_000,
        ),
        DatasetSpec(
            source=hotpot.train.formatted(format_hotpot_sentence),
            target_tokens=14_000_000,
        ),
        DatasetSpec(
            source=HOTPOT_CONTRASTIVE.formatted(format_hotpot_contrastive_sentence),
            target_tokens=2_000_000,
        ),
        DatasetSpec(
            source=drop.train.formatted(format_drop_sentence),
            target_tokens=10_000_000,
        ),
        DatasetSpec(
            source=SYNTHQA_ANSWERABLE.formatted(format_synthqa_answerable_sentence),
            target_tokens=11_000_000,
        ),
        DatasetSpec(
            source=SYNTHQA_UNANSWERABLE.formatted(format_synthqa_unanswerable_sentence),
            target_tokens=2_000_000,
        ),
        DatasetSpec(
            source=SYNTHQA_CONTRASTIVE.formatted(format_synthqa_contrastive_sentence),
            target_tokens=1_000_000,
        ),
        DatasetSpec(
            source=teapot_chat.train.formatted(format_teapot_chat_formats),
            target_tokens=12_000_000,
        ),
        DatasetSpec(
            source=squad_v2.train.formatted(format_squad_search),
            target_tokens=6_000_000,
        ),
        DatasetSpec(
            source=hotpot.train.formatted(format_hotpot_search),
            target_tokens=3_000_000,
        ),
        DatasetSpec(
            source=synthqa.train.formatted(format_synthqa_search),
            target_tokens=3_000_000,
        ),
        DatasetSpec(
            source=SMOLTALK_REWRITE.formatted(format_smol_rewrite_user),
            target_tokens=3_000_000,
        ),
        DatasetSpec(
            source=SMOLTALK_SUMMARIZE.formatted(format_smol_summarize_user),
            target_tokens=3_000_000,
        ),
        DatasetSpec(source=EXPLORE_REWRITE, target_tokens=2_000_000),
        DatasetSpec(source=gsm8k.train.formatted(format_gsm8k), target_tokens=6_000_000),
        DatasetSpec(source=HERMES_FUNCTION_CALLING.formatted(format_hermes), target_tokens=4_000_000),
        DatasetSpec(source=smoltalk_apigen_aliased.train, target_tokens=6_000_000),
    ]
    total = sum(spec.target_tokens for spec in mix)
    if total != TOKEN_BUDGET:
        raise SystemExit(f"mix tokens {total} != budget {TOKEN_BUDGET}")
    qna = 35 + 1 + 14 + 2 + 10 + 11 + 2 + 1 + 12
    abstain = 1 + 2 + 2 + 1
    share = abstain / qna
    if share > 0.25:
        raise SystemExit(f"abstain share {share:.3f} exceeds 25% of QnA")
    print(
        f"QnA tokens {qna}M; abstain {abstain}M ({share:.1%} of QnA). "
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


def rollback_if_regressed(trainer, model, tokenizer, checkpoint_name, step) -> None:
    maybe_save_best_qna(trainer, checkpoint_name)
    try:
        sidecar_probe_squad(trainer, model, tokenizer, checkpoint_name)
    except Exception as exc:  # keep training if the sidecar eval fails
        print(f" probe-format SQuAD sidecar failed: {exc}")
    path = os.path.join(trainer.output_dir, "metrics.jsonl")
    trained = _trained_rows(path)
    if len(trained) < 2:
        return
    prev = trained[-2].get("metrics") or trained[-2]
    latest = trained[-1].get("metrics") or trained[-1]
    checks = [
        ("squad contains", _metric(prev, "squad", "answerable_contains"), _metric(latest, "squad", "answerable_contains"), "drop", 0.04),
        ("squad F1", _metric(prev, "squad", "answerable_f1"), _metric(latest, "squad", "answerable_f1"), "drop", 0.06),
        ("hotpot contains", _metric(prev, "hotpot", "contains"), _metric(latest, "hotpot", "contains"), "drop", 0.05),
        ("synthqa F1", _metric(prev, "synthqa", "answerable_f1"), _metric(latest, "synthqa", "answerable_f1"), "drop", 0.04),
        ("drop F1", _metric(prev, "drop", "/f1"), _metric(latest, "drop", "/f1"), "drop", 0.05),
        ("squad false_refusal", _metric(prev, "squad", "false_refusal"), _metric(latest, "squad", "false_refusal"), "rise", 0.08),
        ("mean eval loss", prev.get("loss"), latest.get("loss"), "rise", 0.03),
    ]
    reasons = []
    for name, before, after, kind, margin in checks:
        if before is None or after is None:
            continue
        before = float(before)
        after = float(after)
        if kind == "drop" and after < before - margin:
            reasons.append(f"{name} {before:.4f} -> {after:.4f}")
        if kind == "rise" and after > before + margin:
            reasons.append(f"{name} {before:.4f} -> {after:.4f}")
    tokens = 0
    state_path = os.path.join(trainer.output_dir, "checkpoints", "resume", "trainer_state.json")
    if os.path.isfile(state_path):
        with open(state_path, encoding="utf-8") as handle:
            tokens = int(json.load(handle).get("tokens") or 0)
    fr = _metric(latest, "squad", "false_refusal")
    if tokens >= 50_000_000 and fr is not None and fr > 0.25:
        reasons.append(f"squad false_refusal {fr:.4f} above 0.25 after 50M")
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
    if "pretrain_sft" in os.path.abspath(INIT_FROM):
        raise SystemExit("refusing to start from pretrain_sft")
    if os.path.abspath(OUTPUT_DIR).startswith(os.path.abspath(LIVE_OUTPUT_DIR)):
        raise SystemExit("run directory must stay outside the pretrain run")
    if "teapot-777m-sft-dec24" in os.path.abspath(OUTPUT_DIR):
        raise SystemExit("refusing to write into the stopped dec24 run")
    if os.path.abspath(OUTPUT_DIR).rstrip("/").endswith("teapot-777m-sft-dec25"):
        raise SystemExit("refusing to write into the stopped dec25 run")
    print(
        f"777M dedicated SFT from {INIT_FROM}. r=1. MiniLM frozen. "
        f"{TOKEN_BUDGET // 1_000_000}M tokens, eval every {EVAL_EVERY // 1_000_000}M. "
        f"Output {OUTPUT_DIR}."
    )
    for name, tokens in (
        ("ultrachat + openhermes", 22),
        ("fineweb replay", 4),
        ("in-context QnA", 88),
        ("search-tool QnA", 12),
        ("rewrite/summarize/explore", 8),
        ("calculator + function calling", 16),
    ):
        print(f"  {name}: {tokens}M")
    config = build_config()
    trainer = TeapotTrainer(config=config)
    trainer.eval_example_cap = 200
    trainer.lm_eval_batches = 64
    trainer.resume_every_tokens = 12_500_000
    resume_dir = os.path.join(OUTPUT_DIR, "checkpoints", "resume", "trainer_state.json")
    fresh = not os.path.isfile(resume_dir)
    if fresh:
        trainer.train(fresh=True, init_from=INIT_FROM)
    else:
        print(f"Resuming dedicated SFT from {resume_dir}")
        trainer.train(fresh=False)


if __name__ == "__main__":
    main()
