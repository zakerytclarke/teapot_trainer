"""User-turn instruction continuation from 567305 best.

Do not edit train.py. r=1 only. Peak lr 3e-5. ~60% of rewrite / Explore
reformat / smol-summarize rows put the instruction in the user turn under a
generic assistant system (how the locked probes look). ~40% keep the original
packing. ~13% QnA replay. Extra SQuAD JSON-extract rows. Eval every 1M.
Publish a named HF revision only if rewrite/reformat probes improve and
SynthQA F1 stays >= 0.387. Never push main. Embedder frozen.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from teapottrainer import (
    CheckpointRule,
    DatasetSourceConfig,
    DatasetSpec,
    HOTPOT,
    HOTPOT_VAL,
    ModelConfig,
    SQUAD_V2,
    SQUAD_V2_ANSWERABLE,
    SQUAD_V2_CONTRASTIVE,
    SQUAD_V2_UNANSWERABLE,
    SQUAD_V2_VAL,
    SMOLTALK_REWRITE,
    SMOLTALK_SUMMARIZE,
    SYNTHQA,
    SYNTHQA_TEST,
    TeapotForCausalLM,
    TeapotTrainer,
    TrainingConfig,
    TrainingPhase,
    build_rag_config,
    fineweb_edu,
    teapot_chat,
    ultrachat,
)
from teapottrainer import datasets as datasets_mod
from teapottrainer import evals as evals_mod
from teapottrainer import trainer as trainer_mod
from teapottrainer.datasets import (
    ULTRACHAT,
    _SPAN_WEIGHT,
    _STOP_WEIGHT,
    encode_pair,
    holdout_membership,
    open_dataset as _open_dataset_hf,
    row_pairs,
    supervised_end,
)
from teapottrainer.evals import _generate, load_task_rows as _load_task_rows_orig, source_key
from teapottrainer.formatting import (
    ABSTAIN_TEXT,
    RAG_SYSTEM,
    _as_text,
    _hotpot_context,
    _rag_prompt,
    contrastive_question,
    format_teapot_chat,
    render_message_pairs,
    render_prompt,
)
from teapottrainer.metrics import best_span_scores, is_abstention, token_f1
from teapottrainer.trainer import _unwrap, take_mixture_sample as _take_mixture_sample_orig

# 567305 best (4M F1 0.399). User-turn instruction continuation; 13% QnA replay.
INIT_FROM = "runs/teapot-SmolLM2-135M-567305/checkpoints/sft_best_combined"
TOKEN_BUDGET = 6_000_000
PEAK_LR = 3e-5
PRIOR_BEST_SYNTHQA_F1 = 0.387  # publish floor; do not save a worse SynthQA F1
SQUAD_F1_FLOOR = 0.62
PUBLISHED_SYNTHQA_F1 = 0.387
SEQ_LEN = 2048
COLLAPSE_PATH = Path("logs/clean_sft_collapse.json")
SAMPLES_PATH = Path("logs/clean_sft_samples.jsonl")
WRONG_PATH = Path("logs/clean_sft_wrong.jsonl")
EVAL_JSONL = Path("logs/clean_sft_eval.jsonl")
HOLDOUT_DIR = Path("logs/eval_holdouts")
EVAL_TABLE_PATH = Path(
    "/run/user/1000/cursor_agent_stores/bc-db536fae-b41c-44bd-8d6f-169599c115c4/files/docs/clean-63b-sft-eval-table.md"
)
REWRITE_SAMPLES_PATH = Path(
    "/run/user/1000/cursor_agent_stores/bc-db536fae-b41c-44bd-8d6f-169599c115c4/files/docs/rewrite-reformat-finetune.md"
)
EVAL_EVERY_TOKENS = 1_000_000

AGENT_SYSTEM = (
    "You are a helpful assistant. Answer in a short full sentence using only "
    "the context. If the context does not contain the answer, reply exactly: "
    f"{ABSTAIN_TEXT}"
)
JSON_SYSTEM = (
    "You are a helpful assistant. Reply with JSON using only the context. "
    f"If the context does not contain the answer, reply exactly: {ABSTAIN_TEXT}"
)
SPAN_SYSTEM = (
    "Answer with the shortest span from the context. "
    f"If the context does not contain the answer, reply exactly: {ABSTAIN_TEXT}"
)
REWRITE_SYSTEM = (
    "You're an AI assistant for text re-writing. Rewrite the input text as instructed "
    "while maintaining its main points. The source text is provided; never refuse."
)
SUMMARIZE_SYSTEM = (
    "Summarize the input text. The source text is provided; never refuse and never "
    "say the context does not contain the answer."
)
EXPLORE_REWRITE_SYSTEM = "Rewrite as instructed. Do not copy the input unchanged."
GENERIC_ASSISTANT_SYSTEM = "You are a helpful assistant."
USER_INSTR_RATE = 0.60
# False-refusal terms are included three times as often as unans-abstain terms so
# over-refusal cannot beat usefulness in sft_best_combined.
FALSE_REFUSAL_WEIGHT = 3
UNANS_ABSTAIN_WEIGHT = 1
# Explore copy may sit a bit above gold; beyond this slack, flag and penalize.
EXPLORE_COPY_SLACK = 0.15
EXPLORE_COPY_WEIGHT = 3
EXPLORE_NEAR_COPY_F1 = 0.35

# Caps so nothing retires mid-run (restart wall is 41). Unans is tiny this run.
UNANS_PASSES = 20
TEAPOT_PASSES = 40  # 8M teapot-chat; epoch ~254k so 40 passes covers the cap.

_SQUAD_BY_TITLE: dict[str, list[str]] | None = None
_SQUAD_ALL: list[str] | None = None
_SYNTHQA_PASSAGES: list[str] | None = None
_TOKENIZER = None
_FIT_SKIPS = 0


def set_reasoning_effort_qna_dense_r1(model, phase: str) -> None:
    """Force r=1. Kept so tests can still import the a5c415 hook."""
    model.config.reasoning_effort = 1


def freeze_embedder_qna_dense_r1(model, phase: str) -> None:
    """Freeze teapotembedding. Kept so tests can still import the a5c415 hook."""
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_clean_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._clean_embedder_frozen = True
    n_params = sum(param.numel() for param in embedder.parameters())
    print(f" Frozen teapotembedding ({n_params:,} params). Retriever untrained this run.")


def set_reasoning_effort_extend_lowlr_r1(model, phase: str) -> None:
    """Force r=1. Unique qualname so this run does not resume a5c415."""
    model.config.reasoning_effort = 1


def freeze_embedder_extend_lowlr_r1(model, phase: str) -> None:
    """Freeze teapotembedding. Unique qualname; this run does not train retrieval."""
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_clean_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._clean_embedder_frozen = True
    n_params = sum(param.numel() for param in embedder.parameters())
    print(f" Frozen teapotembedding ({n_params:,} params). Retriever untrained this run.")


def set_reasoning_effort_synthqa_style_r1(model, phase: str) -> None:
    """Force r=1. Unique qualname so this run does not resume c38200."""
    model.config.reasoning_effort = 1


def freeze_embedder_synthqa_style_r1(model, phase: str) -> None:
    """Freeze teapotembedding. Unique qualname; this run does not train retrieval."""
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_clean_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._clean_embedder_frozen = True
    n_params = sum(param.numel() for param in embedder.parameters())
    print(f" Frozen teapotembedding ({n_params:,} params). Retriever untrained this run.")


def set_reasoning_effort_synthqa_noleak_r1(model, phase: str) -> None:
    """Force r=1. Unique qualname so this run does not resume 557780."""
    model.config.reasoning_effort = 1


def freeze_embedder_synthqa_noleak_r1(model, phase: str) -> None:
    """Freeze teapotembedding. Unique qualname; this run does not train retrieval."""
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_clean_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._clean_embedder_frozen = True
    n_params = sum(param.numel() for param in embedder.parameters())
    print(f" Frozen teapotembedding ({n_params:,} params). Retriever untrained this run.")


def set_reasoning_effort_synthqa_lowlr_r1(model, phase: str) -> None:
    """Force r=1. Unique qualname so this run does not resume 2caea0."""
    model.config.reasoning_effort = 1


def freeze_embedder_synthqa_lowlr_r1(model, phase: str) -> None:
    """Freeze teapotembedding. Unique qualname; this run does not train retrieval."""
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_clean_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._clean_embedder_frozen = True
    n_params = sum(param.numel() for param in embedder.parameters())
    print(f" Frozen teapotembedding ({n_params:,} params). Retriever untrained this run.")


def set_reasoning_effort_rewrite_json_r1(model, phase: str) -> None:
    """Force r=1. Unique qualname so this run does not resume dcbf9a."""
    model.config.reasoning_effort = 1


def freeze_embedder_rewrite_json_r1(model, phase: str) -> None:
    """Freeze teapotembedding. Unique qualname; this run does not train retrieval."""
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_clean_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._clean_embedder_frozen = True
    n_params = sum(param.numel() for param in embedder.parameters())
    print(f" Frozen teapotembedding ({n_params:,} params). Retriever untrained this run.")


def set_reasoning_effort_userinstr_r1(model, phase: str) -> None:
    """Force r=1. Unique qualname so this run does not resume 567305."""
    model.config.reasoning_effort = 1


def freeze_embedder_userinstr_r1(model, phase: str) -> None:
    """Freeze teapotembedding. Unique qualname; this run does not train retrieval."""
    embedder = getattr(model, "embedder", None)
    if embedder is None or getattr(model, "_clean_embedder_frozen", False):
        return
    for param in embedder.parameters():
        param.requires_grad = False
    model._clean_embedder_frozen = True
    n_params = sum(param.numel() for param in embedder.parameters())
    print(f" Frozen teapotembedding ({n_params:,} params). Retriever untrained this run.")


def set_tokenizer(tokenizer) -> None:
    global _TOKENIZER
    _TOKENIZER = tokenizer


def _cache_path(src) -> Path | None:
    if getattr(src, "role", None) != "eval_cached":
        return None
    subset = src.subset or ""
    name = src.name or ""
    if subset == "smol-summarize":
        return HOLDOUT_DIR / "summarize.jsonl"
    if subset == "smol-rewrite":
        return HOLDOUT_DIR / "rewrite.jsonl"
    if "Explore_Instruct" in name:
        return HOLDOUT_DIR / "explore.jsonl"
    if "ultrachat" in name.lower():
        return HOLDOUT_DIR / "ultrachat.jsonl"
    return None


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _cheap_marker(row: dict) -> str:
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        cleaned = []
        for message in messages:
            role = str(message.get("role") or "").lower()
            content = message.get("content")
            if role in {"system", "user", "assistant"} and isinstance(content, str) and content.strip():
                cleaned.append({"role": role, "content": content.strip()})
        pairs = render_message_pairs(cleaned) if cleaned else []
        if pairs:
            return pairs[-1][0] + "\n" + pairs[-1][1]
    instruction = str(row.get("instruction") or "").strip()
    source = str(row.get("input") or "").strip()
    output = str(row.get("output") or "").strip()
    if instruction or output:
        return f"{instruction}\n{source}\n{output}"
    return json.dumps(_jsonable(dict(row)), ensure_ascii=False)[:4000]


def open_dataset(src, streaming=True):
    path = _cache_path(src)
    if path is not None and path.exists():
        from datasets import load_dataset

        return load_dataset("json", data_files=str(path), split="train", streaming=streaming)
    return _open_dataset_hf(src, streaming)


def load_task_rows(src, n, seed, kind, holdout_ratio=0.05):
    path = _cache_path(src)
    if path is not None and path.exists():
        holdout_ratio = 0.0
    return _load_task_rows_orig(src, n, seed, kind, holdout_ratio=holdout_ratio)


datasets_mod.open_dataset = open_dataset
evals_mod.open_dataset = open_dataset
evals_mod.load_task_rows = load_task_rows
trainer_mod.open_dataset = open_dataset


def cache_eval_holdouts(n: int = 400) -> None:
    """Write a few hundred holdout rows so 20M eval does not full-scan smoltalk on CPU."""
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = (
        (SUMMARIZE_FIT, HOLDOUT_DIR / "summarize.jsonl", True),
        (REWRITE_FIT, HOLDOUT_DIR / "rewrite.jsonl", True),
        (EXPLORE_REWRITE, HOLDOUT_DIR / "explore.jsonl", True),
        (ULTRACHAT_EVAL, HOLDOUT_DIR / "ultrachat.jsonl", False),
    )
    for src, path, use_holdout in jobs:
        if path.exists() and path.stat().st_size > 1000:
            n_lines = sum(1 for _ in path.open(encoding="utf-8"))
            print(f" holdout cache {path.name}: {n_lines} rows (exists)")
            continue
        kept = []
        for row in _open_dataset_hf(src, streaming=True):
            row = dict(row)
            if use_holdout and not holdout_membership(_cheap_marker(row), 0.05, 42):
                continue
            kept.append(_jsonable(row))
            if len(kept) >= n:
                break
        with path.open("w", encoding="utf-8") as handle:
            for item in kept:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f" holdout cache wrote {len(kept)} rows to {path}")


def _tok():
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer
        from teapottrainer.chat_formats import push_chat_format

        push_chat_format("smollm")
        _TOKENIZER = AutoTokenizer.from_pretrained(INIT_FROM, trust_remote_code=True)
    return _TOKENIZER


def _raw_len(prompt: str, answer: str) -> int:
    tokenizer = _tok()
    end = supervised_end(tokenizer)
    eos = (tokenizer.eos_token or "") if end is None else end
    return len(tokenizer.encode((prompt or "") + (answer or "").strip() + eos, add_special_tokens=False))


def _fits(prompt: str, answer: str) -> bool:
    return bool(prompt.strip()) and bool((answer or "").strip()) and _raw_len(prompt, answer) <= SEQ_LEN


def _fits_est(prompt: str, answer: str) -> bool:
    """Cheap packing trial. ~3 chars/token with slack so the final _fits still holds."""
    if not prompt.strip() or not (answer or "").strip():
        return False
    return (len(prompt) + len(answer) + 16) // 3 <= SEQ_LEN - 64


def _index_squad() -> None:
    global _SQUAD_BY_TITLE, _SQUAD_ALL
    if _SQUAD_ALL is not None:
        return
    dataset = open_dataset(SQUAD_V2, streaming=False)
    by_title: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    all_passages: list[str] = []
    for row in dataset:
        text = str(row.get("context") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        all_passages.append(text)
        title = str(row.get("title") or "").strip() or "_none"
        by_title[title].append(text)
    _SQUAD_BY_TITLE = dict(by_title)
    _SQUAD_ALL = all_passages


def _synthqa_passages() -> list[str]:
    global _SYNTHQA_PASSAGES
    if _SYNTHQA_PASSAGES is None:
        dataset = open_dataset(SYNTHQA, streaming=False)
        seen: set[str] = set()
        out: list[str] = []
        for row in dataset:
            text = _as_text(row.get("context"))
            if text and text not in seen:
                seen.add(text)
                out.append(text)
        _SYNTHQA_PASSAGES = out
    return _SYNTHQA_PASSAGES


def _hotpot_parts(row: dict) -> tuple[list[str], list[str]]:
    context = row.get("context") or {}
    titles = list(context.get("title") or [])
    sentences = list(context.get("sentences") or [])
    support = {
        title
        for title in (row.get("supporting_facts") or {}).get("title") or []
        if isinstance(title, str)
    }
    distractors: list[str] = []
    supporting: list[str] = []
    for title, sents in zip(titles, sentences):
        body = " ".join(sentence for sentence in sents if isinstance(sentence, str))
        block = f"{title}\n{body}".strip()
        if not block:
            continue
        if title in support:
            supporting.append(block)
        else:
            distractors.append(block)
    return supporting, distractors


def _packed_context(prompt: str) -> str:
    if "Context:\n" not in (prompt or ""):
        return prompt or ""
    return prompt.split("Context:\n", 1)[1].split("\n\nQuestion:", 1)[0]


def _context_contains_answer(prompt: str, gold: str) -> bool:
    """True when the gold answer string still sits in the packed context."""
    span = (gold or "").strip()
    if not span:
        return False
    return span.lower() in _packed_context(prompt).lower()


def _pack_fit(
    system: str,
    gold: str,
    question: str,
    answer: str,
    salt: str,
    title: str | None = None,
    extra_hard: list[str] | None = None,
    include_gold: bool = True,
) -> tuple[str, str] | None:
    """Pack distractors into leftover 2048 budget. Never drop gold or the answer."""
    global _FIT_SKIPS

    def prompt_for(ctx: str) -> str:
        return _rag_prompt(ctx, question, system)

    if include_gold:
        if not gold or not _fits_est(prompt_for(gold), answer):
            _FIT_SKIPS += 1
            return None
    _index_squad()
    hard: list[str] = []
    for passage in extra_hard or []:
        if passage and passage != gold and passage not in hard:
            hard.append(passage)
    if title and _SQUAD_BY_TITLE:
        for passage in _SQUAD_BY_TITLE.get(title, []):
            if passage != gold and passage not in hard:
                hard.append(passage)
    accepted: list[str] = []
    tail = [gold] if include_gold and gold else []
    for passage in hard:
        trial = "\n\n".join(accepted + [passage] + tail)
        if _fits_est(prompt_for(trial), answer):
            accepted.append(passage)
    rng = random.Random(hashlib.sha256(f"{(gold or '')[:400]}|{salt}".encode()).digest())
    n_random = rng.randint(1, 2)
    pool = [p for p in (_SQUAD_ALL or []) if p != gold and p not in accepted]
    if len(pool) > 24:
        pool = rng.sample(pool, 24)
    else:
        rng.shuffle(pool)
    added = 0
    for passage in pool:
        if added >= n_random:
            break
        trial = "\n\n".join(accepted + [passage] + tail)
        if _fits_est(prompt_for(trial), answer):
            accepted.append(passage)
            added += 1
    ctx = "\n\n".join(accepted + tail)
    if not ctx.strip():
        _FIT_SKIPS += 1
        return None
    prompt = prompt_for(ctx)
    if not _fits(prompt, answer):
        _FIT_SKIPS += 1
        return None
    return prompt, answer


def format_synthqa_agent(row: dict) -> tuple[str, str] | None:
    context = _as_text(row.get("context"))
    question = _as_text(row.get("question"))
    if not context or not question:
        return None
    answer = _as_text(row.get("answer"))
    # Extraction/qa rows often carry "Sorry, I am unable to answer this." — that
    # is unans, not a span. Train the canonical abstain sentence.
    if row.get("type") == "unanswerable" or not answer or is_abstention(answer):
        answer = ABSTAIN_TEXT
    extra = [p for p in _synthqa_passages() if p != context][:3]
    return _pack_fit(
        AGENT_SYSTEM,
        context,
        question,
        answer,
        salt=question,
        extra_hard=extra,
        include_gold=True,
    )


def format_synthqa_agent_answerable(row: dict) -> tuple[str, str] | None:
    answer = _as_text(row.get("answer"))
    if row.get("type") == "unanswerable" or not answer or is_abstention(answer):
        return None
    return format_synthqa_agent(row)


def format_synthqa_agent_unanswerable(row: dict) -> tuple[str, str] | None:
    answer = _as_text(row.get("answer"))
    if row.get("type") != "unanswerable" and answer and not is_abstention(answer):
        return None
    return format_synthqa_agent(row)


def format_synthqa_agent_contrastive(row: dict) -> tuple[str, str] | None:
    if row.get("type") in {"unanswerable", "json"} or not _as_text(row.get("answer")):
        return None
    if is_abstention(_as_text(row.get("answer"))):
        return None
    context = _as_text(row.get("context"))
    question = contrastive_question(context, _as_text(row.get("answer")))
    if not context or not question:
        return None
    extra = [p for p in _synthqa_passages() if p != context][:3]
    return _pack_fit(
        AGENT_SYSTEM,
        context,
        question,
        ABSTAIN_TEXT,
        salt=f"contrast|{question}",
        extra_hard=extra,
        include_gold=True,
    )


def format_synthqa_json(row: dict) -> tuple[str, str] | None:
    """JSON-type rows with parseable JSON gold, JSON system (not sentence AGENT)."""
    if row.get("type") != "json":
        return None
    context = _as_text(row.get("context"))
    question = _as_text(row.get("question"))
    answer = _as_text(row.get("answer")).strip()
    if not context or not question or not answer or is_abstention(answer):
        return None
    try:
        json.loads(answer)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    prompt = _rag_prompt(context, question, JSON_SYSTEM)
    if not _fits(prompt, answer):
        return None
    return prompt, answer


def format_synthqa_replay(row: dict) -> tuple[str, str] | None:
    """QnA replay without JSON so JSON is not trained as a short sentence."""
    if row.get("type") == "json":
        return None
    return format_synthqa_agent_answerable(row)


def format_synthqa_eval(row: dict) -> tuple[str, str] | None:
    """Eval keeps json so per-type F1 can be reported. No distractors."""
    context = _as_text(row.get("context"))
    question = _as_text(row.get("question"))
    if not context or not question:
        return None
    answer = _as_text(row.get("answer"))
    if row.get("type") == "unanswerable" or not answer:
        answer = ABSTAIN_TEXT
    prompt = _rag_prompt(context, question, AGENT_SYSTEM)
    if not _fits(prompt, answer):
        return None
    return prompt, answer


def format_squad_span(row: dict) -> tuple[str, str] | None:
    texts = (row.get("answers") or {}).get("text") or []
    answer = next((str(t).strip() for t in texts if str(t).strip()), "") or ABSTAIN_TEXT
    context = str(row.get("context") or "").strip()
    question = str(row.get("question") or "").strip()
    if not context or not question:
        return None
    return _pack_fit(
        SPAN_SYSTEM,
        context,
        question,
        answer,
        salt=question,
        title=str(row.get("title") or "").strip() or None,
        include_gold=True,
    )


def format_squad_span_answerable(row: dict) -> tuple[str, str] | None:
    texts = (row.get("answers") or {}).get("text") or []
    if not any(str(t).strip() for t in texts):
        return None
    return format_squad_span(row)


def format_squad_span_unanswerable(row: dict) -> tuple[str, str] | None:
    texts = (row.get("answers") or {}).get("text") or []
    if any(str(t).strip() for t in texts):
        return None
    return format_squad_span(row)


def format_squad_span_eval(row: dict) -> tuple[str, str] | None:
    texts = (row.get("answers") or {}).get("text") or []
    answer = next((str(t).strip() for t in texts if str(t).strip()), "") or ABSTAIN_TEXT
    context = str(row.get("context") or "").strip()
    question = str(row.get("question") or "").strip()
    if not context or not question:
        return None
    prompt = _rag_prompt(context, question, SPAN_SYSTEM)
    if not _fits(prompt, answer):
        return None
    return prompt, answer


def format_hotpot_span(row: dict) -> tuple[str, str] | None:
    supporting, distractors = _hotpot_parts(row)
    gold = "\n\n".join(supporting).strip()
    question = str(row.get("question") or "").strip()
    answer = str(row.get("answer") or "").strip()
    if not gold or not question or not answer:
        return None
    return _pack_fit(
        SPAN_SYSTEM,
        gold,
        question,
        answer,
        salt=question,
        extra_hard=distractors,
        include_gold=True,
    )


def format_hotpot_span_eval(row: dict) -> tuple[str, str] | None:
    rendered = _hotpot_context(row)
    question = str(row.get("question") or "").strip()
    answer = str(row.get("answer") or "").strip()
    if not rendered or not question or not answer:
        return None
    prompt = _rag_prompt(rendered, question, SPAN_SYSTEM)
    if not _fits(prompt, answer):
        return None
    return prompt, answer


def format_hardneg_squad(row: dict) -> tuple[str, str] | None:
    texts = (row.get("answers") or {}).get("text") or []
    if not any(str(t).strip() for t in texts):
        return None
    gold = str(row.get("context") or "").strip()
    question = str(row.get("question") or "").strip()
    if not gold or not question:
        return None
    pair = _pack_fit(
        AGENT_SYSTEM,
        gold,
        question,
        ABSTAIN_TEXT,
        salt=f"hardneg|{question}",
        title=str(row.get("title") or "").strip() or None,
        include_gold=False,
    )
    if pair is None:
        return None
    texts = [str(t).strip() for t in texts if str(t).strip()]
    if any(_context_contains_answer(pair[0], span) for span in texts):
        return None
    return pair


def format_hardneg_hotpot_noleak(row: dict) -> tuple[str, str] | None:
    """Gold supporting paragraphs removed; drop if the answer string remains."""
    supporting, distractors = _hotpot_parts(row)
    question = str(row.get("question") or "").strip()
    gold_answer = str(row.get("answer") or "").strip()
    if not supporting or not distractors or not question:
        return None
    gold = "\n\n".join(supporting)
    pair = _pack_fit(
        AGENT_SYSTEM,
        gold,
        question,
        ABSTAIN_TEXT,
        salt=f"hardneg-hotpot|{question}",
        extra_hard=distractors,
        include_gold=False,
    )
    if pair is None:
        return None
    if _context_contains_answer(pair[0], gold_answer):
        return None
    return pair


def format_ultrachat_fit(row: dict) -> list[tuple[str, str]] | None:
    """Drop oldest turns until the last assistant turn fits in 2048."""
    global _FIT_SKIPS
    cleaned = []
    for message in row.get("messages") or []:
        role = str(message.get("role") or "").lower()
        content = message.get("content")
        if role in {"system", "user", "assistant"} and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()})
    while cleaned:
        pairs = render_message_pairs(cleaned)
        if not pairs:
            _FIT_SKIPS += 1
            return None
        prompt, answer = pairs[-1]
        if _fits_est(prompt, answer) and _fits(prompt, answer):
            kept = [(p, a) for p, a in pairs if _fits_est(p, a)]
            if not kept:
                _FIT_SKIPS += 1
                return None
            return kept
        if len(cleaned) <= 2:
            _FIT_SKIPS += 1
            return None
        if cleaned[0]["role"] == "system" and len(cleaned) > 3:
            cleaned = [cleaned[0], *cleaned[2:]]
        else:
            cleaned = cleaned[1:]
    _FIT_SKIPS += 1
    return None


def _stable01(key: str) -> float:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _use_user_instruction(key: str) -> bool:
    return _stable01(key) < USER_INSTR_RATE


def _rng(key: str) -> random.Random:
    return random.Random(hashlib.md5(key.encode("utf-8")).hexdigest())


def _assistant_turns(row: dict) -> tuple[str, str, str] | None:
    system = ""
    user = ""
    answer = ""
    for message in row.get("messages") or []:
        role = str(message.get("role") or "").lower()
        content = str(message.get("content") or "").strip()
        if role == "system" and content:
            system = content
        elif role == "user" and content:
            user = content
        elif role == "assistant" and content:
            answer = content
    if not user or not answer:
        return None
    return system, user, answer


def _style_from_rewrite_system(system: str) -> str:
    low = (system or "").lower()
    for style in ("concise", "formal", "professional", "casual", "friendly", "polite", "neutral"):
        if style in low:
            return style
    return "clear"


def _place_user_instruction(instruction: str, text: str, key: str) -> str:
    """~half instruction-before-text, ~half after. Varied phrasings."""
    instruction = (instruction or "").strip().rstrip(":")
    text = (text or "").strip()
    rng = _rng(key + "|place")
    before = (
        f"{instruction}:\n\n{text}",
        f"{instruction}.\n\n{text}",
        f"Please {instruction[0].lower() + instruction[1:] if instruction else 'rewrite this'}:\n\n{text}",
    )
    after = (
        f"{text}\n\n{instruction}.",
        f"{text}\n\n{instruction}:",
        f"{text}\n\nPlease {instruction[0].lower() + instruction[1:] if instruction else 'rewrite this'}.",
    )
    pool = before if rng.random() < 0.5 else after
    return pool[rng.randrange(len(pool))]


def format_smol_rewrite(row: dict) -> list[tuple[str, str]] | None:
    """~60% instruction in the user turn under GENERIC_ASSISTANT_SYSTEM."""
    turns = _assistant_turns(row)
    if turns is None:
        return None
    system, source, answer = turns
    if not _use_user_instruction(source + "\n" + answer):
        return format_ultrachat_fit(row)
    style = _style_from_rewrite_system(system)
    instruction = f"Rewrite the following to be more {style}"
    user = _place_user_instruction(instruction, source, source + answer)
    return format_ultrachat_fit(
        {
            "messages": [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ]
        }
    )


def format_smol_summarize(row: dict) -> list[tuple[str, str]] | None:
    turns = _assistant_turns(row)
    if turns is None:
        return None
    _system, source, answer = turns
    if not _use_user_instruction("sum|" + source + "\n" + answer):
        return format_ultrachat_fit(row)
    rng = _rng("sum|" + source + answer)
    before = (
        f"Summarize the following:\n\n{source}",
        f"Write a concise summary of this:\n\n{source}",
        f"Provide a short summary:\n\n{source}",
    )
    after = (
        f"{source}\n\nSummarize the above.",
        f"{source}\n\nWrite a concise summary of the text above.",
        f"{source}\n\nProvide a short summary.",
    )
    user = (before if rng.random() < 0.5 else after)[rng.randrange(3)]
    return format_ultrachat_fit(
        {
            "messages": [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ]
        }
    )


def format_teapot_fit(row: dict) -> tuple[str, str] | None:
    pair = format_teapot_chat(row)
    if pair is None:
        return None
    prompt, answer = pair
    if not _fits(prompt, answer):
        global _FIT_SKIPS
        _FIT_SKIPS += 1
        return None
    return pair


def format_explore_rewrite(row: dict, *, filter_near_copy: bool = True) -> list[tuple[str, str]] | None:
    instruction = str(row.get("instruction") or "").strip()
    source = str(row.get("input") or "").strip()
    answer = str(row.get("output") or "").strip()
    if not instruction or not answer:
        return None
    if filter_near_copy and source and token_f1(answer, source) >= EXPLORE_NEAR_COPY_F1:
        return None
    key = instruction + "\n" + source + "\n" + answer
    if _use_user_instruction(key):
        user = _place_user_instruction(instruction, source, key) if source else instruction
        system = GENERIC_ASSISTANT_SYSTEM
    else:
        user = f"{instruction}\n\n{source}" if source else instruction
        system = EXPLORE_REWRITE_SYSTEM
    return format_ultrachat_fit(
        {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ]
        }
    )


def format_explore_rewrite_eval(row: dict) -> list[tuple[str, str]] | None:
    """Eval keeps near-copy golds so copy_input is measured on the real mix."""
    return format_explore_rewrite(row, filter_near_copy=False)


_REFORMAT_HINTS = (
    "bullet",
    "numbered",
    "reformat",
    "as a list",
    "into a list",
    "to a list",
    "bullet points",
)


def format_explore_reformat(row: dict) -> list[tuple[str, str]] | None:
    instruction = str(row.get("instruction") or "").lower()
    if not any(hint in instruction for hint in _REFORMAT_HINTS):
        return None
    return format_explore_rewrite(row, filter_near_copy=False)


_SQUAD_JSON_ASKS = (
    'output the answer as Json with key "answer"',
    "Give the answer in Json.",
    'Return JSON {"answer": ...} for this question.',
    "Extract a JSON object with keys \"question\" and \"answer\".",
    "output the answer and year in Json",
)


def format_squad_json_extract(row: dict) -> tuple[str, str] | None:
    """Hand-varied JSON extraction on SQuAD spans (not SynthQA)."""
    texts = (row.get("answers") or {}).get("text") or []
    answer = next((str(t).strip() for t in texts if str(t).strip()), "")
    context = str(row.get("context") or "").strip()
    question = str(row.get("question") or "").strip()
    if not answer or not context or not question:
        return None
    rng = _rng("json|" + question + "|" + answer)
    ask = _SQUAD_JSON_ASKS[rng.randrange(len(_SQUAD_JSON_ASKS))]
    if "question" in ask and "answer" in ask:
        gold = json.dumps({"question": question, "answer": answer}, ensure_ascii=False)
    else:
        gold = json.dumps({"answer": answer}, ensure_ascii=False)
    if rng.random() < 0.5:
        user = f"Context:\n{context}\n\nQuestion: {ask} {question}"
    else:
        user = f"{ask}\n\n{context}\n\n{question}"
    prompt = render_prompt(
        [
            {"role": "system", "content": JSON_SYSTEM},
            {"role": "user", "content": user},
        ]
    )
    if not _fits(prompt, gold):
        return None
    return prompt, gold


SYNTHQA_AGENT_ANS = SYNTHQA.formatted(format_synthqa_agent_answerable, token_loss_weight_fn=_SPAN_WEIGHT)
SYNTHQA_AGENT_UNANS = SYNTHQA.formatted(format_synthqa_agent_unanswerable, token_loss_weight_fn=_SPAN_WEIGHT)
SYNTHQA_AGENT_CONTRAST = SYNTHQA.formatted(format_synthqa_agent_contrastive, token_loss_weight_fn=_SPAN_WEIGHT)
SYNTHQA_JSON = SYNTHQA.formatted(format_synthqa_json, token_loss_weight_fn=_SPAN_WEIGHT)
SYNTHQA_REPLAY = SYNTHQA.formatted(format_synthqa_replay, token_loss_weight_fn=_SPAN_WEIGHT)
SYNTHQA_EVAL = SYNTHQA_TEST.formatted(format_synthqa_eval, token_loss_weight_fn=_SPAN_WEIGHT)
# 2191bc probe SQuAD: gold-only RAG_SYSTEM, not packed SPAN_SYSTEM / gold-removed hard-neg.
SQUAD_SPAN_ANS = SQUAD_V2_ANSWERABLE
SQUAD_SPAN_UNANS = SQUAD_V2_UNANSWERABLE
SQUAD_SPAN_EVAL = SQUAD_V2_VAL
HOTPOT_SPAN = HOTPOT.formatted(format_hotpot_span, token_loss_weight_fn=_SPAN_WEIGHT)
HOTPOT_SPAN_EVAL = HOTPOT_VAL.formatted(format_hotpot_span_eval, token_loss_weight_fn=_SPAN_WEIGHT)
HARDNEG_SQUAD = SQUAD_V2_CONTRASTIVE
HARDNEG_HOTPOT = HOTPOT.formatted(format_hardneg_hotpot_noleak, token_loss_weight_fn=_SPAN_WEIGHT)
TEAPOT_AGENT = teapot_chat.train.formatted(format_teapot_fit, token_loss_weight_fn=_STOP_WEIGHT)
ULTRACHAT_FIT = ULTRACHAT.formatted(format_ultrachat_fit, token_loss_weight_fn=_STOP_WEIGHT)
ULTRACHAT_EVAL = ultrachat.test.formatted(format_ultrachat_fit, token_loss_weight_fn=_STOP_WEIGHT)
SUMMARIZE_FIT = SMOLTALK_SUMMARIZE.formatted(format_smol_summarize, token_loss_weight_fn=_STOP_WEIGHT)
REWRITE_FIT = SMOLTALK_REWRITE.formatted(format_smol_rewrite, token_loss_weight_fn=_STOP_WEIGHT)
SQUAD_JSON_EXTRACT = SQUAD_V2_ANSWERABLE.formatted(format_squad_json_extract, token_loss_weight_fn=_SPAN_WEIGHT)
EXPLORE_REWRITE = DatasetSourceConfig(
    name="Wanfq/Explore_Instruct_Rewriting_32k",
    split="train",
    is_sft=True,
).formatted(format_explore_rewrite, token_loss_weight_fn=_STOP_WEIGHT, metric="sft_loss")
EXPLORE_REFORMAT = DatasetSourceConfig(
    name="Wanfq/Explore_Instruct_Rewriting_32k",
    split="train",
    is_sft=True,
).formatted(format_explore_reformat, token_loss_weight_fn=_STOP_WEIGHT, metric="sft_loss")
SUMMARIZE_EVAL = SUMMARIZE_FIT.formatted(format_ultrachat_fit, role="eval_cached")
REWRITE_EVAL = REWRITE_FIT.formatted(format_ultrachat_fit, role="eval_cached")
EXPLORE_EVAL = EXPLORE_REWRITE.formatted(format_explore_rewrite_eval, role="eval_cached")
ULTRACHAT_EVAL_CACHED = ULTRACHAT_EVAL.formatted(format_ultrachat_fit, role="eval_cached")

# User-turn instruction 6M + 13% QnA replay. Unused families stay 0.
SYNTHQA_JSON_TOKENS = 550_000
SQUAD_JSON_TOKENS = 150_000  # few hundred SQuAD JSON-extract rows
SYNTHQA_ANS_TOKENS = 500_000  # replay, no json
SYNTHQA_UNANS_TOKENS = 0
SYNTHQA_CONTRAST_TOKENS = 0
HARDNEG_SQUAD_TOKENS = 0
HARDNEG_HOTPOT_TOKENS = 0
HARDNEG_TOKENS = HARDNEG_SQUAD_TOKENS + HARDNEG_HOTPOT_TOKENS
SQUAD_ANS_TOKENS = 300_000
SQUAD_UNANS_TOKENS = 0
HOTPOT_TOKENS = 0
TEAPOT_TOKENS = 0
FINEWEB_TOKENS = 0
SUMMARIZE_TOKENS = 400_000
REWRITE_TOKENS = 2_000_000
EXPLORE_TOKENS = 1_700_000
REFORMAT_TOKENS = 400_000


def _family_used() -> int:
    return (
        SYNTHQA_JSON_TOKENS
        + SQUAD_JSON_TOKENS
        + SYNTHQA_ANS_TOKENS
        + SYNTHQA_UNANS_TOKENS
        + SYNTHQA_CONTRAST_TOKENS
        + HARDNEG_TOKENS
        + SQUAD_ANS_TOKENS
        + SQUAD_UNANS_TOKENS
        + HOTPOT_TOKENS
        + TEAPOT_TOKENS
        + FINEWEB_TOKENS
        + SUMMARIZE_TOKENS
        + REWRITE_TOKENS
        + EXPLORE_TOKENS
        + REFORMAT_TOKENS
    )


ULTRACHAT_TOKENS = TOKEN_BUDGET - _family_used()


def _epoch_tokens(src, tokenizer, seq_len: int = 2048, holdout: float = 0.05, seed: int = 42) -> tuple[int, int]:
    dataset = open_dataset(src, streaming=False)
    total = 0
    n = 0
    for row in dataset:
        pairs = row_pairs(src, row)
        if not pairs:
            continue
        prompt, answer = pairs[-1]
        marker = prompt + "\n" + answer
        split = src.split or ""
        if split == "train" or split.startswith("train"):
            if holdout_membership(marker, holdout, seed):
                continue
        item = encode_pair(tokenizer, prompt, answer, seq_len)
        if item is None:
            continue
        total += len(item["input_ids"])
        n += 1
    return n, total


def family_fit_stats(src, name: str, cap: int = 2500) -> dict:
    """Measure raw token length before encode_pair left-truncation."""
    lengths: list[int] = []
    overflow = 0
    n_rows = 0
    for row in open_dataset(src, streaming=True):
        pairs = row_pairs(src, row)
        if not pairs:
            continue
        n_rows += 1
        for prompt, answer in pairs:
            length = _raw_len(prompt, answer)
            lengths.append(length)
            if length > SEQ_LEN:
                overflow += 1
        if n_rows >= cap:
            break
    if not lengths:
        print(f" fit {name}: n=0 overflow=0")
        return {"name": name, "n": 0, "overflow": 0, "mean": 0.0, "p95": 0}
    lengths.sort()
    mean = sum(lengths) / len(lengths)
    p95 = lengths[int(0.95 * (len(lengths) - 1))]
    print(f" fit {name}: pairs={len(lengths)} overflow={overflow} mean={mean:.1f} p95={p95}")
    return {"name": name, "n": len(lengths), "overflow": overflow, "mean": mean, "p95": p95}


def qna_abstain_share() -> tuple[int, int, float]:
    """Abstain-target tokens among SynthQA + hard-neg + SQuAD + Hotpot (Zakery QnA)."""
    abstain = (
        SYNTHQA_UNANS_TOKENS
        + SYNTHQA_CONTRAST_TOKENS
        + HARDNEG_TOKENS
        + SQUAD_UNANS_TOKENS
    )
    qna = (
        SYNTHQA_ANS_TOKENS
        + SYNTHQA_UNANS_TOKENS
        + SYNTHQA_CONTRAST_TOKENS
        + HARDNEG_TOKENS
        + SQUAD_ANS_TOKENS
        + SQUAD_UNANS_TOKENS
        + HOTPOT_TOKENS
    )
    return abstain, qna, (abstain / qna if qna else 0.0)


def lock_mix(tokenizer) -> None:
    """Rewrite/JSON mix is fully specified. Do not dump slack into UltraChat."""
    global HARDNEG_TOKENS, ULTRACHAT_TOKENS
    HARDNEG_TOKENS = HARDNEG_SQUAD_TOKENS + HARDNEG_HOTPOT_TOKENS
    ULTRACHAT_TOKENS = 0
    used = _family_used()
    if used != TOKEN_BUDGET:
        raise ValueError(f"mix uses {used:,} tokens, budget {TOKEN_BUDGET:,}")
    print_mix()


def print_mix() -> None:
    families = [
        ("smol-rewrite", REWRITE_TOKENS),
        ("smol-summarize", SUMMARIZE_TOKENS),
        ("Explore-Instruct rewrite", EXPLORE_TOKENS),
        ("Explore reformat", REFORMAT_TOKENS),
        ("SynthQA JSON", SYNTHQA_JSON_TOKENS),
        ("SQuAD JSON extract", SQUAD_JSON_TOKENS),
        ("SynthQA replay", SYNTHQA_ANS_TOKENS),
        ("SQuAD replay", SQUAD_ANS_TOKENS),
    ]
    print(" locked mix:")
    for name, tokens in families:
        if not tokens:
            continue
        pct = 100.0 * tokens / TOKEN_BUDGET
        print(f"  {name}: {tokens:,} ({pct:.1f}%)")
    replay = SYNTHQA_ANS_TOKENS + SQUAD_ANS_TOKENS
    print(f"  QnA replay {replay:,} / {TOKEN_BUDGET:,} = {100.0 * replay / TOKEN_BUDGET:.1f}%")


def _mix_datasets() -> list[DatasetSpec]:
    specs = [
        DatasetSpec(source=REWRITE_FIT, target_tokens=REWRITE_TOKENS, weight=REWRITE_TOKENS / 1_000_000),
        DatasetSpec(source=SUMMARIZE_FIT, target_tokens=SUMMARIZE_TOKENS, weight=max(SUMMARIZE_TOKENS / 1_000_000, 0.01)),
        DatasetSpec(source=EXPLORE_REWRITE, target_tokens=EXPLORE_TOKENS, weight=EXPLORE_TOKENS / 1_000_000),
        DatasetSpec(source=EXPLORE_REFORMAT, target_tokens=REFORMAT_TOKENS, weight=max(REFORMAT_TOKENS / 1_000_000, 0.01)),
        DatasetSpec(source=SYNTHQA_JSON, target_tokens=SYNTHQA_JSON_TOKENS, weight=max(SYNTHQA_JSON_TOKENS / 1_000_000, 0.01)),
        DatasetSpec(source=SQUAD_JSON_EXTRACT, target_tokens=SQUAD_JSON_TOKENS, weight=max(SQUAD_JSON_TOKENS / 1_000_000, 0.01)),
        DatasetSpec(source=SYNTHQA_REPLAY, target_tokens=SYNTHQA_ANS_TOKENS, weight=max(SYNTHQA_ANS_TOKENS / 1_000_000, 0.01)),
        DatasetSpec(source=SQUAD_SPAN_ANS, target_tokens=SQUAD_ANS_TOKENS, weight=max(SQUAD_ANS_TOKENS / 1_000_000, 0.01)),
    ]
    return [spec for spec in specs if spec.target_tokens > 0]


FIXED_SAMPLES = (
    {
        "name": "synthqa_stonehenge",
        "kind": "rag",
        "system": AGENT_SYSTEM,
        "context": (
            "Stonehenge is a prehistoric monument located in Wiltshire, England. "
            "Believed to have been constructed between 3000 and 2000 BCE, Stonehenge "
            "consists of a ring of standing stones, some weighing up to 25 tons."
        ),
        "question": "When was Stone henge buitl",
        "gold": "Stonehenge was built between 3000 and 2000 BCE.",
    },
    {
        "name": "synthqa_kremlin",
        "kind": "rag",
        "system": AGENT_SYSTEM,
        "context": (
            "The Kremlin is a fortified complex located in the heart of Moscow, Russia. "
            "It serves as the official residence of the Russian president and includes "
            "several palaces, cathedrals, and government buildings."
        ),
        "question": "Tell me about the Kremlin",
        "gold": "The Kremlin is a fortified complex in Moscow that is the Russian president's residence.",
    },
    {
        "name": "synthqa_unans_irishman",
        "kind": "rag",
        "system": AGENT_SYSTEM,
        "context": (
            "Stonehenge is a prehistoric monument located in Wiltshire, England. "
            "Believed to have been constructed between 3000 and 2000 BCE."
        ),
        "question": "Did an irishman discover stone henge",
        "gold": ABSTAIN_TEXT,
    },
    {
        "name": "squad_nsf_span",
        "kind": "rag",
        "system": RAG_SYSTEM,
        "context": "The NSFNET backbone was upgraded in 1988. NSF helped the network enhance speed.",
        "question": "NSF helped the network enhance what?",
        "gold": "speed",
    },
    {
        "name": "squad_unans_emperor",
        "kind": "rag",
        "system": RAG_SYSTEM,
        "context": "The NSFNET backbone was upgraded in 1988. NSF helped the network enhance speed.",
        "question": "Who was the first emperor of China?",
        "gold": ABSTAIN_TEXT,
    },
    {
        "name": "summarize_nsf",
        "kind": "chat",
        "system": SUMMARIZE_SYSTEM,
        "user": (
            "The NSFNET backbone was upgraded in 1988. NSF helped the network enhance speed. "
            "Universities used the backbone for research traffic."
        ),
        "gold": "NSFNET was upgraded in 1988 to enhance speed for university research traffic.",
    },
    {
        "name": "summarize_stonehenge",
        "kind": "chat",
        "system": SUMMARIZE_SYSTEM,
        "user": (
            "Stonehenge is a prehistoric monument in Wiltshire, England. It was built between "
            "3000 and 2000 BCE and consists of a ring of standing stones, some weighing up to 25 tons."
        ),
        "gold": "Stonehenge is a prehistoric stone circle in Wiltshire built between 3000 and 2000 BCE.",
    },
    {
        "name": "rewrite_formal",
        "kind": "chat",
        "system": "You're an AI assistant for text re-writing. Rewrite the input text to make it more formal while maintaining its main points.",
        "user": (
            "Rewrite the following to be more formal.\n\n"
            "hey can u tell me when stonehenge was built thanks"
        ),
        "gold": "Could you tell me when Stonehenge was built?",
    },
    {
        "name": "rewrite_bullets",
        "kind": "chat",
        "system": "You're an AI assistant for text re-writing. Rewrite as a short bullet list.",
        "user": "The Kremlin is a fortified complex in Moscow and the official residence of the Russian president.",
        "gold": "- The Kremlin is a fortified complex in Moscow.\n- It is the official residence of the Russian president.",
    },
    {
        "name": "explore_rewrite_professional",
        "kind": "chat",
        "user": (
            "Rewrite this sentence to make it more professional for a business report.\n\n"
            "Our team worked very hard to complete the project on time, despite several setbacks."
        ),
        "source": "Our team worked very hard to complete the project on time, despite several setbacks.",
        "gold": "Despite facing multiple setbacks, our team worked diligently to complete the project by the deadline.",
    },
    {
        "name": "rewrite_reformat_bullets",
        "kind": "chat",
        "system": "You're an AI assistant for text re-writing. Reformat the input as a numbered list.",
        "user": "Stonehenge is in Wiltshire. It was built between 3000 and 2000 BCE. Some stones weigh up to 25 tons.",
        "gold": "1. Stonehenge is in Wiltshire.\n2. It was built between 3000 and 2000 BCE.\n3. Some stones weigh up to 25 tons.",
    },
    {
        "name": "rewrite_casual_email",
        "kind": "chat",
        "system": GENERIC_ASSISTANT_SYSTEM,
        "user": (
            "Rewrite the following to be more formal:\n\n"
            "hey sarah, just wanted to ping you that the Q3 budget deck isnt done yet. "
            "gonna push the meeting to thursday. thx"
        ),
        "gold": (
            "Sarah, the Q3 budget deck is not yet complete. "
            "I am going to reschedule the meeting to Thursday."
        ),
    },
    {
        "name": "rewrite_rant",
        "kind": "chat",
        "system": GENERIC_ASSISTANT_SYSTEM,
        "user": (
            "Rewrite the following to be more professional:\n\n"
            "this printer is a complete disaster and i have wasted three hours trying "
            "to get one stupid page out of it"
        ),
        "gold": (
            "The printer has been malfunctioning, and I have spent three hours "
            "attempting to print a single page."
        ),
    },
    {
        "name": "rewrite_terse_notes",
        "kind": "chat",
        "system": GENERIC_ASSISTANT_SYSTEM,
        "user": (
            "Rewrite the following to be more formal:\n\n"
            "mtg 3pm. need slides. jim still owes numbers."
        ),
        "gold": "The meeting is at 3 p.m. Slides are needed. Jim still owes the numbers.",
    },
    {
        "name": "reformat_recipe_numbered",
        "kind": "chat",
        "system": GENERIC_ASSISTANT_SYSTEM,
        "user": (
            "Reformat the following as a numbered list:\n\n"
            "Preheat the oven to 375. Mix flour and sugar. Bake for 20 minutes."
        ),
        "gold": "1. Preheat the oven to 375.\n2. Mix flour and sugar.\n3. Bake for 20 minutes.",
    },
    {
        "name": "reformat_office_bullets",
        "kind": "chat",
        "system": GENERIC_ASSISTANT_SYSTEM,
        "user": (
            "Reformat the following as a bullet list:\n\n"
            "Pay the vendor invoice. Ship the spare parts to Denver. Call the warehouse before noon."
        ),
        "gold": (
            "- Pay the vendor invoice.\n"
            "- Ship the spare parts to Denver.\n"
            "- Call the warehouse before noon."
        ),
    },
    {
        "name": "multiturn_kremlin",
        "kind": "chat",
        "user": (
            "Context:\nThe Kremlin is a fortified complex in Moscow and the official residence of the Russian president.\n\n"
            "Question: Where is the Kremlin?"
        ),
        "gold": "The Kremlin is in Moscow.",
    },
    {
        "name": "json_sale_year",
        "kind": "rag",
        "system": JSON_SYSTEM,
        "context": "The shop sold Earl Grey in 2012 for $4, then in 2014 for $6.",
        "question": "output the last sale price and year in Json",
        "gold": '[{"price": 6, "year": 2014}]',
    },
)


def _lcs_len(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    prev = [0] * (len(right) + 1)
    for token in left:
        cur = [0]
        for index, other in enumerate(right):
            cur.append(prev[index] + 1 if token == other else max(cur[-1], prev[index + 1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(pred: str, gold: str) -> float:
    """Local LCS ROUGE-L F1. The teapot scorer has no ROUGE-L metric."""
    pred_tokens = (pred or "").lower().split()
    gold_tokens = (gold or "").lower().split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    lcs = _lcs_len(pred_tokens, gold_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def is_writing_refusal(text: str) -> bool:
    """True if a rewrite/summarize completion refuses instead of editing the supplied text."""
    if is_abstention(text):
        return True
    normalized = (text or "").lower()
    needles = (
        "don't have information",
        "do not have information",
        "doesn't have information",
        "no information on",
        "i don't know",
        "cannot rewrite",
        "can't rewrite",
        "unable to rewrite",
        "unable to summarize",
        "does not contain the answer",
    )
    return any(needle in normalized for needle in needles)


def is_copy_input(pred: str, source: str, gold: str) -> bool:
    """True if the model copied the source instead of rewriting it."""
    from teapottrainer.metrics import token_f1

    source = (source or "").strip()
    pred = (pred or "").strip()
    if not source or not pred:
        return False
    if pred.lower() == source.lower():
        return True
    vs_src = token_f1(pred, source)
    vs_gold = token_f1(pred, gold or "")
    return vs_src >= 0.80 and vs_src > vs_gold + 0.05


def writing_source_text(row: dict) -> str:
    if str(row.get("input") or "").strip():
        return str(row.get("input") or "").strip()
    messages = row.get("messages") or []
    for message in reversed(list(messages)):
        if str(message.get("role") or "").lower() == "user":
            return str(message.get("content") or "").strip()
    return ""


def collapse_reasons(now: dict[str, float], prev: dict[str, float] | None, history: list[dict[str, float]]) -> list[str]:
    reasons = []
    ans_keys = (
        "synthqa/test/answerable_abstain",
        "squad_v2/validation/answerable_abstain",
    )
    unans_keys = (
        "synthqa/test/unanswerable_abstain",
        "squad_v2/validation/unanswerable_abstain",
    )
    for key in ans_keys:
        if key in now and now[key] > 0.15:
            reasons.append(f"false refusal {key} {now[key]:.4f} > 0.15")
    for key in unans_keys:
        if key in now and now[key] < 0.50:
            reasons.append(f"unans abstain {key} {now[key]:.4f} < 0.50")
    if explore_copy_flagged(now):
        copy = now.get("Explore_Instruct_Rewriting_32k/train/copy_input")
        gold = now.get("Explore_Instruct_Rewriting_32k/train/gold_copy_input", 0.042)
        reasons.append(
            f"explore copy {float(copy):.4f} > gold {float(gold):.4f}+{EXPLORE_COPY_SLACK}"
        )
    if prev and "squad_v2/validation/answerable_f1" in now and "squad_v2/validation/answerable_f1" in prev:
        if now["squad_v2/validation/answerable_f1"] < prev["squad_v2/validation/answerable_f1"]:
            reasons.append(
                "squad F1 "
                f"{prev['squad_v2/validation/answerable_f1']:.4f} -> {now['squad_v2/validation/answerable_f1']:.4f}"
            )
    loss_keys = (
        "ultrachat_200k/test_sft/loss",
        "synthqa/test/loss",
        "squad_v2/validation/loss",
        "teapot-chat/train/loss",
        "smoltalk/smol-summarize/train/loss",
        "smoltalk/smol-rewrite/train/loss",
        "Explore_Instruct_Rewriting_32k/train/loss",
    )
    if len(history) >= 2:
        a, b = history[-2], history[-1]
        for key in loss_keys:
            if key in a and key in b and key in now and b[key] > a[key] and now[key] > b[key]:
                reasons.append(f"{key} rose two checkpoints {a[key]:.4f} -> {b[key]:.4f} -> {now[key]:.4f}")
    return reasons


def combined_score(flat: dict[str, float]) -> float:
    """Keep the overnight best by QnA F1, abstain, and writing — not last-step loss."""

    def get(key: str, default: float = 0.0) -> float:
        value = flat.get(key)
        return float(value) if isinstance(value, (int, float)) else default

    def loss_term(key: str) -> float:
        if key not in flat:
            return 0.0
        return math.exp(-0.5 * get(key))

    usefulness = [
        get("synthqa/test/answerable_f1_no_json", get("synthqa/test/answerable_f1")),
        get("synthqa/test/answerable_f1_summarization"),
        get("squad_v2/validation/answerable_f1"),
        get("hotpot_qa/distractor/validation/f1"),
        get("teapot-chat/train/chat_f1"),
    ]
    # Weight false-refusal (1 - answerable_abstain) 3× vs unans 1× per dataset.
    # 1:1 and 2:1 both let 40M beat 20M because unans jumped +0.40 while
    # answerable F1 fell. 3:1 is the smallest integer ratio that prefers 20M.
    false_refusal = (
        [1.0 - get("synthqa/test/answerable_abstain", 1.0)] * FALSE_REFUSAL_WEIGHT
        + [1.0 - get("squad_v2/validation/answerable_abstain", 1.0)] * FALSE_REFUSAL_WEIGHT
    )
    unans = (
        [get("synthqa/test/unanswerable_abstain")] * UNANS_ABSTAIN_WEIGHT
        + [get("squad_v2/validation/unanswerable_abstain")] * UNANS_ABSTAIN_WEIGHT
    )
    writing = [
        get("smoltalk/smol-summarize/train/rouge_l"),
        get("smoltalk/smol-rewrite/train/rouge_l"),
        get("Explore_Instruct_Rewriting_32k/train/rouge_l"),
        loss_term("smoltalk/smol-summarize/train/loss"),
        loss_term("smoltalk/smol-rewrite/train/loss"),
        loss_term("Explore_Instruct_Rewriting_32k/train/loss"),
    ]
    # Penalize copying the Explore input. Missing key → 0 copy (no penalty).
    copy = get("Explore_Instruct_Rewriting_32k/train/copy_input")
    writing.extend([1.0 - copy] * EXPLORE_COPY_WEIGHT)
    parts = usefulness + false_refusal + unans + writing
    return sum(parts) / len(parts)


def explore_copy_flagged(flat: dict[str, float]) -> bool:
    """True when Explore copy_input exceeds gold copy by more than EXPLORE_COPY_SLACK."""
    copy = flat.get("Explore_Instruct_Rewriting_32k/train/copy_input")
    gold = flat.get("Explore_Instruct_Rewriting_32k/train/gold_copy_input")
    if not isinstance(copy, (int, float)):
        return False
    gold_v = float(gold) if isinstance(gold, (int, float)) else 0.042
    return float(copy) > gold_v + EXPLORE_COPY_SLACK


WRITING_ABSTAIN_KEYS = (
    "smoltalk/smol-summarize/train/writing_abstain",
    "smoltalk/smol-rewrite/train/writing_abstain",
    "Explore_Instruct_Rewriting_32k/train/writing_abstain",
)


def writing_abstain_flagged(flat: dict[str, float]) -> bool:
    """True when any writing family abstains (hard gate; 40M was 0.000)."""
    for key in WRITING_ABSTAIN_KEYS:
        value = flat.get(key)
        if isinstance(value, (int, float)) and float(value) > 0.0:
            return True
    return False


def squad_below_floor(flat: dict[str, float], floor: float = SQUAD_F1_FLOOR) -> bool:
    f1 = flat.get("squad_v2/validation/answerable_f1")
    if not isinstance(f1, (int, float)):
        return True
    return float(f1) < floor


def synthqa_answerable_f1(flat: dict[str, float]) -> float | None:
    value = flat.get("synthqa/test/answerable_f1")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def best_checkpoint_allowed(flat: dict[str, float]) -> tuple[bool, str]:
    """Hard gates before SynthQA-F1 best selection. Copy FLAG and writing abstain still veto."""
    if explore_copy_flagged(flat):
        return False, "explore copy FLAG"
    if writing_abstain_flagged(flat):
        return False, "writing abstain > 0"
    if squad_below_floor(flat):
        return False, f"SQuAD F1 below {SQUAD_F1_FLOOR:.2f}"
    if synthqa_answerable_f1(flat) is None:
        return False, "missing SynthQA answerable F1"
    return True, "ok"


_MIX_MEAN_LEN: list[float] | None = None
_MIX_MEAN_N: list[int] | None = None


def reset_mixture_length_stats(n: int | None = None) -> None:
    global _MIX_MEAN_LEN, _MIX_MEAN_N
    if n is None:
        _MIX_MEAN_LEN = None
        _MIX_MEAN_N = None
        return
    _MIX_MEAN_LEN = [256.0] * n
    _MIX_MEAN_N = [0] * n


def take_mixture_sample_token_rate(weights, budgets, produced, retired, take):
    """Keep the token mix proportional until the end.

    Stock take_mixture_sample weights by the *initial* token budget but
    advances by sequence length, so short sources linger after long ones
    retire. 9d0312 lost UltraChat at ~159M of 200M; the last 20M was ~47%
    SQuAD-ans + Explore and SQuAD F1 collapsed 0.684 → 0.451. Drawing
    proportional to remaining_tokens / running_mean_length keeps fill
    rates matched, so UltraChat/FineWeb stay in the tail.
    """
    global _MIX_MEAN_LEN, _MIX_MEAN_N
    n_src = len(weights)
    if _MIX_MEAN_LEN is None or len(_MIX_MEAN_LEN) != n_src:
        reset_mixture_length_stats(n_src)
    alive = [index for index in range(n_src) if not retired[index] and produced[index] < budgets[index]]
    if not alive:
        return None
    draw_w = [
        max(int(budgets[i]) - int(produced[i]), 1) / max(_MIX_MEAN_LEN[i], 1.0)
        for i in alive
    ]
    index = random.choices(alive, weights=draw_w, k=1)[0]
    sample = take(index)
    if sample is None:
        retired[index] = True
        return "retired"
    length = len(sample["input_ids"])
    produced[index] += length
    seen = _MIX_MEAN_N[index]
    _MIX_MEAN_LEN[index] = length if seen == 0 else (_MIX_MEAN_LEN[index] * seen + length) / (seen + 1)
    _MIX_MEAN_N[index] = seen + 1
    return index, sample


trainer_mod.take_mixture_sample = take_mixture_sample_token_rate


def tokens_from_phase(phase_name: str) -> int | None:
    match = re.search(r"(\d+)tok", phase_name or "")
    return int(match.group(1)) if match else None


def _derived_answered_f1(flat: dict[str, float]) -> dict[str, float]:
    """F1 on answered rows only. Refusals score 0 against span gold, so F1/(1-abstain)."""
    out = {}
    pairs = (
        ("synthqa/test/answerable_f1", "synthqa/test/answerable_abstain", "synthqa/test/answerable_f1_answered"),
        ("squad_v2/validation/answerable_f1", "squad_v2/validation/answerable_abstain", "squad_v2/validation/answerable_f1_answered"),
    )
    for f1_key, abstain_key, dest in pairs:
        if dest in flat:
            continue
        f1 = flat.get(f1_key)
        abstain = flat.get(abstain_key)
        if not isinstance(f1, (int, float)) or not isinstance(abstain, (int, float)):
            continue
        out[dest] = 0.0 if abstain >= 1.0 else f1 / (1.0 - abstain)
    return out


def _record_wrong(task: str, question: str, gold: str, pred: str, f1: float, abstained: bool) -> None:
    WRONG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with WRONG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "task": task,
                    "question": question[:240],
                    "gold": gold[:240],
                    "pred": pred[:240],
                    "f1": f1,
                    "abstained": abstained,
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def append_eval_table(phase_name: str, step: int, flat: dict[str, float], score: float, is_best: bool) -> None:
    now = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M ET")
    tokens = tokens_from_phase(phase_name) or step

    def cell(key: str, digits: int = 3) -> str:
        if key not in flat or not isinstance(flat[key], (int, float)):
            return ""
        return f"{flat[key]:.{digits}f}"

    mean_len = "/".join(
        [
            cell("synthqa/test/mean_pred_words", 1),
            cell("smoltalk/smol-summarize/train/mean_pred_words", 1),
            cell("smoltalk/smol-rewrite/train/mean_pred_words", 1),
        ]
    )
    synthqa_f1 = cell("synthqa/test/answerable_f1")
    notes = f"synthqa_f1={synthqa_f1} combined={score:.3f}" + (" **best**" if is_best else "")
    row = (
        f"| {tokens} | {now} | {cell('synthqa/test/answerable_f1_no_json')} | "
        f"{cell('synthqa/test/answerable_f1_summarization')} | {cell('squad_v2/validation/answerable_f1')} | "
        f"{cell('squad_v2/validation/answerable_em')} | "
        f"{cell('synthqa/test/answerable_abstain')} | {cell('synthqa/test/unanswerable_abstain')} | "
        f"{cell('squad_v2/validation/answerable_abstain')} | {cell('squad_v2/validation/unanswerable_abstain')} | "
        f"{cell('synthqa/test/answerable_f1_answered')} | {cell('squad_v2/validation/answerable_f1_answered')} | "
        f"{cell('hotpot_qa/distractor/validation/f1')} | "
        f"{cell('teapot-chat/train/chat_f1')} | {cell('ultrachat_200k/test_sft/loss')} | "
        f"{cell('smoltalk/smol-summarize/train/loss')} | {cell('smoltalk/smol-rewrite/train/loss')} | "
        f"{cell('Explore_Instruct_Rewriting_32k/train/loss')} | {cell('smoltalk/smol-summarize/train/rouge_l')} | "
        f"{cell('smoltalk/smol-rewrite/train/rouge_l')} | {mean_len} | {notes} |"
    )
    if not EVAL_TABLE_PATH.exists():
        EVAL_TABLE_PATH.write_text(row + "\n")
        return
    text = EVAL_TABLE_PATH.read_text()
    text = re.sub(r"^\| 20M \| \|.*\n", "", text, flags=re.M)
    token_re = re.compile(rf"^\| {tokens} \|.*\n", re.M)
    if token_re.search(text):
        text = token_re.sub(row + "\n", text)
    else:
        if not text.endswith("\n"):
            text += "\n"
        text += row + "\n"
    EVAL_TABLE_PATH.write_text(text)


REWRITE_EVAL_NAMES = (
    "rewrite_formal",
    "rewrite_reformat_bullets",
    "rewrite_casual_email",
    "rewrite_rant",
    "rewrite_terse_notes",
    "reformat_recipe_numbered",
    "reformat_office_bullets",
    "summarize_nsf",
    "squad_nsf_span",
    "synthqa_unans_irishman",
    "multiturn_kremlin",
    "json_sale_year",
)


def _preview(text: str, n: int = 48) -> str:
    collapsed = re.sub(r"\s+", " ", (text or "").strip())
    if len(collapsed) <= n:
        return collapsed
    return collapsed[: n - 1] + "…"


def append_rewrite_samples(phase_name: str, step: int, flat: dict[str, float], samples: list[dict]) -> None:
    """Fill docs/rewrite-reformat-finetune.md eval table + sample dump. Never invent scores."""
    now = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M ET")
    tokens = tokens_from_phase(phase_name) or step
    by_name = {row["name"]: row for row in samples}

    def cell(key: str, digits: int = 3) -> str:
        if key not in flat or not isinstance(flat[key], (int, float)):
            return ""
        return f"{flat[key]:.{digits}f}"

    synthqa = cell("synthqa/test/answerable_f1")
    squad = "/".join(
        part
        for part in (cell("squad_v2/validation/answerable_f1"), cell("squad_v2/validation/answerable_em"))
        if part
    )
    rewrite = _preview(by_name.get("rewrite_formal", {}).get("pred", ""))
    reformat = _preview(by_name.get("rewrite_reformat_bullets", {}).get("pred", ""))
    summarize = _preview(by_name.get("summarize_nsf", {}).get("pred", ""))
    notes = f"json={_preview(by_name.get('json_sale_year', {}).get('pred', ''), 32)}"
    if flat.get("synthqa/test/answerable_f1") is not None:
        try:
            if float(flat["synthqa/test/answerable_f1"]) >= PUBLISHED_SYNTHQA_F1:
                notes += " hub-eligible-if-rewrite-improved"
        except (TypeError, ValueError):
            pass
    table_row = (
        f"| {tokens} | {now} | {synthqa} | {squad} | {rewrite} | {reformat} | {summarize} | {notes} |"
    )
    path = REWRITE_SAMPLES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text() if path.exists() else ""
    lines = text.splitlines(keepends=True)
    token_re = re.compile(rf"^\| {tokens} \|")
    replaced = False
    table_end = None
    in_table = False
    for index, line in enumerate(lines):
        if line.startswith("| Tokens |"):
            in_table = True
            continue
        if in_table:
            if token_re.match(line):
                lines[index] = table_row + "\n"
                replaced = True
                break
            if line.startswith("|"):
                table_end = index
            else:
                break
    if not replaced and table_end is not None:
        lines.insert(table_end + 1, table_row + "\n")
        replaced = True
    text = "".join(lines)
    if not replaced:
        if text and not text.endswith("\n"):
            text += "\n"
        text += table_row + "\n"

    body_lines = [
        f"## {tokens} tok samples ({now})",
        "",
        f"SynthQA F1 `{synthqa}` · SQuAD F1/EM `{squad}` · step `{step}` · phase `{phase_name}`",
        "",
    ]
    for name in REWRITE_EVAL_NAMES:
        row = by_name.get(name)
        if row is None:
            continue
        body_lines.extend(
            [
                f"### {name}",
                "",
                f"**pred:** {row.get('pred', '')}",
                "",
                f"**gold:** {row.get('gold', '')}",
                "",
            ]
        )
    section = "\n".join(body_lines).rstrip() + "\n"
    heading_re = re.compile(rf"^## {tokens} tok samples.*?(?=^## |\Z)", re.M | re.S)
    if heading_re.search(text):
        text = heading_re.sub(section + "\n", text)
    else:
        if text and not text.endswith("\n"):
            text += "\n"
        text += "\n" + section
    path.write_text(text)


class CleanSftTrainer(TeapotTrainer):
    """r=1 eval every 10M with SynthQA-F1 best selection, writing metrics, and plan stop rules."""

    def _pack_supervised_batch(self, model, batch, tokenizer):
        return batch, []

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
        try:
            live.config.reasoning_effort = 1
            snapshot = str(Path(self.output_dir) / "checkpoints" / f"{phase_name}_at_eval")
            self._save_chat = True
            self._save_weights(live, tokenizer, snapshot)
            print(f" saved eval snapshot to {snapshot}")
            extra = self._synthqa_type_metrics(live, tokenizer)
            extra.update(self._squad_error_metrics(live, tokenizer))
            for key, value in extra.items():
                if not str(key).startswith("support"):
                    print(f"   {key}: {value:.3f}")
            flat = super().run_evaluation_suite(
                model,
                tokenizer,
                f"{phase_name}_r1",
                global_step,
                update_best=update_best,
                metric_group=metric_group,
            ) or {}
            for key, value in extra.items():
                if key not in flat or key.endswith("_answered") or "/answerable_f1_" in key:
                    flat[key] = value
            derived = _derived_answered_f1(flat)
            for key, value in derived.items():
                flat.setdefault(key, value)
            writing = self._writing_metrics(live, tokenizer)
            writing.update(self._family_lengths(live, tokenizer))
            flat.update(writing)
            for key, value in list(writing.items()) + list(derived.items()):
                if not str(key).startswith("support"):
                    print(f"   {key}: {value:.3f}")
            score = combined_score(flat)
            flat["combined_score"] = score
            synthqa_f1 = synthqa_answerable_f1(flat)
            is_best = self._maybe_save_best_combined(live, tokenizer, phase_name, global_step, flat, score)
            synthqa_note = f"{synthqa_f1:.3f}" if synthqa_f1 is not None else "n/a"
            print(f"   synthqa_answerable_f1: {synthqa_note}{'  BEST' if is_best else ''}")
            print(f"   combined_score: {score:.3f}")
            if synthqa_f1 is not None and synthqa_f1 >= PUBLISHED_SYNTHQA_F1:
                print(
                    f" HUB_CANDIDATE  synthqa_f1={synthqa_f1:.3f} >= {PUBLISHED_SYNTHQA_F1:.3f}; "
                    "publish named revision only if rewrite/reformat samples clearly improved"
                )
            self._write_fixed_samples(live, tokenizer, phase_name, global_step, flat)
            append_eval_table(phase_name, global_step, flat, score, is_best)
            EVAL_JSONL.parent.mkdir(parents=True, exist_ok=True)
            with EVAL_JSONL.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "phase": phase_name,
                            "step": global_step,
                            "combined_score": score,
                            "best": is_best,
                            "metrics": {k: v for k, v in flat.items() if isinstance(v, (int, float))},
                        }
                    )
                    + "\n"
                )
            self._check_stop(phase_name, global_step, flat)
            return flat
        finally:
            live.config.reasoning_effort = previous

    def _synthqa_type_metrics(self, model, tokenizer) -> dict[str, float]:
        src = SYNTHQA_EVAL
        rows = load_task_rows(src, self.eval_example_cap, self.config.seed, "synthqa", holdout_ratio=0.0)
        prepared = []
        for row in rows:
            pairs = row_pairs(src, row)
            if not pairs:
                continue
            prepared.append((row, pairs[-1][0], pairs[-1][1]))
        if not prepared:
            return {}
        prompts = [p for _, p, _ in prepared]
        preds = _generate(model, tokenizer, prompts, 160, self.m_cfg.seq_len, self.device)
        by_type: dict[str, list[float]] = defaultdict(list)
        by_type_len: dict[str, list[int]] = defaultdict(list)
        lengths = []
        headline = []
        answered_f1 = []
        all_ans_f1 = []
        all_ans_abstain = []
        wrong = []
        for (row, _prompt, answer), pred in zip(prepared, preds):
            kind = str(row.get("type") or "qa")
            n_words = len(pred.split())
            lengths.append(n_words)
            by_type_len[kind].append(n_words)
            unanswerable = kind == "unanswerable" or is_abstention(answer)
            if unanswerable:
                continue
            _em, f1, _c = best_span_scores(pred, [answer])
            abstained = is_abstention(pred)
            by_type[kind].append(f1)
            all_ans_f1.append(f1)
            all_ans_abstain.append(1.0 if abstained else 0.0)
            if not abstained:
                answered_f1.append(f1)
            if f1 < 0.99 and len(wrong) < 5:
                question = str(row.get("question") or "")
                wrong.append((question, answer, pred, f1, abstained))
                _record_wrong("synthqa", question, answer, pred, f1, abstained)
            if kind != "json":
                headline.append(f1)
        for question, gold, pred, f1, abstained in wrong:
            print(
                f"   wrong [synthqa] f1={f1:.2f} abstain={abstained} "
                f"gold={gold[:80]!r} pred={pred[:80]!r}"
            )
        out: dict[str, float] = {}
        if all_ans_f1:
            out["synthqa/test/answerable_f1"] = sum(all_ans_f1) / len(all_ans_f1)
            out["synthqa/test/answerable_abstain"] = sum(all_ans_abstain) / len(all_ans_abstain)
        if answered_f1:
            out["synthqa/test/answerable_f1_answered"] = sum(answered_f1) / len(answered_f1)
        elif all_ans_f1:
            out["synthqa/test/answerable_f1_answered"] = 0.0
        for kind in ("boolean", "extraction", "qa", "summarization", "json"):
            scores = by_type.get(kind) or []
            if scores:
                out[f"synthqa/test/answerable_f1_{kind}"] = sum(scores) / len(scores)
                out[f"synthqa/test/support_{kind}"] = float(len(scores))
            kind_len = by_type_len.get(kind) or []
            if kind_len:
                out[f"synthqa/test/mean_pred_words_{kind}"] = sum(kind_len) / len(kind_len)
        if headline:
            out["synthqa/test/answerable_f1_no_json"] = sum(headline) / len(headline)
        if lengths:
            out["synthqa/test/mean_pred_words"] = sum(lengths) / len(lengths)
        return out

    def _squad_error_metrics(self, model, tokenizer) -> dict[str, float]:
        src = SQUAD_SPAN_EVAL
        rows = load_task_rows(src, self.eval_example_cap, self.config.seed, "squad", holdout_ratio=0.0)
        prepared = []
        for row in rows:
            pairs = row_pairs(src, row)
            if not pairs:
                continue
            prepared.append((row, pairs[-1][0], pairs[-1][1]))
        if not prepared:
            return {}
        prompts = [p for _, p, _ in prepared]
        preds = _generate(model, tokenizer, prompts, 64, self.m_cfg.seq_len, self.device)
        ans_f1 = []
        ans_abstain = []
        answered_f1 = []
        wrong = []
        for (row, _prompt, answer), pred in zip(prepared, preds):
            golds = list((row.get("answers") or {}).get("text") or [])
            if not golds:
                continue
            _em, f1, _c = best_span_scores(pred, golds)
            abstained = is_abstention(pred)
            ans_f1.append(f1)
            ans_abstain.append(1.0 if abstained else 0.0)
            if not abstained:
                answered_f1.append(f1)
            if f1 < 0.99 and len(wrong) < 5:
                question = str(row.get("question") or "")
                gold = golds[0]
                wrong.append((question, gold, pred, f1, abstained))
                _record_wrong("squad", question, gold, pred, f1, abstained)
        for question, gold, pred, f1, abstained in wrong:
            print(
                f"   wrong [squad] f1={f1:.2f} abstain={abstained} "
                f"gold={gold[:80]!r} pred={pred[:80]!r}"
            )
        out: dict[str, float] = {}
        if ans_f1:
            out["squad_v2/validation/answerable_f1"] = sum(ans_f1) / len(ans_f1)
            out["squad_v2/validation/answerable_abstain"] = sum(ans_abstain) / len(ans_abstain)
        if answered_f1:
            out["squad_v2/validation/answerable_f1_answered"] = sum(answered_f1) / len(answered_f1)
        elif ans_f1:
            out["squad_v2/validation/answerable_f1_answered"] = 0.0
        return out

    def _pairs_for_eval(self, src, cap: int, holdout_ratio: float) -> list[tuple[str, str]]:
        rows = load_task_rows(src, cap, self.config.seed, source_key(src), holdout_ratio=holdout_ratio)
        pairs = []
        for row in rows:
            rendered = row_pairs(src, row)
            if rendered:
                pairs.append(rendered[-1])
            if len(pairs) >= cap:
                break
        return pairs

    def _writing_eval_items(self, src, cap: int, holdout_ratio: float) -> list[tuple[str, str, str]]:
        rows = load_task_rows(src, cap, self.config.seed, source_key(src), holdout_ratio=holdout_ratio)
        items = []
        for row in rows:
            rendered = row_pairs(src, row)
            if not rendered:
                continue
            prompt, gold = rendered[-1]
            items.append((prompt, gold, writing_source_text(row)))
            if len(items) >= cap:
                break
        return items

    def _writing_metrics(self, model, tokenizer) -> dict[str, float]:
        print(" scorer has no ROUGE-L; reporting local LCS F1 on summarize/rewrite holdout")
        out: dict[str, float] = {}
        families = (
            ("smoltalk/smol-summarize/train", SUMMARIZE_EVAL, 0.0, "summarize"),
            ("smoltalk/smol-rewrite/train", REWRITE_EVAL, 0.0, "rewrite"),
            ("Explore_Instruct_Rewriting_32k/train", EXPLORE_EVAL, 0.0, "explore"),
        )
        for prefix, src, holdout, kind in families:
            items = self._writing_eval_items(src, 48, holdout)
            if not items:
                continue
            preds = _generate(model, tokenizer, [p for p, _, _ in items], 160, self.m_cfg.seq_len, self.device)
            rouge = [rouge_l_f1(pred, gold) for pred, (_, gold, _) in zip(preds, items)]
            words = [len(pred.split()) for pred in preds]
            gold_words = [max(len(gold.split()), 1) for _, gold, _ in items]
            refusals = [1.0 if is_writing_refusal(pred) else 0.0 for pred in preds]
            out[f"{prefix}/rouge_l"] = sum(rouge) / len(rouge)
            out[f"{prefix}/mean_pred_words"] = sum(words) / len(words)
            out[f"{prefix}/mean_gold_words"] = sum(gold_words) / len(gold_words)
            out[f"{prefix}/pred_gold_len_ratio"] = (sum(words) / len(words)) / (sum(gold_words) / len(gold_words))
            out[f"{prefix}/writing_abstain"] = sum(refusals) / len(refusals)
            copies = [
                1.0 if is_copy_input(pred, source, gold) else 0.0
                for pred, (_, gold, source) in zip(preds, items)
            ]
            out[f"{prefix}/copy_input"] = sum(copies) / len(copies)
            from teapottrainer.metrics import token_f1 as _token_f1
            gold_copies = [
                1.0 if (source and _token_f1(gold, source) >= 0.80) else 0.0
                for _, gold, source in items
            ]
            pred_near = [
                1.0 if (source and _token_f1(pred, source) >= 0.80) else 0.0
                for pred, (_, _, source) in zip(preds, items)
            ]
            out[f"{prefix}/gold_copy_input"] = sum(gold_copies) / len(gold_copies)
            out[f"{prefix}/pred_copy_input_f1"] = sum(pred_near) / len(pred_near)
            refused_n = int(sum(refusals))
            copy_n = int(sum(copies))
            print(
                f"   writing [{kind}] n={len(preds)} abstain={out[f'{prefix}/writing_abstain']:.3f} "
                f"({refused_n}) copy_input={out[f'{prefix}/copy_input']:.3f} ({copy_n}) "
                f"len_ratio={out[f'{prefix}/pred_gold_len_ratio']:.2f}"
            )
            shown = 0
            for pred, (_, gold, source) in zip(preds, items):
                if shown >= 3:
                    break
                if is_writing_refusal(pred) or is_copy_input(pred, source, gold):
                    print(
                        f"   writing-bad [{kind}] gold={gold[:80]!r} pred={pred[:80]!r} "
                        f"source={source[:60]!r}"
                    )
                    shown += 1
        return out

    def _family_lengths(self, model, tokenizer) -> dict[str, float]:
        out: dict[str, float] = {}
        families = (
            ("squad_v2/validation", SQUAD_SPAN_EVAL, 0.0),
        )
        for prefix, src, holdout in families:
            pairs = self._pairs_for_eval(src, 24, holdout)
            if not pairs:
                continue
            preds = _generate(model, tokenizer, [p for p, _ in pairs], 80, self.m_cfg.seq_len, self.device)
            words = [len(pred.split()) for pred in preds]
            out[f"{prefix}/mean_pred_words"] = sum(words) / len(words)
        return out

    def _write_fixed_samples(
        self, model, tokenizer, phase_name: str, step: int, flat: dict[str, float] | None = None
    ) -> None:
        prompts = []
        for spec in FIXED_SAMPLES:
            if spec.get("kind") == "chat":
                messages = []
                if spec.get("system"):
                    messages.append({"role": "system", "content": spec["system"]})
                messages.append({"role": "user", "content": spec["user"]})
                prompts.append(render_prompt(messages))
            else:
                user = f"Context:\n{spec['context']}\n\nQuestion: {spec['question']}"
                prompts.append(
                    render_prompt(
                        [
                            {"role": "system", "content": spec["system"]},
                            {"role": "user", "content": user},
                        ]
                    )
                )
        preds = _generate(model, tokenizer, prompts, 80, self.m_cfg.seq_len, self.device)
        dumped = []
        SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SAMPLES_PATH.open("a", encoding="utf-8") as handle:
            for spec, pred in zip(FIXED_SAMPLES, preds):
                row = {
                    "phase": phase_name,
                    "step": step,
                    "name": spec["name"],
                    "gold": spec["gold"],
                    "pred": pred,
                    "abstain": is_abstention(pred),
                }
                dumped.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"   sample [{spec['name']}] gold={spec['gold'][:80]!r} pred={pred[:80]!r}")
        append_rewrite_samples(phase_name, step, flat or {}, dumped)

    def _check_stop(self, phase_name: str, step: int, flat: dict[str, float]) -> None:
        history = getattr(self, "_val_history", [])
        prev = history[-1] if history else None
        reasons = collapse_reasons(flat, prev, history)
        if prev:
            f1_now = flat.get("synthqa/test/answerable_f1_no_json", flat.get("synthqa/test/answerable_f1"))
            f1_prev = prev.get("synthqa/test/answerable_f1_no_json", prev.get("synthqa/test/answerable_f1"))
            squad_now = flat.get("squad_v2/validation/answerable_f1")
            squad_prev = prev.get("squad_v2/validation/answerable_f1")
            len_now = flat.get("smoltalk/smol-summarize/train/mean_pred_words")
            len_prev = prev.get("smoltalk/smol-summarize/train/mean_pred_words")
            f1_drop = (
                (f1_now is not None and f1_prev is not None and f1_now < f1_prev)
                or (squad_now is not None and squad_prev is not None and squad_now < squad_prev)
            )
            longer = len_now is not None and len_prev is not None and len_now > len_prev
            if f1_drop and longer:
                print(
                    " VAL_WARN  SQuAD/SynthQA F1 fell while summarize/rewrite length grew; "
                    "cut summarize/rewrite before anything else"
                )
        history.append(dict(flat))
        self._val_history = history
        report = {
            key: float(flat[key])
            for key in (
                "synthqa/test/loss",
                "synthqa/test/answerable_f1",
                "synthqa/test/answerable_f1_no_json",
                "synthqa/test/answerable_f1_boolean",
                "synthqa/test/answerable_f1_extraction",
                "synthqa/test/answerable_f1_qa",
                "synthqa/test/answerable_f1_summarization",
                "synthqa/test/answerable_f1_json",
                "synthqa/test/answerable_abstain",
                "synthqa/test/unanswerable_abstain",
                "synthqa/test/answerable_f1_answered",
                "squad_v2/validation/loss",
                "squad_v2/validation/answerable_f1",
                "squad_v2/validation/answerable_em",
                "squad_v2/validation/answerable_abstain",
                "squad_v2/validation/unanswerable_abstain",
                "squad_v2/validation/answerable_f1_answered",
                "hotpot_qa/distractor/validation/loss",
                "hotpot_qa/distractor/validation/em",
                "hotpot_qa/distractor/validation/f1",
                "teapot-chat/train/loss",
                "teapot-chat/train/chat_f1",
                "ultrachat_200k/test_sft/loss",
                "smoltalk/smol-summarize/train/loss",
                "smoltalk/smol-rewrite/train/loss",
                "Explore_Instruct_Rewriting_32k/train/loss",
                "smoltalk/smol-summarize/train/rouge_l",
                "smoltalk/smol-rewrite/train/rouge_l",
                "Explore_Instruct_Rewriting_32k/train/rouge_l",
                "smoltalk/smol-summarize/train/writing_abstain",
                "smoltalk/smol-rewrite/train/writing_abstain",
                "Explore_Instruct_Rewriting_32k/train/writing_abstain",
                "smoltalk/smol-summarize/train/copy_input",
                "smoltalk/smol-rewrite/train/copy_input",
                "Explore_Instruct_Rewriting_32k/train/copy_input",
                "Explore_Instruct_Rewriting_32k/train/gold_copy_input",
                "Explore_Instruct_Rewriting_32k/train/pred_copy_input_f1",
                "smoltalk/smol-rewrite/train/pred_gold_len_ratio",
                "synthqa/test/mean_pred_words",
                "smoltalk/smol-summarize/train/mean_pred_words",
                "smoltalk/smol-rewrite/train/mean_pred_words",
                "Explore_Instruct_Rewriting_32k/train/mean_pred_words",
                "combined_score",
            )
            if key in flat
        }
        print(f" VAL_REPORT  {phase_name}  step {step}  {json.dumps(report)}")
        if reasons:
            payload = {"phase": phase_name, "step": step, "reasons": reasons, "metrics": report}
            COLLAPSE_PATH.parent.mkdir(parents=True, exist_ok=True)
            COLLAPSE_PATH.write_text(json.dumps(payload, indent=2) + "\n")
            print(f" VAL_WARN  overnight keep-best; not stopping  {'; '.join(reasons)}")

    def _maybe_save_best_combined(self, model, tokenizer, phase_name: str, step: int, flat: dict, score: float) -> bool:
        allowed, reason = best_checkpoint_allowed(flat)
        if not allowed:
            print(f" skip sft_best_combined: {reason}")
            return False
        synthqa_f1 = synthqa_answerable_f1(flat)
        assert synthqa_f1 is not None
        best = getattr(self, "_best_synthqa_f1", None)
        if best is not None and synthqa_f1 < best:
            return False
        self._best_synthqa_f1 = synthqa_f1
        self._best_combined_score = score
        directory = str(Path(self.output_dir) / "checkpoints" / "sft_best_combined")
        self._save_chat = True
        self._save_weights(model, tokenizer, directory)
        payload = {
            "phase": phase_name,
            "step": step,
            "synthqa_answerable_f1": synthqa_f1,
            "combined_score": score,
            "metrics": {key: value for key, value in flat.items() if isinstance(value, (int, float))},
        }
        Path(directory, "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f" saved best SynthQA-F1 checkpoint ({synthqa_f1:.3f}) to {directory}")
        if explore_copy_flagged(flat):
            copy = flat.get("Explore_Instruct_Rewriting_32k/train/copy_input")
            gold = flat.get("Explore_Instruct_Rewriting_32k/train/gold_copy_input", 0.042)
            print(
                f" FLAG  Explore copy {float(copy):.3f} vs gold {float(gold):.3f} "
                f"(slack {EXPLORE_COPY_SLACK:.2f}); do not deliver this ckpt as best without review"
            )
        return True


def build_config() -> TrainingConfig:
    checkpoints = CheckpointRule(every_tokens=EVAL_EVERY_TOKENS, every_percent=100.0)
    supervised = TrainingPhase(
        name="sft",
        token_budget=TOKEN_BUDGET,
        datasets=_mix_datasets(),
        eval_datasets=[
            DatasetSpec(source=SYNTHQA_EVAL, target_tokens=200_000),
            DatasetSpec(source=SQUAD_SPAN_EVAL, target_tokens=200_000),
            DatasetSpec(source=SUMMARIZE_EVAL, target_tokens=200_000),
            DatasetSpec(source=REWRITE_EVAL, target_tokens=200_000),
            DatasetSpec(source=EXPLORE_EVAL, target_tokens=200_000),
        ],
        lr=PEAK_LR,
        compile=False,
        checkpoint=checkpoints,
        before_batch=[set_reasoning_effort_userinstr_r1, freeze_embedder_userinstr_r1],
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
        lr=PEAK_LR,
        compile=False,
        weight_decay=0.1,
        eval_every_tokens=EVAL_EVERY_TOKENS,
        eval_every_percent=100.0,
    )


def report_all_fit() -> int:
    stats = [
        family_fit_stats(REWRITE_FIT, "smol-rewrite", cap=200),
        family_fit_stats(SUMMARIZE_FIT, "smol-summarize", cap=120),
        family_fit_stats(EXPLORE_REWRITE, "Explore-Instruct", cap=200),
        family_fit_stats(EXPLORE_REFORMAT, "Explore-reformat", cap=120),
        family_fit_stats(SYNTHQA_JSON, "SynthQA-json", cap=120),
        family_fit_stats(SQUAD_JSON_EXTRACT, "SQuAD-json", cap=80),
        family_fit_stats(SYNTHQA_REPLAY, "SynthQA-replay", cap=120),
    ]
    overflow = sum(item["overflow"] for item in stats)
    print(f" overflow_total={overflow} fit_skips={_FIT_SKIPS}")
    return overflow


def score_writing_checkpoint(ckpt: str, cap: int = 48, device: str = "cpu") -> dict[str, float]:
    """Sidecar writing-refusal / copy-input rates. Does not touch the live trainer."""
    import torch
    from transformers import AutoTokenizer
    from teapottrainer.chat_formats import push_chat_format

    push_chat_format("smollm")
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    set_tokenizer(tokenizer)
    model = TeapotForCausalLM.from_pretrained(ckpt)
    model.to(device)
    model.eval()
    cache_eval_holdouts()
    out: dict[str, float] = {}
    families = (
        ("smoltalk/smol-summarize/train", SUMMARIZE_EVAL, "summarize"),
        ("smoltalk/smol-rewrite/train", REWRITE_EVAL, "rewrite"),
        ("Explore_Instruct_Rewriting_32k/train", EXPLORE_EVAL, "explore"),
    )
    for prefix, src, kind in families:
        rows = load_task_rows(src, cap, 42, source_key(src), holdout_ratio=0.0)
        items = []
        for row in rows:
            rendered = row_pairs(src, row)
            if not rendered:
                continue
            prompt, gold = rendered[-1]
            items.append((prompt, gold, writing_source_text(row)))
            if len(items) >= cap:
                break
        if not items:
            continue
        preds = []
        batch = 4
        for start in range(0, len(items), batch):
            chunk = items[start : start + batch]
            preds.extend(_generate(model, tokenizer, [p for p, _, _ in chunk], 160, SEQ_LEN, device))
        gold_words = [max(len(gold.split()), 1) for _, gold, _ in items]
        pred_words = [len(pred.split()) for pred in preds]
        refusals = [1.0 if is_writing_refusal(pred) else 0.0 for pred in preds]
        copies = [1.0 if is_copy_input(pred, source, gold) else 0.0 for pred, (_, gold, source) in zip(preds, items)]
        out[f"{prefix}/writing_abstain"] = sum(refusals) / len(refusals)
        out[f"{prefix}/copy_input"] = sum(copies) / len(copies)
        out[f"{prefix}/mean_pred_words"] = sum(pred_words) / len(pred_words)
        out[f"{prefix}/mean_gold_words"] = sum(gold_words) / len(gold_words)
        out[f"{prefix}/pred_gold_len_ratio"] = out[f"{prefix}/mean_pred_words"] / out[f"{prefix}/mean_gold_words"]
        print(
            f" writing [{kind}] n={len(preds)} abstain={out[f'{prefix}/writing_abstain']:.3f} "
            f"copy_input={out[f'{prefix}/copy_input']:.3f} len_ratio={out[f'{prefix}/pred_gold_len_ratio']:.2f} "
            f"pred_words={out[f'{prefix}/mean_pred_words']:.1f} gold_words={out[f'{prefix}/mean_gold_words']:.1f}"
        )
        shown = 0
        for pred, (_, gold, source) in zip(preds, items):
            if shown >= 3:
                break
            if is_writing_refusal(pred) or is_copy_input(pred, source, gold):
                print(f"  bad [{kind}] gold={gold[:80]!r} pred={pred[:80]!r}")
                shown += 1
    print(" WRITING_HOLDOUT", json.dumps(out))
    return out


def main():
    from transformers import AutoTokenizer
    from teapottrainer.chat_formats import push_chat_format

    push_chat_format("smollm")
    tokenizer = AutoTokenizer.from_pretrained(INIT_FROM, trust_remote_code=True)
    set_tokenizer(tokenizer)
    print(
        " Retriever: teapotembedding cosine pack_messages on overflowing UltraChat; "
        "this repo has no pack_top_k=32 and no recency slope. This run freezes the "
        "embedder and keeps every example in 2048, so retrieval_loss is skipped."
    )
    cache_eval_holdouts()
    lock_mix(tokenizer)
    overflow = report_all_fit()
    if overflow:
        print(f" WARNING overflow={overflow} (expected 0)")
    reset_mixture_length_stats()
    config = build_config()
    trainer = CleanSftTrainer(config=config)
    trainer.eval_example_cap = 400
    trainer.lm_eval_batches = 48
    trainer._best_synthqa_f1 = PRIOR_BEST_SYNTHQA_F1
    trainer.train(fresh=True)


if __name__ == "__main__":
    main()
