"""In-context QnA in three prompt shapes, plus the row rules that go with them.

The three shapes the model sees context in:

* ``tool``: every context chunk is its own ``{"role": "tool"}`` message, then the
  question as the user turn. This is how a search tool feeds snippets.
* ``separate``: the whole context is one user message, the question a second one.
* ``inline``: context and question share one user message
  (``Context:\\n...\\n\\nQuestion: ...``). This is the historical shape.

Everything here is pure text in, text out. No tokenizer, no dataset download.
"""

from __future__ import annotations

import hashlib
import random
import re
import string
from typing import Iterable

from .metrics import is_abstention, token_f1

CONTEXT_FORMATS = ("tool", "separate", "inline")
DEFAULT_FORMAT_SHARES = {"tool": 0.40, "separate": 0.25, "inline": 0.35}

CHUNK_CHARS = 900
SNIPPET_CHUNK_CHARS = 700


def stable01(key: str) -> float:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def keyed_rng(key: str) -> random.Random:
    return random.Random(hashlib.md5(key.encode("utf-8")).hexdigest())


def pick_format(key: str, shares: dict[str, float] | None = None) -> str:
    shares = shares or DEFAULT_FORMAT_SHARES
    total = sum(max(v, 0.0) for v in shares.values())
    if total <= 0:
        raise ValueError("format shares must be positive")
    point = stable01("fmt|" + key) * total
    acc = 0.0
    last = CONTEXT_FORMATS[-1]
    for name in CONTEXT_FORMATS:
        weight = max(shares.get(name, 0.0), 0.0)
        if weight <= 0:
            continue
        last = name
        acc += weight
        if point < acc:
            return name
    return last


# ---------------------------------------------------------------------------
# Chunking


_HEADING_RE = re.compile(
    r"^\s*(?:\*\*[^*\n]{1,80}\*\*:?|#{1,6}\s+[^\n]{1,80}|[^\n.!?]{1,60}:)\s*$"
)


def _is_heading(paragraph: str) -> bool:
    return "\n" not in paragraph.strip() and bool(_HEADING_RE.match(paragraph))


def split_paragraphs(text: str) -> list[str]:
    """Blank-line paragraphs. A heading-only paragraph is glued to the next one."""
    parts = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    out: list[str] = []
    pending = ""
    for part in parts:
        if _is_heading(part):
            pending = f"{pending}\n{part}".strip() if pending else part
            continue
        out.append(f"{pending}\n{part}" if pending else part)
        pending = ""
    if pending:
        if out:
            out[-1] = f"{out[-1]}\n{pending}"
        else:
            out.append(pending)
    return out


def group_chunks(parts: Iterable[str], max_chars: int = CHUNK_CHARS, sep: str = "\n\n") -> list[str]:
    """Greedy merge of consecutive parts up to ``max_chars``. A long part stays whole."""
    chunks: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not current:
            current = part
        elif len(current) + len(sep) + len(part) <= max_chars:
            current = current + sep + part
        else:
            chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks


def document_chunks(text: str, max_chars: int = CHUNK_CHARS) -> list[str]:
    """SynthQA-style documents: paragraph chunks, headings kept with their body."""
    return group_chunks(split_paragraphs(text), max_chars=max_chars)


def snippet_chunks(text: str, max_chars: int = SNIPPET_CHUNK_CHARS) -> list[str]:
    """Search-snippet contexts (teapot-chat): one line is one snippet."""
    if re.search(r"\n\s*\n", text or ""):
        return document_chunks(text, max_chars=max_chars)
    lines = [line.strip() for line in (text or "").split("\n") if line.strip()]
    return group_chunks(lines, max_chars=max_chars, sep="\n")


def hotpot_blocks(row: dict) -> tuple[list[str], list[str]]:
    """``(supporting, distractors)`` paragraphs, each ``title\\nbody``."""
    context = row.get("context") or {}
    titles = list(context.get("title") or [])
    sentences = list(context.get("sentences") or [])
    support = {
        title
        for title in (row.get("supporting_facts") or {}).get("title") or []
        if isinstance(title, str)
    }
    supporting: list[str] = []
    distractors: list[str] = []
    for title, sents in zip(titles, sentences):
        body = " ".join(s.strip() for s in sents if isinstance(s, str)).strip()
        block = f"{title}\n{body}".strip()
        if not body:
            continue
        (supporting if title in support else distractors).append(block)
    return supporting, distractors


# ---------------------------------------------------------------------------
# Messages


def join_chunks(chunks: Iterable[str]) -> str:
    return "\n\n".join(c.strip() for c in chunks if c and c.strip())


def qa_messages(system: str, chunks: list[str], question: str, fmt: str) -> list[dict]:
    """Role messages for one QnA prompt. The answer is not included."""
    if fmt not in CONTEXT_FORMATS:
        raise ValueError(f"unknown context format {fmt!r}")
    question = (question or "").strip()
    chunks = [c.strip() for c in chunks or [] if c and c.strip()]
    messages: list[dict] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system.strip()})
    if not chunks:
        messages.append({"role": "user", "content": question})
        return messages
    if fmt == "tool":
        messages.extend({"role": "tool", "content": chunk} for chunk in chunks)
        messages.append({"role": "user", "content": question})
    elif fmt == "separate":
        messages.append({"role": "user", "content": f"Context:\n{join_chunks(chunks)}"})
        messages.append({"role": "user", "content": question})
    else:
        messages.append({"role": "user", "content": f"Context:\n{join_chunks(chunks)}\n\nQuestion: {question}"})
    return messages


def order_documents(gold: list[str], others: list[list[str]], key: str) -> list[str]:
    """Flatten gold and distractor documents in a keyed order. Chunks of one document stay together."""
    docs = [list(gold)] + [list(doc) for doc in others if doc]
    rng = keyed_rng("order|" + key)
    rng.shuffle(docs)
    return [chunk for doc in docs for chunk in doc]


# ---------------------------------------------------------------------------
# Question noise (typos, lowercase, missing "?")


_WORD_RE = re.compile(r"[A-Za-z]{4,}")


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)
    op = rng.randrange(3)
    if op == 0:
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if op == 1:
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


def noisy_question(question: str, key: str, rate: float = 0.20) -> str:
    """Search-box version of ``question`` on a keyed ``rate`` share of rows. Gold stays unchanged."""
    question = (question or "").strip()
    if not question or stable01("noise|" + key) >= rate:
        return question
    rng = keyed_rng("noise-ops|" + key)
    out = question
    ops = rng.sample(("typo", "lower", "drop_q"), k=rng.choice((1, 2)))
    if "typo" in ops:
        words = [m for m in _WORD_RE.finditer(out) if m.group(0).islower()]
        if words:
            m = words[rng.randrange(len(words))]
            out = out[: m.start()] + _typo(m.group(0), rng) + out[m.end() :]
    if "lower" in ops:
        out = out.lower()
    if "drop_q" in ops:
        out = out.rstrip().rstrip("?").rstrip()
    return out or question


# ---------------------------------------------------------------------------
# Gold checks


def _first_sentence(text: str) -> str:
    text = (text or "").strip()
    match = re.match(r"(.+?[.?!])(\s|$)", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def _norm_words(text: str) -> list[str]:
    text = (text or "").lower()
    text = "".join(" " if ch in string.punctuation else ch for ch in text)
    return text.split()


def echoes_question(question: str, answer: str) -> bool:
    """Answer opens by repeating the question instead of answering it."""
    q = _norm_words(question)
    if len(q) < 2:
        return False
    first = _first_sentence(answer)
    if first.endswith("?") and token_f1(first, question) >= 0.6:
        return True
    a = _norm_words(answer)
    return len(q) >= 3 and a[: len(q)] == q


def looks_json(text: str) -> bool:
    stripped = (text or "").strip()
    return stripped[:1] in {"{", "["} or bool(re.search(r"\{\s*\"?[A-Za-z_ ]+\"?\s*:", stripped))


_LABEL_RE = re.compile(r"^\s*(true|false|yes|no)\b\s*[.!]?\s*$", re.IGNORECASE)
_LABEL_PREFIX_RE = re.compile(r"^\s*(true|false|yes|no)\b", re.IGNORECASE)


def boolean_label(answer: str, allow_explanation: bool = False) -> str | None:
    """``true`` / ``false`` / ``yes`` / ``no`` when the gold is that label."""
    pattern = _LABEL_PREFIX_RE if allow_explanation else _LABEL_RE
    match = pattern.match(answer or "")
    return match.group(1).lower() if match else None


def boolean_template(question: str) -> str:
    """``tf`` for True/False prompts, ``yn`` otherwise."""
    return "tf" if re.search(r"(?i)\btrue\s+or\s+false\b|\(true/false\)|true/false", question or "") else "yn"


def canonical_label(label: str, template: str) -> str:
    if template == "tf":
        return "TRUE" if label in {"true", "yes"} else "FALSE"
    return "Yes" if label in {"true", "yes"} else "No"


def balance_copies(label: str, counts: dict[str, int], key: str) -> int:
    """How many times a row of ``label`` is emitted so labels come out equal.

    The majority label is kept once. A minority label is emitted
    ``max/count`` times in expectation (floor plus a keyed coin for the rest).
    """
    present = {k: v for k, v in counts.items() if v > 0}
    if label not in present:
        return 1
    ratio = max(present.values()) / present[label]
    whole = int(ratio)
    frac = ratio - whole
    return whole + (1 if stable01("bal|" + key) < frac else 0)


_SHORT_ASK_RE = re.compile(
    r"(?i)\b(provide only|only (?:output|provide|give|return|the)|one[- ]word|just the|"
    r"answer only|extract)\b"
)


def asks_short_answer(question: str) -> bool:
    return bool(_SHORT_ASK_RE.search(question or ""))


SHORT_ANSWER_MAX_WORDS = 6

SHORT_ASK_TEMPLATES = (
    "{q} (Provide only the answer)",
    "{q} Provide only the answer.",
    "Extract the answer: {q}",
    "{q} (One-word or short answer only)",
    "Output only the answer. {q}",
)


def short_ask(question: str, key: str) -> str:
    rng = keyed_rng("short|" + key)
    template = SHORT_ASK_TEMPLATES[rng.randrange(len(SHORT_ASK_TEMPLATES))]
    return template.format(q=(question or "").strip())


def synthqa_row_kind(row: dict) -> str | None:
    """Clean SynthQA type for training, or None to drop the row.

    ``unanswerable`` covers refusal golds in any type. JSON is dropped wherever
    it shows up (type, question or gold). An ``extraction`` row whose gold is a
    sentence and whose question does not ask for a short answer is sentence QA.
    A ``boolean`` row whose gold is not a label is sentence QA too.
    """
    kind = str(row.get("type") or "qa")
    question = str(row.get("question") or "")
    answer = str(row.get("answer") or "").strip()
    if kind == "json" or looks_json(answer) or re.search(r"(?i)\bjson\b", question):
        return None
    if kind == "unanswerable" or not answer or is_abstention(answer):
        return "unanswerable"
    if kind == "boolean":
        return "boolean" if boolean_label(answer) else "qa"
    if kind == "extraction":
        n_words = len(answer.split())
        if asks_short_answer(question):
            return "extraction" if n_words <= SHORT_ANSWER_MAX_WORDS else None
        return "extraction" if n_words <= SHORT_ANSWER_MAX_WORDS else "qa"
    if kind in {"qa", "summarization"}:
        return kind
    return "qa"


def answer_chunk_index(chunks: list[str], answer: str) -> int | None:
    """Index of the only chunk that holds ``answer`` verbatim (case-insensitive)."""
    needle = (answer or "").strip().lower()
    if len(needle) < 2:
        return None
    hits = [i for i, chunk in enumerate(chunks) if needle in chunk.lower()]
    return hits[0] if len(hits) == 1 else None


def normalized_query(text: str) -> str:
    return " ".join(_norm_words(text))


def in_group_holdout(group_key: str, ratio: float, salt: str = "dev") -> bool:
    """Grouped split: every row sharing ``group_key`` lands on the same side."""
    return stable01(f"{salt}|{group_key}") < ratio
