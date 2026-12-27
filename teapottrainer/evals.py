"""Held-out evals for assistant, tool, and RAG behavior.

A dataset's ``metric`` selects the scorer. When it is unset, the dataset name
and subset still decide, so older sources keep their eval. Generation is
greedy. Loss is reported beside the task scores, not instead of them.
"""

from __future__ import annotations

import random
from collections import defaultdict

import torch

from .chat_formats import extra_stop_ids
from .datasets import DatasetSourceConfig, encode_pair, holdout_membership, open_dataset, row_pairs
from .formatting import ABSTAIN_TEXT, NO_REFERENCE, multiple_choice_view
from .ifeval import score_ifeval
from .metrics import (
    best_span_scores,
    classify_decision,
    constraint_checks,
    extract_tool_calls,
    is_abstention,
    score_bfcl,
    score_constraints,
    score_gsm,
    score_tool_prediction,
    token_f1,
)


def task_kind(src: DatasetSourceConfig) -> str:
    metric = getattr(src, "metric", None)
    if metric:
        return str(metric)
    name = (src.name or "").lower()
    subset = (src.subset or "").lower()
    if "berkeley-function-calling" in name or "berkeley_function_calling" in name:
        return "bfcl"
    if "hermes-function-calling" in name or "hermes_function_calling" in name:
        return "tools"
    if "ai2_arc" in name or "hellaswag" in name or "piqa" in name or "winogrande" in name:
        return "choice"
    if "coqa" in name:
        return "coqa"
    if name == "drop" or name.endswith("/drop"):
        return "drop"
    if "ifeval" in name:
        return "ifeval"
    if "mt_bench" in name:
        return "mtbench"
    if "alpaca_eval" in name:
        return "alpaca"
    if "arena-hard" in name or "arena_hard" in name:
        return "arena"
    if "when2call" in name:
        return "when2call"
    if "squad" in name:
        return "squad"
    if "hotpot" in name:
        return "hotpot"
    if name == "gsm8k" or name.endswith("/gsm8k"):
        return "gsm8k"
    if "synthqa" in name:
        return "synthqa"
    if "teapot-chat" in name or "teapot_chat" in name:
        return "chat"
    if "chartqa" in name:
        return "chartqa"
    if "textvqa" in name:
        return "textvqa"
    if "coco" in name and "caption" in (subset or name):
        return "coco"
    if metric in {"chartqa", "textvqa", "coco", "vqa"}:
        return str(metric)
    if "apigen" in subset:
        return "tools"
    if "constraint" in subset:
        return "constraints"
    if src.is_sft:
        return "sft_loss"
    return "lm"


def source_key(src: DatasetSourceConfig) -> str:
    bits = [src.name.split("/")[-1]]
    if src.subset:
        bits.append(src.subset)
    bits.append(src.split)
    return "/".join(bits)


def _last_user(row: dict) -> str:
    users = [
        (message.get("content") or "")
        for message in (row.get("messages") or [])
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ]
    return users[-1] if users else ""


def _stratified(groups: dict[str, list], n: int, rng: random.Random) -> list:
    keys = [key for key, rows in groups.items() if rows]
    if not keys:
        return []
    rng.shuffle(keys)
    picked: list = []
    pools = {key: rows[:] for key, rows in groups.items() if rows}
    for rows in pools.values():
        rng.shuffle(rows)
    while len(picked) < n and any(pools.values()):
        for key in keys:
            if pools.get(key):
                picked.append(pools[key].pop())
                if len(picked) >= n:
                    break
    return picked


# A full run scores the same slice many times. Keep the rows so Hotpot and
# SQuAD are not reloaded from disk at every checkpoint.
_ROW_CACHE: dict[tuple, list[dict]] = {}


def load_task_rows(
    src: DatasetSourceConfig,
    n: int,
    seed: int,
    kind: str,
    holdout_ratio: float = 0.05,
) -> list[dict]:
    """Load a small, class-balanced slice of an eval split."""
    if kind == "lm" or n <= 0:
        return []
    key = (src.name, src.subset or "", src.split or "", int(n), int(seed), kind, float(holdout_ratio))
    cached = _ROW_CACHE.get(key)
    if cached is not None:
        return cached
    dataset = open_dataset(src, streaming=False)
    rows = list(dataset)
    if src.split == "train" and holdout_ratio > 0:
        held = []
        for row in rows:
            pairs = row_pairs(src, row)
            if not pairs:
                continue
            marker = pairs[-1][0] + "\n" + pairs[-1][1]
            if holdout_membership(marker, holdout_ratio, seed):
                held.append(row)
        rows = held
    rng = random.Random(seed)
    if kind == "when2call" and rows and "correct_answer" in rows[0]:
        groups = defaultdict(list)
        for row in rows:
            groups[str(row.get("correct_answer"))].append(row)
        picked = _stratified(groups, n, rng)
        _ROW_CACHE[key] = picked
        return picked
    if kind == "squad":
        groups = {"answerable": [], "unanswerable": []}
        for row in rows:
            texts = (row.get("answers") or {}).get("text") or []
            groups["answerable" if texts else "unanswerable"].append(row)
        picked = _stratified(groups, n, rng)
        _ROW_CACHE[key] = picked
        return picked
    if kind == "synthqa":
        groups = defaultdict(list)
        for row in rows:
            groups[str(row.get("type") or "qa")].append(row)
        picked = _stratified(groups, n, rng)
        _ROW_CACHE[key] = picked
        return picked
    if kind == "tools":
        groups = {"call": [], "refuse": []}
        for row in rows:
            pairs = row_pairs(src, row)
            gold = pairs[-1][1] if pairs else ""
            groups["call" if extract_tool_calls(gold) else "refuse"].append(row)
        picked = _stratified(groups, n, rng)
        _ROW_CACHE[key] = picked
        return picked
    rng.shuffle(rows)
    picked = rows[:n]
    _ROW_CACHE[key] = picked
    return picked


def generation_stop_ids(tokenizer) -> dict:
    """Stop on the tokenizer end token, not the architecture default.

    A supervised chat format adds its own stop id when that string is already
    one vocabulary token. Pretrain packing does not use this.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0
    kwargs = {"pad_token_id": pad_id}
    stop_ids = []
    if eos_id is not None:
        stop_ids.append(eos_id)
    for token_id in extra_stop_ids(tokenizer):
        if token_id not in stop_ids:
            stop_ids.append(token_id)
    if len(stop_ids) == 1:
        kwargs["eos_token_id"] = stop_ids[0]
    elif stop_ids:
        kwargs["eos_token_id"] = stop_ids
    return kwargs


def _generate(model, tokenizer, prompts: list[str], max_new: int, seq_len: int, device) -> list[str]:
    if not prompts:
        return []
    room = max(8, seq_len - max_new)
    encoded = [tokenizer.encode(prompt, add_special_tokens=False)[-room:] for prompt in prompts]
    width = max(len(ids) for ids in encoded)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0
    input_ids = []
    attention = []
    for ids in encoded:
        pad = width - len(ids)
        input_ids.append([pad_id] * pad + ids)
        attention.append([0] * pad + [1] * len(ids))
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device)
    mask_tensor = torch.tensor(attention, dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    previous_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_tensor,
            attention_mask=mask_tensor,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            **generation_stop_ids(tokenizer),
        )
    model.config.use_cache = previous_cache
    if was_training:
        model.train()
    texts = []
    for row in generated:
        texts.append(tokenizer.decode(row[width:], skip_special_tokens=True).strip())
    return texts


def _generate_vision(model, tokenizer, prepared: list, max_new: int, device) -> list[str]:
    """One image+prompt at a time through ``TeapotVLForCausalLM`` multimodal generate."""
    from .formatting import IMAGE_ROW_KEY, IMAGE_TOKEN

    was_training = model.training
    model.eval()
    if hasattr(model, "ensure_image_token"):
        model.ensure_image_token(tokenizer)
    texts: list[str] = []
    with torch.no_grad():
        for row, prompt, _answer in prepared:
            image = row.get(IMAGE_ROW_KEY) or row.get("image")
            if image is None or not hasattr(model, "generate_from_messages"):
                # Fall back to text-only decode of the already-rendered prompt.
                encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
                out = model.generate(
                    input_ids=encoded["input_ids"].to(device),
                    attention_mask=encoded["attention_mask"].to(device),
                    max_new_tokens=max_new,
                    do_sample=False,
                    **generation_stop_ids(tokenizer),
                )
                prompt_len = encoded["input_ids"].shape[1]
                texts.append(tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip())
                continue
            # Rebuild as HF multimodal messages so generate matches the public API.
            user_text = prompt
            # Prefer the human question when present.
            question = str(row.get("question") or row.get("query") or "").strip()
            if question:
                user_text = question
            elif IMAGE_TOKEN in prompt:
                # Strip chat markup roughly; keep the side after the image token.
                user_text = prompt.split(IMAGE_TOKEN)[-1].strip()
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": user_text},
                    ],
                }
            ]
            out = model.generate(
                messages=messages,
                tokenizer=tokenizer,
                max_new_tokens=max_new,
                do_sample=False,
            )
            texts.append(tokenizer.decode(out[0], skip_special_tokens=True).strip())
    if was_training:
        model.train()
    return texts


def _answer_loss(model, tokenizer, prompt: str, answer: str, seq_len: int, device) -> float | None:
    """Mean loss of one continuation. Used to rank multiple-choice options."""
    item = encode_pair(tokenizer, prompt, answer, seq_len)
    if item is None:
        return None
    was_training = model.training
    model.eval()
    with torch.no_grad():
        input_ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
        labels = torch.tensor([item["labels"]], dtype=torch.long, device=device)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(input_ids=input_ids, labels=labels)
        else:
            output = model(input_ids=input_ids, labels=labels)
    if was_training:
        model.train()
    if output.loss is None or torch.isnan(output.loss):
        return None
    return float(output.loss.item())


def _mean_loss(model, tokenizer, pairs: list[tuple[str, str]], seq_len: int, device) -> float | None:
    encoded = []
    for prompt, answer in pairs[:16]:
        item = encode_pair(tokenizer, prompt, answer, seq_len)
        if item is not None:
            encoded.append(item)
    if not encoded:
        return None
    losses = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for item in encoded:
            input_ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([item["labels"]], dtype=torch.long, device=device)
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = model(input_ids=input_ids, labels=labels)
            else:
                output = model(input_ids=input_ids, labels=labels)
            if output.loss is not None and not torch.isnan(output.loss):
                losses.append(float(output.loss.item()))
    if was_training:
        model.train()
    if not losses:
        return None
    return sum(losses) / len(losses)


def _batch_map(fn, items, size):
    for start in range(0, len(items), size):
        yield fn(items[start : start + size])


def evaluate_source(
    model,
    tokenizer,
    src: DatasetSourceConfig,
    *,
    device,
    seq_len: int,
    max_examples: int,
    seed: int,
    holdout_ratio: float = 0.05,
) -> dict:
    kind = task_kind(src)
    key = source_key(src)
    metrics: dict[str, float] = {}
    samples: list[dict] = []
    if kind == "lm":
        return {"key": key, "kind": kind, "metrics": metrics, "samples": samples}

    rows = load_task_rows(src, max_examples, seed, kind, holdout_ratio=holdout_ratio)
    prepared = []
    for row in rows:
        pairs = row_pairs(src, row)
        if not pairs:
            continue
        worked = src.preprocess_fn(row) if src.preprocess_fn else row
        # CoQA and multi-turn tool traces score every assistant turn. A single
        # pair, including APIGen, stays one example.
        selected = pairs if kind == "coqa" or (kind == "tools" and len(pairs) > 1) else [pairs[-1]]
        for prompt, answer in selected:
            # Preprocessed row keeps vision images on IMAGE_ROW_KEY for generate.
            prepared.append((worked, prompt, answer))
    if not prepared:
        return {"key": key, "kind": kind, "metrics": metrics, "samples": samples}

    loss_pairs = [(prompt, answer) for _, prompt, answer in prepared if answer != NO_REFERENCE]
    loss = _mean_loss(model, tokenizer, loss_pairs, seq_len, device)
    if loss is not None:
        metrics["loss"] = loss

    max_new = {
        "tools": 160,
        "when2call": 96,
        "squad": 64,
        "hotpot": 48,
        "gsm8k": 160,
        "constraints": 220,
        "synthqa": 160,
        "chat": 160,
        "chartqa": 48,
        "textvqa": 48,
        "coco": 64,
        "vqa": 48,
        "ifeval": 512,
        "mtbench": 384,
        "alpaca": 384,
        "arena": 384,
        "coqa": 48,
        "drop": 48,
        "bfcl": 160,
        "sft_loss": 0,
        "choice": 0,
    }.get(kind, 0)
    predictions = [""] * len(prepared)
    if max_new > 0 and kind in {"chartqa", "textvqa", "coco", "vqa"}:
        predictions = _generate_vision(model, tokenizer, prepared, max_new, device)
    elif max_new > 0:
        prompts = [prompt for _, prompt, _ in prepared]
        flat: list[str] = []
        for chunk in _batch_map(
            lambda batch: _generate(model, tokenizer, batch, max_new, seq_len, device),
            prompts,
            4,
        ):
            flat.extend(chunk)
        predictions = flat

    if kind == "tools":
        buckets = {"parse": [], "name": [], "args": [], "restraint": []}
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            scored = score_tool_prediction(prediction, answer)
            if scored["gold_is_call"]:
                buckets["parse"].append(scored["parse"])
                buckets["name"].append(scored["name"])
                buckets["args"].append(scored["args"])
            else:
                buckets["restraint"].append(scored["restraint"])
            if len(samples) < 3:
                samples.append({
                    "task": "tools",
                    "user": _last_user(row)[:240],
                    "gold": answer[:300],
                    "prediction": prediction[:300],
                })
        for name, values in buckets.items():
            if values:
                metrics[name] = sum(values) / len(values)
                metrics[f"support_{name}"] = float(len(values))

    elif kind == "when2call":
        correct = []
        recalls = defaultdict(list)
        name_hits = []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            label = str(row.get("correct_answer") or classify_decision(answer))
            predicted = classify_decision(prediction)
            hit = 1.0 if predicted == label else 0.0
            correct.append(hit)
            recalls[label].append(hit)
            if label == "tool_call":
                gold_calls = extract_tool_calls(str((row.get("answers") or {}).get("tool_call") or answer))
                pred_calls = extract_tool_calls(prediction)
                if gold_calls and pred_calls:
                    name_hits.append(1.0 if gold_calls[0]["name"] == pred_calls[0]["name"] else 0.0)
                else:
                    name_hits.append(0.0)
            if len(samples) < 4:
                samples.append({
                    "task": "when2call",
                    "user": str(row.get("question") or _last_user(row))[:240],
                    "gold": f"{label}: {answer[:220]}",
                    "prediction": f"{predicted}: {prediction[:220]}",
                })
        if correct:
            metrics["decision_accuracy"] = sum(correct) / len(correct)
            metrics["support"] = float(len(correct))
        for label, values in recalls.items():
            metrics[f"recall_{label}"] = sum(values) / len(values)
            metrics[f"support_{label}"] = float(len(values))
        if name_hits:
            metrics["tool_name"] = sum(name_hits) / len(name_hits)

    elif kind in {"squad", "hotpot"}:
        answerable_em, answerable_f1, answerable_contains, answerable_abstain = [], [], [], []
        unanswerable_abstain = []
        ems, f1s = [], []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            if kind == "squad":
                golds = list((row.get("answers") or {}).get("text") or [])
            else:
                golds = [str(row.get("answer") or "")]
            abstained = is_abstention(prediction)
            if not golds:
                unanswerable_abstain.append(1.0 if abstained else 0.0)
            else:
                em, f1, contained = best_span_scores(prediction, golds)
                ems.append(em)
                f1s.append(f1)
                answerable_em.append(em)
                answerable_f1.append(f1)
                answerable_contains.append(contained)
                answerable_abstain.append(1.0 if abstained else 0.0)
            if len(samples) < 3:
                samples.append({
                    "task": kind,
                    "user": str(row.get("question") or "")[:240],
                    "gold": (golds[0] if golds else ABSTAIN_TEXT)[:200],
                    "prediction": prediction[:200],
                })
        if kind == "squad":
            if answerable_f1:
                metrics["answerable_em"] = sum(answerable_em) / len(answerable_em)
                metrics["answerable_f1"] = sum(answerable_f1) / len(answerable_f1)
                metrics["answerable_contains"] = sum(answerable_contains) / len(answerable_contains)
                metrics["answerable_abstain"] = sum(answerable_abstain) / len(answerable_abstain)
                metrics["support_answerable"] = float(len(answerable_f1))
            if unanswerable_abstain:
                metrics["unanswerable_abstain"] = sum(unanswerable_abstain) / len(unanswerable_abstain)
                metrics["support_unanswerable"] = float(len(unanswerable_abstain))
        elif ems:
            metrics["em"] = sum(ems) / len(ems)
            metrics["f1"] = sum(f1s) / len(f1s)
            metrics["contains"] = sum(answerable_contains) / len(answerable_contains)
            metrics["support"] = float(len(ems))

    elif kind == "gsm8k":
        hits = []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            hits.append(score_gsm(prediction, str(row.get("answer") or answer)))
            if len(samples) < 3:
                samples.append({
                    "task": "gsm8k",
                    "user": str(row.get("question") or "")[:240],
                    "gold": answer[-80:],
                    "prediction": prediction[:240],
                })
        if hits:
            metrics["numeric_em"] = sum(hits) / len(hits)
            metrics["support"] = float(len(hits))

    elif kind == "synthqa":
        answerable_f1, answerable_contains, answerable_abstain = [], [], []
        unanswerable_abstain = []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            unanswerable = row.get("type") == "unanswerable" or is_abstention(answer)
            abstained = is_abstention(prediction)
            if unanswerable:
                unanswerable_abstain.append(1.0 if abstained else 0.0)
                gold = ABSTAIN_TEXT
            else:
                _em, f1, contained = best_span_scores(prediction, [answer])
                answerable_f1.append(f1)
                answerable_contains.append(contained)
                answerable_abstain.append(1.0 if abstained else 0.0)
                gold = answer
            if len(samples) < 3:
                samples.append({
                    "task": "synthqa",
                    "user": str(row.get("question") or "")[:240],
                    "gold": gold[:200],
                    "prediction": prediction[:200],
                })
        if answerable_f1:
            metrics["answerable_f1"] = sum(answerable_f1) / len(answerable_f1)
            metrics["answerable_contains"] = sum(answerable_contains) / len(answerable_contains)
            metrics["answerable_abstain"] = sum(answerable_abstain) / len(answerable_abstain)
            metrics["support_answerable"] = float(len(answerable_f1))
        if unanswerable_abstain:
            metrics["unanswerable_abstain"] = sum(unanswerable_abstain) / len(unanswerable_abstain)
            metrics["support_unanswerable"] = float(len(unanswerable_abstain))

    elif kind == "chat":
        scores = []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            scores.append(token_f1(prediction, answer))
            if len(samples) < 3:
                samples.append({
                    "task": "chat",
                    "user": str(row.get("query") or "")[:240],
                    "gold": answer[:200],
                    "prediction": prediction[:200],
                })
        if scores:
            metrics["chat_f1"] = sum(scores) / len(scores)
            metrics["support"] = float(len(scores))

    elif kind == "ifeval":
        buckets = {"prompt_strict": [], "prompt_loose": [], "instruction_strict": [], "instruction_loose": []}
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            scored = score_ifeval(row, prediction)
            for name, value in scored.items():
                buckets[name].append(value)
            if len(samples) < 3:
                samples.append({
                    "task": "ifeval",
                    "user": str(row.get("prompt") or "")[:240],
                    "gold": ",".join(row.get("instruction_id_list") or [])[:200],
                    "prediction": prediction[:220],
                    "prompt_strict": scored["prompt_strict"],
                })
        for name, values in buckets.items():
            if values:
                metrics[name] = sum(values) / len(values)
                metrics[f"support_{name}"] = float(len(values))

    elif kind == "mtbench":
        scores = []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            if answer != NO_REFERENCE:
                scores.append(token_f1(prediction, answer))
            if len(samples) < 3:
                samples.append({
                    "task": "mtbench",
                    "user": prompt[:240],
                    "gold": "" if answer == NO_REFERENCE else answer[:200],
                    "prediction": prediction[:220],
                })
        if scores:
            metrics["reference_f1"] = sum(scores) / len(scores)
            metrics["support_reference"] = float(len(scores))
        metrics["support"] = float(len(prepared))

    elif kind == "alpaca":
        scores = []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            scores.append(token_f1(prediction, answer))
            if len(samples) < 3:
                samples.append({
                    "task": "alpaca",
                    "user": str(row.get("instruction") or "")[:240],
                    "gold": answer[:200],
                    "prediction": prediction[:220],
                })
        if scores:
            metrics["reference_f1"] = sum(scores) / len(scores)
            metrics["support"] = float(len(scores))

    elif kind == "choice":
        hits = []
        for (row, prompt, answer), _prediction in zip(prepared, predictions):
            viewed = multiple_choice_view(src.name, row)
            if viewed is None:
                continue
            _prompt, _gold, options, index = viewed
            losses = [
                _answer_loss(model, tokenizer, prompt, option, seq_len, device)
                for option in options
            ]
            if index >= len(losses) or losses[index] is None:
                continue
            best = None
            best_loss = None
            for option_index, loss in enumerate(losses):
                if loss is None:
                    continue
                if best_loss is None or loss < best_loss:
                    best = option_index
                    best_loss = loss
            hits.append(1.0 if best == index else 0.0)
            if len(samples) < 3:
                chosen = options[best] if best is not None and best < len(options) else ""
                samples.append({
                    "task": "choice",
                    "user": prompt[:240],
                    "gold": answer[:200],
                    "prediction": chosen[:200],
                })
        if hits:
            metrics["choice_accuracy"] = sum(hits) / len(hits)
            metrics["support"] = float(len(hits))

    elif kind == "coqa":
        f1s, contains = [], []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            _em, f1, contained = best_span_scores(prediction, [answer])
            f1s.append(f1)
            contains.append(contained)
            if len(samples) < 3:
                samples.append({
                    "task": "coqa",
                    "user": prompt[:240],
                    "gold": answer[:200],
                    "prediction": prediction[:200],
                })
        if f1s:
            metrics["f1"] = sum(f1s) / len(f1s)
            metrics["contains"] = sum(contains) / len(contains)
            metrics["support"] = float(len(f1s))

    elif kind == "drop":
        ems, f1s, contains = [], [], []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            spans = [_text for _text in ((row.get("answers_spans") or {}).get("spans") or []) if str(_text).strip()]
            if not spans:
                spans = [answer]
            em, f1, contained = best_span_scores(prediction, [str(span) for span in spans])
            ems.append(em)
            f1s.append(f1)
            contains.append(contained)
            if len(samples) < 3:
                samples.append({
                    "task": "drop",
                    "user": str(row.get("question") or "")[:240],
                    "gold": answer[:200],
                    "prediction": prediction[:200],
                })
        if f1s:
            metrics["em"] = sum(ems) / len(ems)
            metrics["f1"] = sum(f1s) / len(f1s)
            metrics["contains"] = sum(contains) / len(contains)
            metrics["support"] = float(len(f1s))

    elif kind == "bfcl":
        buckets = {"parse": [], "name": [], "args": [], "restraint": []}
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            scored = score_bfcl(prediction, row.get("ground_truth"))
            if scored["gold_is_call"]:
                buckets["parse"].append(scored["parse"])
                buckets["name"].append(scored["name"])
                buckets["args"].append(scored["args"])
            else:
                buckets["restraint"].append(scored["restraint"])
            if len(samples) < 3:
                samples.append({
                    "task": "bfcl",
                    "user": prompt[:240],
                    "gold": answer[:300],
                    "prediction": prediction[:300],
                })
        for name, values in buckets.items():
            if values:
                metrics[name] = sum(values) / len(values)
                metrics[f"support_{name}"] = float(len(values))

    elif kind == "arena":
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            if len(samples) < 3:
                user = ""
                turns = row.get("turns") or []
                if turns and isinstance(turns[0], dict):
                    user = str(turns[0].get("content") or "")
                samples.append({
                    "task": "arena",
                    "user": user[:240],
                    "gold": "",
                    "prediction": prediction[:220],
                })
        metrics["support"] = float(len(prepared))

    elif kind == "constraints":
        check_scores, example_scores = [], []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            scored = score_constraints(_last_user(row), prediction)
            if scored is None:
                continue
            check_scores.append(scored["check_pass"])
            example_scores.append(scored["example_pass"])
            if len(samples) < 3:
                gold_checks = constraint_checks(_last_user(row), answer)
                samples.append({
                    "task": "constraints",
                    "user": _last_user(row)[:240],
                    "gold": answer[:220],
                    "prediction": prediction[:220],
                    "gold_checks_passed": sum(1 for _, ok in gold_checks if ok),
                    "gold_checks": len(gold_checks),
                })
        if example_scores:
            metrics["check_pass"] = sum(check_scores) / len(check_scores)
            metrics["example_pass"] = sum(example_scores) / len(example_scores)
            metrics["support"] = float(len(example_scores))

    elif kind in {"chartqa", "textvqa", "coco", "vqa"}:
        ems, f1s, contains = [], [], []
        for (row, prompt, answer), prediction in zip(prepared, predictions):
            golds = [answer] if answer and answer != NO_REFERENCE else []
            if kind == "textvqa":
                raw = row.get("answers") or row.get("answer") or []
                if isinstance(raw, dict):
                    raw = raw.get("text") or []
                if isinstance(raw, str):
                    raw = [raw]
                golds = [str(item).strip() for item in raw if str(item).strip()] or golds
            elif kind == "chartqa":
                raw = row.get("label") or row.get("answer") or []
                if isinstance(raw, str):
                    raw = [raw]
                golds = [str(item).strip() for item in raw if str(item).strip()] or golds
            elif kind == "coco":
                raw = (
                    row.get("sentences_raw")
                    or row.get("captions")
                    or row.get("sentences")
                    or []
                )
                if isinstance(raw, dict):
                    raw = raw.get("raw") or raw.get("text") or []
                if isinstance(raw, str):
                    raw = [raw]
                if raw and isinstance(raw[0], dict):
                    raw = [item.get("raw") or item.get("caption") or "" for item in raw]
                golds = [str(item).strip() for item in raw if str(item).strip()] or golds
            em, f1, contained = best_span_scores(prediction, golds or [answer])
            ems.append(em)
            f1s.append(f1)
            contains.append(contained)
            if len(samples) < 3:
                samples.append({
                    "task": kind,
                    "user": str(row.get("question") or row.get("query") or prompt)[:240],
                    "gold": (golds[0] if golds else answer)[:200],
                    "prediction": prediction[:200],
                })
        if f1s:
            metrics["vqa_em"] = sum(ems) / len(ems)
            metrics["vqa_f1"] = sum(f1s) / len(f1s)
            metrics["vqa_contains"] = sum(contains) / len(contains)
            metrics["support"] = float(len(f1s))

    return {"key": key, "kind": kind, "metrics": metrics, "samples": samples}


def selection_score(flat_metrics: dict[str, float]) -> float | None:
    """Mean of the behavior metrics. Loss is not mixed into this number."""
    wanted = (
        "name",
        "args",
        "restraint",
        "decision_accuracy",
        "answerable_f1",
        "answerable_contains",
        "unanswerable_abstain",
        "f1",
        "contains",
        "numeric_em",
        "example_pass",
        "chat_f1",
        "answerable_abstain",
        "prompt_strict",
        "choice_accuracy",
        "vqa_f1",
        "vqa_em",
        "vqa_contains",
    )
    values = []
    for key, value in flat_metrics.items():
        leaf = key.split("/")[-1]
        if leaf in wanted and not key.split("/")[-2:-1] == ["support"]:
            # support_* leaves end with support_name, not the metric itself
            if leaf.startswith("support"):
                continue
            # Abstaining on a question that has an answer lowers the score.
            if leaf == "answerable_abstain":
                values.append(1.0 - value)
            else:
                values.append(value)
    if not values:
        return None
    return sum(values) / len(values)
