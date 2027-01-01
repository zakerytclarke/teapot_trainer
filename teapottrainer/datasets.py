"""Dataset presets and the streaming encoder.

Import a corpus and take the split you mean: ``gsm8k.train`` and ``gsm8k.test``.
The uppercase constants are those same splits, so older imports keep working.
``chat_template_fn`` may return one ``(prompt, answer)`` pair or a list of
pairs (one per assistant turn). ``token_loss_weight_fn`` is optional and, when
set, returns one loss weight per label. The trainer applies those weights; it
does not decide them. ``metric`` is the eval the scorer should run.
``formatted`` copies a split with a different template, metric, or loss weight.
"""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from pydantic import BaseModel, ConfigDict, Field

# Declared here so a split can name its eval without importing the scorer.
# ``task_kind`` returns this when it is set, and otherwise reads the dataset id.
MetricName = str
from datasets import load_dataset

from .chat_formats import current_chat_format, supervised_end
from .modeling_teapot import split_conversation
from .formatting import (
    IMAGE_ROW_KEY,
    NO_REFERENCE,
    as_pairs,
    format_alpaca,
    format_alpaca_eval,
    format_arc,
    format_bfcl,
    format_chartqa,
    format_coco_caption,
    format_coqa,
    format_drop,
    format_hellaswag,
    format_hermes,
    hermes_turns,
    format_piqa,
    format_apigen_aliased,
    format_apigen_decision,
    format_apigen_missing_argument,
    format_apigen_unrelated_tool,
    format_gsm8k,
    format_arena_hard,
    format_hotpot,
    format_hotpot_contrastive,
    format_ifeval,
    format_mt_bench,
    format_squad,
    format_squad_answerable,
    format_squad_contrastive,
    format_squad_unanswerable,
    format_synthqa,
    format_synthqa_answerable,
    format_synthqa_contrastive,
    format_synthqa_unanswerable,
    format_teapot_chat,
    format_textvqa,
    format_when2call,
    format_when2call_ask,
    format_when2call_refuse,
    format_winogrande,
    assistant_histories,
    messages_format,
)


class DatasetSourceConfig(BaseModel):
    """One split of a corpus: its file, its prompt format, and its eval."""

    name: str
    subset: Optional[str] = None
    split: str = "train"
    # train, validation, or test. Test and validation are read whole.
    # A train split keeps a hash holdout out of the training stream.
    role: str = Field(default="train", exclude=True)
    # Eval name (squad, gsm8k, lm, sft_loss, ...). None keeps the name heuristic.
    metric: Optional[MetricName] = Field(default=None, exclude=True)
    target_tokens: int = 100_000_000
    weight: float = 1.0
    text_column: str = "text"
    is_sft: bool = False

    preprocess_fn: Optional[Callable[[dict], dict]] = Field(default=None, exclude=True)
    chat_template_fn: Optional[Callable[[dict], tuple[str, str]]] = Field(default=None, exclude=True)
    # Maps an encoded example to one weight per label. None means every token counts as 1.
    token_loss_weight_fn: Optional[Callable[[dict, Any], list[float]]] = Field(default=None, exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def formatted(
        self,
        chat_template_fn: Optional[Callable] = None,
        *,
        preprocess_fn: Optional[Callable] = None,
        token_loss_weight_fn: Optional[Callable] = None,
        metric: Optional[str] = None,
        role: Optional[str] = None,
        split: Optional[str] = None,
    ) -> "DatasetSourceConfig":
        """Copy this split with a new prompt, loss weight, metric, or role.

        Omitted arguments stay as they are, so a format change does not drop
        the eval or the stop-token weight.
        """
        updates: dict[str, Any] = {}
        if chat_template_fn is not None:
            updates["chat_template_fn"] = chat_template_fn
        if preprocess_fn is not None:
            updates["preprocess_fn"] = preprocess_fn
        if token_loss_weight_fn is not None:
            updates["token_loss_weight_fn"] = token_loss_weight_fn
        if metric is not None:
            updates["metric"] = metric
        if role is not None:
            updates["role"] = role
        if split is not None:
            updates["split"] = split
        if not updates:
            return self
        return self.model_copy(update=updates)


class Dataset(BaseModel):
    """One corpus. Import this and use ``.train``, ``.validation``, or ``.test``."""

    train: Optional[DatasetSourceConfig] = None
    validation: Optional[DatasetSourceConfig] = None
    test: Optional[DatasetSourceConfig] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def get(self, role: str) -> DatasetSourceConfig:
        value = getattr(self, role, None)
        if not isinstance(value, DatasetSourceConfig):
            raise KeyError(role)
        return value

    def formatted(
        self,
        chat_template_fn: Optional[Callable] = None,
        *,
        preprocess_fn: Optional[Callable] = None,
        token_loss_weight_fn: Optional[Callable] = None,
        metric: Optional[str] = None,
    ) -> "Dataset":
        """Copy every split with the same format change."""

        def apply(src: Optional[DatasetSourceConfig]) -> Optional[DatasetSourceConfig]:
            if src is None:
                return None
            return src.formatted(
                chat_template_fn,
                preprocess_fn=preprocess_fn,
                token_loss_weight_fn=token_loss_weight_fn,
                metric=metric,
            )

        return Dataset(train=apply(self.train), validation=apply(self.validation), test=apply(self.test))


# End-of-answer token, relative to a normal supervised token.
STOP_TOKEN_LOSS_WEIGHT = 8.0


def eos_loss_weight(weight: float = STOP_TOKEN_LOSS_WEIGHT) -> Callable[[dict, Any], list[float]]:
    """Upweight the tokenizer end token. Every other label stays at 1."""

    def apply(example: dict, tokenizer) -> list[float]:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        return [
            float(weight) if eos_id is not None and label == eos_id else 1.0
            for label in example["labels"]
        ]

    return apply


_STOP_WEIGHT = eos_loss_weight(STOP_TOKEN_LOSS_WEIGHT)

# Supervised answer tokens, relative to a masked prompt token. The end token stays higher.
SPAN_TOKEN_LOSS_WEIGHT = 4.0


def span_loss_weight(
    answer_weight: float = SPAN_TOKEN_LOSS_WEIGHT,
    eos_weight: float = STOP_TOKEN_LOSS_WEIGHT,
) -> Callable[[dict, Any], list[float]]:
    """Upweight the answer span, and upweight the end token further."""

    def apply(example: dict, tokenizer) -> list[float]:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        weights = []
        for label in example["labels"]:
            if eos_id is not None and label == eos_id:
                weights.append(float(eos_weight))
            elif label != -100:
                weights.append(float(answer_weight))
            else:
                weights.append(1.0)
        return weights

    return apply


_SPAN_WEIGHT = span_loss_weight()


FINEWEB_EDU = DatasetSourceConfig(
    name="HuggingFaceFW/fineweb-edu",
    split="train",
    is_sft=False,
    text_column="text",
)


def _keep_strong_dclm(row: dict) -> dict:
    """SmolLM2-135M improved when DCLM-Edu pages scored below 3 were left out."""
    score = row.get("edu_int_score")
    if isinstance(score, (int, float)) and int(score) < 3:
        return {**row, "text": ""}
    return row


DCLM_EDU = DatasetSourceConfig(
    name="HuggingFaceTB/dclm-edu",
    split="train",
    is_sft=False,
    text_column="text",
    preprocess_fn=_keep_strong_dclm,
)
# Official Stack-Edu rows are Software Heritage ids. This copy includes the file text.
STACK_EDU = DatasetSourceConfig(
    name="utter-project/stack-edu-HF",
    split="train",
    is_sft=False,
    text_column="text",
)
FINEMATH = DatasetSourceConfig(
    name="HuggingFaceTB/finemath",
    subset="finemath-4plus",
    split="train",
    is_sft=False,
    text_column="text",
)
INFIWEBMATH = DatasetSourceConfig(
    name="HuggingFaceTB/finemath",
    subset="infiwebmath-4plus",
    split="train",
    is_sft=False,
    text_column="text",
)
COSMOPEDIA_V2 = DatasetSourceConfig(
    name="HuggingFaceTB/smollm-corpus",
    subset="cosmopedia-v2",
    split="train",
    is_sft=False,
    text_column="text",
)


def _pairs_to_lm_text(pairs) -> str:
    """Flatten a chat formatter's (prompt, answer) pairs into one LM string."""
    if pairs is None:
        return ""
    if isinstance(pairs, tuple) and len(pairs) == 2 and isinstance(pairs[0], str):
        pairs = [pairs]
    chunks = []
    for item in pairs or []:
        if not item:
            continue
        prompt, answer = item
        chunks.append(f"{prompt}{answer}")
    return "\n\n".join(chunk for chunk in chunks if chunk)


def _hermes_to_lm_text(row: dict) -> dict:
    from .formatting import format_hermes

    return {**row, "text": _pairs_to_lm_text(format_hermes(row))}


def _apigen_aliased_to_lm_text(row: dict) -> dict:
    from .formatting import format_apigen_aliased

    return {**row, "text": _pairs_to_lm_text(format_apigen_aliased(row))}


def _stackexchange_preferences_to_lm_text(row: dict) -> dict:
    """Fallback SE Q&A discourse if the RedPajama jsonl host is down."""
    question = str(row.get("question") or "").strip()
    answers = row.get("answers") or []
    parts = [question] if question else []
    for answer in answers:
        if isinstance(answer, dict):
            text = str(answer.get("text") or "").strip()
        else:
            text = str(answer or "").strip()
        if text:
            parts.append(text)
    return {**row, "text": "\n\n".join(parts)}


# RedPajama-1T StackExchange slice (plain text). Loaded via json URL in open_dataset.
STACKEXCHANGE = DatasetSourceConfig(
    name="togethercomputer/RedPajama-Data-1T",
    subset="stackexchange",
    split="train",
    is_sft=False,
    text_column="text",
)
# peS2o v2 full-text scientific OA (json.gz shards; script loader unsupported on datasets≥4).
PES2O = DatasetSourceConfig(
    name="allenai/peS2o",
    subset="v2",
    split="train",
    is_sft=False,
    text_column="text",
)
# Tool-format familiarity as LM text (not SFT masking). 50/50 Hermes + aliased APIGen.
HERMES_FUNCTION_CALLING_LM = DatasetSourceConfig(
    name="NousResearch/hermes-function-calling-v1",
    subset="func_calling",
    split="train",
    is_sft=False,
    text_column="text",
    preprocess_fn=_hermes_to_lm_text,
)
SMOLTALK_APIGEN_ALIASED_LM = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="apigen-80k",
    split="train",
    is_sft=False,
    text_column="text",
    preprocess_fn=_apigen_aliased_to_lm_text,
)
# Optional SE mirror with Q→A serialization (not the default recipe source).
STACKEXCHANGE_PREFERENCES = DatasetSourceConfig(
    name="HuggingFaceH4/stack-exchange-preferences",
    split="train",
    is_sft=False,
    text_column="text",
    preprocess_fn=_stackexchange_preferences_to_lm_text,
)

SMOLTALK = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="all",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)

SMOLTALK_MAGPIE = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="smol-magpie-ultra",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_EVERYDAY = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="everyday-conversations",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_OPENHERMES = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="openhermes-100k",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_CONSTRAINTS = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="smol-constraints",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_SYSTEMCHATS = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="systemchats-30k",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_SUMMARIZE = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="smol-summarize",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_REWRITE = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="smol-rewrite",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_APIGEN = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="apigen-80k",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_APIGEN_DECISION = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="apigen-80k",
    split="train",
    is_sft=True,
    chat_template_fn=format_apigen_decision,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_APIGEN_ALIASED = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="apigen-80k",
    split="train",
    is_sft=True,
    chat_template_fn=format_apigen_aliased,
    token_loss_weight_fn=_STOP_WEIGHT,
)
SMOLTALK_APIGEN_MISSING = SMOLTALK_APIGEN_ALIASED.model_copy(
    update={"chat_template_fn": format_apigen_missing_argument}
)
SMOLTALK_APIGEN_UNRELATED = SMOLTALK_APIGEN_ALIASED.model_copy(
    update={"chat_template_fn": format_apigen_unrelated_tool}
)
SMOLTALK_METAMATH = DatasetSourceConfig(
    name="HuggingFaceTB/smoltalk",
    subset="metamathqa-50k",
    split="train",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)

SMOLTALK_MAGPIE_TEST = SMOLTALK_MAGPIE.model_copy(update={"split": "test"})
SMOLTALK_CONSTRAINTS_TEST = SMOLTALK_CONSTRAINTS.model_copy(update={"split": "test"})
SMOLTALK_APIGEN_TEST = SMOLTALK_APIGEN.model_copy(update={"split": "test"})
SMOLTALK_APIGEN_DECISION_TEST = SMOLTALK_APIGEN_DECISION.model_copy(update={"split": "test"})
SMOLTALK_APIGEN_ALIASED_TEST = SMOLTALK_APIGEN_ALIASED.model_copy(update={"split": "test"})

GSM8K = DatasetSourceConfig(
    name="openai/gsm8k",
    subset="main",
    split="train",
    is_sft=True,
    chat_template_fn=format_gsm8k,
    token_loss_weight_fn=_STOP_WEIGHT,
)
GSM8K_TEST = GSM8K.model_copy(update={"split": "test"})

WHEN2CALL = DatasetSourceConfig(
    name="nvidia/When2Call",
    subset="train_sft",
    split="train",
    is_sft=True,
    chat_template_fn=format_when2call,
    token_loss_weight_fn=_STOP_WEIGHT,
)
WHEN2CALL_TEST = DatasetSourceConfig(
    name="nvidia/When2Call",
    subset="test",
    split="mcq",
    is_sft=True,
    chat_template_fn=format_when2call,
    token_loss_weight_fn=_STOP_WEIGHT,
)
WHEN2CALL_ASK = WHEN2CALL.model_copy(update={"chat_template_fn": format_when2call_ask})
WHEN2CALL_REFUSE = WHEN2CALL.model_copy(update={"chat_template_fn": format_when2call_refuse})

SQUAD_V2 = DatasetSourceConfig(
    name="rajpurkar/squad_v2",
    split="train",
    is_sft=True,
    chat_template_fn=format_squad,
    token_loss_weight_fn=_SPAN_WEIGHT,
)
SQUAD_V2_VAL = SQUAD_V2.model_copy(update={"split": "validation"})
SQUAD_V2_ANSWERABLE = SQUAD_V2.model_copy(update={"chat_template_fn": format_squad_answerable})
SQUAD_V2_UNANSWERABLE = SQUAD_V2.model_copy(update={"chat_template_fn": format_squad_unanswerable})
SQUAD_V2_CONTRASTIVE = SQUAD_V2.model_copy(update={"chat_template_fn": format_squad_contrastive})

HOTPOT = DatasetSourceConfig(
    name="hotpotqa/hotpot_qa",
    subset="distractor",
    split="train",
    is_sft=True,
    chat_template_fn=format_hotpot,
    token_loss_weight_fn=_SPAN_WEIGHT,
)
HOTPOT_VAL = HOTPOT.model_copy(update={"split": "validation"})
HOTPOT_CONTRASTIVE = HOTPOT.model_copy(update={"chat_template_fn": format_hotpot_contrastive})

SYNTHQA = DatasetSourceConfig(
    name="teapotai/synthqa",
    split="train",
    is_sft=True,
    chat_template_fn=format_synthqa,
    token_loss_weight_fn=_SPAN_WEIGHT,
)
SYNTHQA_TEST = SYNTHQA.model_copy(update={"split": "test"})
SYNTHQA_ANSWERABLE = SYNTHQA.model_copy(update={"chat_template_fn": format_synthqa_answerable})
SYNTHQA_UNANSWERABLE = SYNTHQA.model_copy(update={"chat_template_fn": format_synthqa_unanswerable})
SYNTHQA_CONTRASTIVE = SYNTHQA.model_copy(update={"chat_template_fn": format_synthqa_contrastive})

TEAPOT_CHAT = DatasetSourceConfig(
    name="teapotai/teapot-chat",
    split="train",
    is_sft=True,
    chat_template_fn=format_teapot_chat,
    token_loss_weight_fn=_STOP_WEIGHT,
)


def _as_pil_image(value):
    """Best-effort PIL RGB image from a datasets Image column or raw bytes."""
    if value is None:
        return None
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Vision datasets need Pillow. pip install pillow") from exc
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict) and value.get("bytes") is not None:
        import io

        return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        import io

        return Image.open(io.BytesIO(value)).convert("RGB")
    try:
        return value.convert("RGB")
    except Exception:
        return None


def attach_image(row: dict) -> dict:
    """Copy the row's image onto ``IMAGE_ROW_KEY`` for the encoder / trainer."""
    image = _as_pil_image(row.get("image") or row.get("jpg"))
    if image is None:
        return row
    copied = dict(row)
    copied[IMAGE_ROW_KEY] = image
    return copied


CHARTQA = DatasetSourceConfig(
    name="HuggingFaceM4/ChartQA",
    split="train",
    is_sft=True,
    preprocess_fn=attach_image,
    chat_template_fn=format_chartqa,
)
CHARTQA_VAL = CHARTQA.model_copy(update={"split": "val"})
TEXTVQA = DatasetSourceConfig(
    name="lmms-lab/textvqa",
    split="train",
    is_sft=True,
    preprocess_fn=attach_image,
    chat_template_fn=format_textvqa,
)
TEXTVQA_VAL = TEXTVQA.model_copy(update={"split": "validation"})
# HuggingFaceM4/COCO ships a legacy dataset script (COCO.py). Newer `datasets`
# releases refuse scripts, so use the parquet Multimodal-Fatima mirrors instead.
COCO_CAPTIONS = DatasetSourceConfig(
    name="Multimodal-Fatima/COCO_captions_train",
    split="train",
    is_sft=True,
    metric="coco",
    preprocess_fn=attach_image,
    chat_template_fn=format_coco_caption,
)
COCO_CAPTIONS_VAL = DatasetSourceConfig(
    name="Multimodal-Fatima/COCO_captions_validation",
    split="validation",
    is_sft=True,
    metric="coco",
    preprocess_fn=attach_image,
    chat_template_fn=format_coco_caption,
)

# Chat benchmarks. They are not part of the running mix. The published files
# use a train split; these presets say test or eval so the train-split holdout
# does not drop most of the benchmark. open_dataset reads the published file.
IFEVAL = DatasetSourceConfig(
    name="google/IFEval",
    split="test",
    is_sft=True,
    chat_template_fn=format_ifeval,
    token_loss_weight_fn=_STOP_WEIGHT,
)
MT_BENCH = DatasetSourceConfig(
    name="HuggingFaceH4/mt_bench_prompts",
    split="test",
    is_sft=True,
    chat_template_fn=format_mt_bench,
    token_loss_weight_fn=_STOP_WEIGHT,
)
ALPACA_EVAL = DatasetSourceConfig(
    name="tatsu-lab/alpaca_eval",
    split="eval",
    is_sft=True,
    chat_template_fn=format_alpaca_eval,
    token_loss_weight_fn=_STOP_WEIGHT,
)
ARENA_HARD = DatasetSourceConfig(
    name="lmarena-ai/arena-hard-auto-v0.1",
    split="test",
    is_sft=True,
    chat_template_fn=format_arena_hard,
    token_loss_weight_fn=_STOP_WEIGHT,
)

# Small-model checks, conversational reading, and tool traces. Not in train.py.
ARC_EASY = DatasetSourceConfig(
    name="allenai/ai2_arc",
    subset="ARC-Easy",
    split="train",
    is_sft=True,
    chat_template_fn=format_arc,
    token_loss_weight_fn=_STOP_WEIGHT,
)
ARC_EASY_VAL = ARC_EASY.model_copy(update={"split": "validation"})
HELLASWAG = DatasetSourceConfig(
    name="Rowan/hellaswag",
    split="train",
    is_sft=True,
    chat_template_fn=format_hellaswag,
    token_loss_weight_fn=_STOP_WEIGHT,
)
HELLASWAG_VAL = HELLASWAG.model_copy(update={"split": "validation"})
PIQA = DatasetSourceConfig(
    name="ybisk/piqa",
    split="train",
    is_sft=True,
    chat_template_fn=format_piqa,
    token_loss_weight_fn=_STOP_WEIGHT,
)
PIQA_VAL = PIQA.model_copy(update={"split": "validation"})
WINOGRANDE = DatasetSourceConfig(
    name="allenai/winogrande",
    subset="winogrande_xl",
    split="train",
    is_sft=True,
    chat_template_fn=format_winogrande,
    token_loss_weight_fn=_STOP_WEIGHT,
)
WINOGRANDE_VAL = WINOGRANDE.model_copy(update={"split": "validation"})
COQA = DatasetSourceConfig(
    name="stanfordnlp/coqa",
    split="train",
    is_sft=True,
    chat_template_fn=format_coqa,
    token_loss_weight_fn=_SPAN_WEIGHT,
)
COQA_VAL = COQA.model_copy(update={"split": "validation"})
DROP = DatasetSourceConfig(
    name="ucinlp/drop",
    split="train",
    is_sft=True,
    chat_template_fn=format_drop,
    token_loss_weight_fn=_SPAN_WEIGHT,
)
DROP_VAL = DROP.model_copy(update={"split": "validation"})
HERMES_FUNCTION_CALLING = DatasetSourceConfig(
    name="NousResearch/hermes-function-calling-v1",
    subset="func_calling",
    split="train",
    is_sft=True,
    chat_template_fn=format_hermes,
    token_loss_weight_fn=_STOP_WEIGHT,
)
# Multi-turn assistant dialogues and single-turn instructions.
ULTRACHAT = DatasetSourceConfig(
    name="HuggingFaceH4/ultrachat_200k",
    split="train_sft",
    is_sft=True,
    chat_template_fn=messages_format,
    token_loss_weight_fn=_STOP_WEIGHT,
)
ULTRACHAT_TEST = ULTRACHAT.model_copy(update={"split": "test_sft"})
ALPACA = DatasetSourceConfig(
    name="tatsu-lab/alpaca",
    split="train",
    is_sft=True,
    chat_template_fn=format_alpaca,
    token_loss_weight_fn=_STOP_WEIGHT,
)
BFCL_SIMPLE = DatasetSourceConfig(
    name="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
    subset="simple",
    split="test",
    is_sft=True,
    chat_template_fn=format_bfcl,
    token_loss_weight_fn=_STOP_WEIGHT,
)
BFCL_MULTIPLE = BFCL_SIMPLE.model_copy(update={"subset": "multiple"})
BFCL_PARALLEL = BFCL_SIMPLE.model_copy(update={"subset": "parallel"})
BFCL_IRRELEVANCE = BFCL_SIMPLE.model_copy(update={"subset": "irrelevance"})


def _split_role(split: str) -> str:
    """Train splits stay train, including ``train_sft``. Validation stays validation."""
    if split == "validation":
        return "validation"
    if split == "train" or str(split).startswith("train"):
        return "train"
    return "test"


# The scorer reads ``metric`` off the split. The name heuristic remains the fallback.
_PRESET_METRICS = {
    "FINEWEB_EDU": "lm",
    "DCLM_EDU": "lm",
    "STACK_EDU": "lm",
    "FINEMATH": "lm",
    "INFIWEBMATH": "lm",
    "COSMOPEDIA_V2": "lm",
    "STACKEXCHANGE": "lm",
    "PES2O": "lm",
    "HERMES_FUNCTION_CALLING_LM": "lm",
    "SMOLTALK_APIGEN_ALIASED_LM": "lm",
    "STACKEXCHANGE_PREFERENCES": "lm",
    "SMOLTALK": "sft_loss",
    "SMOLTALK_MAGPIE": "sft_loss",
    "SMOLTALK_EVERYDAY": "sft_loss",
    "SMOLTALK_OPENHERMES": "sft_loss",
    "SMOLTALK_SYSTEMCHATS": "sft_loss",
    "SMOLTALK_SUMMARIZE": "sft_loss",
    "SMOLTALK_REWRITE": "sft_loss",
    "SMOLTALK_METAMATH": "sft_loss",
    "SMOLTALK_MAGPIE_TEST": "sft_loss",
    "ULTRACHAT": "sft_loss",
    "ULTRACHAT_TEST": "sft_loss",
    "ALPACA": "sft_loss",
    "TEAPOT_CHAT": "chat",
    "CHARTQA": "chartqa",
    "CHARTQA_VAL": "chartqa",
    "TEXTVQA": "textvqa",
    "TEXTVQA_VAL": "textvqa",
    "COCO_CAPTIONS": "coco",
    "COCO_CAPTIONS_VAL": "coco",
    "SMOLTALK_APIGEN": "tools",
    "SMOLTALK_APIGEN_DECISION": "tools",
    "SMOLTALK_APIGEN_ALIASED": "tools",
    "SMOLTALK_APIGEN_MISSING": "tools",
    "SMOLTALK_APIGEN_UNRELATED": "tools",
    "SMOLTALK_APIGEN_TEST": "tools",
    "SMOLTALK_APIGEN_DECISION_TEST": "tools",
    "SMOLTALK_APIGEN_ALIASED_TEST": "tools",
    "HERMES_FUNCTION_CALLING": "tools",
    "SMOLTALK_CONSTRAINTS": "constraints",
    "SMOLTALK_CONSTRAINTS_TEST": "constraints",
    "GSM8K": "gsm8k",
    "GSM8K_TEST": "gsm8k",
    "WHEN2CALL": "when2call",
    "WHEN2CALL_TEST": "when2call",
    "WHEN2CALL_ASK": "when2call",
    "WHEN2CALL_REFUSE": "when2call",
    "SQUAD_V2": "squad",
    "SQUAD_V2_VAL": "squad",
    "SQUAD_V2_ANSWERABLE": "squad",
    "SQUAD_V2_UNANSWERABLE": "squad",
    "SQUAD_V2_CONTRASTIVE": "squad",
    "HOTPOT": "hotpot",
    "HOTPOT_VAL": "hotpot",
    "HOTPOT_CONTRASTIVE": "hotpot",
    "SYNTHQA": "synthqa",
    "SYNTHQA_TEST": "synthqa",
    "SYNTHQA_ANSWERABLE": "synthqa",
    "SYNTHQA_UNANSWERABLE": "synthqa",
    "SYNTHQA_CONTRASTIVE": "synthqa",
    "IFEVAL": "ifeval",
    "MT_BENCH": "mtbench",
    "ALPACA_EVAL": "alpaca",
    "ARENA_HARD": "arena",
    "ARC_EASY": "choice",
    "ARC_EASY_VAL": "choice",
    "HELLASWAG": "choice",
    "HELLASWAG_VAL": "choice",
    "PIQA": "choice",
    "PIQA_VAL": "choice",
    "WINOGRANDE": "choice",
    "WINOGRANDE_VAL": "choice",
    "COQA": "coqa",
    "COQA_VAL": "coqa",
    "DROP": "drop",
    "DROP_VAL": "drop",
    "BFCL_SIMPLE": "bfcl",
    "BFCL_MULTIPLE": "bfcl",
    "BFCL_PARALLEL": "bfcl",
    "BFCL_IRRELEVANCE": "bfcl",
}

for _preset_name, _preset_metric in _PRESET_METRICS.items():
    _preset = globals()[_preset_name]
    globals()[_preset_name] = _preset.model_copy(
        update={"metric": _preset_metric, "role": _split_role(_preset.split)}
    )
del _preset, _preset_name, _preset_metric

fineweb_edu = Dataset(train=FINEWEB_EDU)
dclm_edu = Dataset(train=DCLM_EDU)
stack_edu = Dataset(train=STACK_EDU)
finemath = Dataset(train=FINEMATH)
infiwebmath = Dataset(train=INFIWEBMATH)
cosmopedia = Dataset(train=COSMOPEDIA_V2)
stackexchange = Dataset(train=STACKEXCHANGE)
pes2o = Dataset(train=PES2O)
hermes_lm = Dataset(train=HERMES_FUNCTION_CALLING_LM)
smoltalk_apigen_aliased_lm = Dataset(train=SMOLTALK_APIGEN_ALIASED_LM)
stackexchange_preferences = Dataset(train=STACKEXCHANGE_PREFERENCES)
smoltalk = Dataset(train=SMOLTALK)
smoltalk_magpie = Dataset(train=SMOLTALK_MAGPIE, test=SMOLTALK_MAGPIE_TEST)
smoltalk_constraints = Dataset(train=SMOLTALK_CONSTRAINTS, test=SMOLTALK_CONSTRAINTS_TEST)
smoltalk_openhermes = Dataset(train=SMOLTALK_OPENHERMES)
smoltalk_apigen = Dataset(train=SMOLTALK_APIGEN, test=SMOLTALK_APIGEN_TEST)
smoltalk_apigen_decision = Dataset(train=SMOLTALK_APIGEN_DECISION, test=SMOLTALK_APIGEN_DECISION_TEST)
smoltalk_apigen_aliased = Dataset(train=SMOLTALK_APIGEN_ALIASED, test=SMOLTALK_APIGEN_ALIASED_TEST)
gsm8k = Dataset(train=GSM8K, test=GSM8K_TEST)
when2call = Dataset(train=WHEN2CALL, test=WHEN2CALL_TEST)
squad_v2 = Dataset(train=SQUAD_V2, validation=SQUAD_V2_VAL)
hotpot = Dataset(train=HOTPOT, validation=HOTPOT_VAL)
synthqa = Dataset(train=SYNTHQA, test=SYNTHQA_TEST)
teapot_chat = Dataset(train=TEAPOT_CHAT)
chartqa = Dataset(train=CHARTQA, validation=CHARTQA_VAL)
textvqa = Dataset(train=TEXTVQA, validation=TEXTVQA_VAL)
coco_captions = Dataset(train=COCO_CAPTIONS, validation=COCO_CAPTIONS_VAL)
arc_easy = Dataset(train=ARC_EASY, validation=ARC_EASY_VAL)
hellaswag = Dataset(train=HELLASWAG, validation=HELLASWAG_VAL)
piqa = Dataset(train=PIQA, validation=PIQA_VAL)
winogrande = Dataset(train=WINOGRANDE, validation=WINOGRANDE_VAL)
coqa = Dataset(train=COQA, validation=COQA_VAL)
drop = Dataset(train=DROP, validation=DROP_VAL)
hermes = Dataset(train=HERMES_FUNCTION_CALLING)
ultrachat = Dataset(train=ULTRACHAT, test=ULTRACHAT_TEST)
alpaca = Dataset(train=ALPACA)


class _RowDataset:
    """In-memory rows with the shuffle call the streaming trainer uses."""

    def __init__(self, rows: list[dict]):
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)

    def shuffle(self, seed: int | None = None, buffer_size: int | None = None, **_kwargs):
        copied = list(self._rows)
        random.Random(seed).shuffle(copied)
        return _RowDataset(copied)


def _cache_file(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, temporary)
    temporary.replace(dest)
    return dest


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


_PIQA_ZIP = "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip"
_BFCL_BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
_BFCL_FILES = {
    "simple": "BFCL_v3_simple.json",
    "multiple": "BFCL_v3_multiple.json",
    "parallel": "BFCL_v3_parallel.json",
    "irrelevance": "BFCL_v3_irrelevance.json",
}


def _open_piqa(split: str) -> _RowDataset:
    files = {
        "train": ("train.jsonl", "train-labels.lst"),
        "validation": ("dev.jsonl", "dev-labels.lst"),
    }
    if split not in files:
        raise ValueError(f"PIQA split must be train or validation, got {split}")
    data_name, label_name = files[split]
    root = Path.home() / ".cache" / "teapot_trainer" / "piqa"
    archive_path = _cache_file(_PIQA_ZIP, root / "physicaliqa-train-dev.zip")
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        data_member = next(name for name in names if name.endswith("/" + data_name) or name == data_name)
        label_member = next(name for name in names if name.endswith("/" + label_name) or name == label_name)
        raw_rows = archive.read(data_member).decode().splitlines()
        labels = archive.read(label_member).decode().splitlines()
    rows = []
    for line, label in zip(raw_rows, labels):
        if not line.strip():
            continue
        row = json.loads(line)
        row["label"] = int(str(label).strip())
        rows.append(row)
    return _RowDataset(rows)


def _open_bfcl(category: str) -> _RowDataset:
    filename = _BFCL_FILES.get(category)
    if filename is None:
        raise ValueError(f"Unknown BFCL category: {category}")
    root = Path.home() / ".cache" / "teapot_trainer" / "bfcl"
    data_path = _cache_file(f"{_BFCL_BASE}/{filename}", root / filename)
    rows = _read_jsonl(data_path)
    if category == "irrelevance":
        for row in rows:
            row["ground_truth"] = None
        return _RowDataset(rows)
    answer_path = _cache_file(f"{_BFCL_BASE}/possible_answer/{filename}", root / "possible_answer" / filename)
    answers = {row.get("id"): row.get("ground_truth") for row in _read_jsonl(answer_path)}
    for row in rows:
        row["ground_truth"] = answers.get(row.get("id"))
    return _RowDataset(rows)


def open_dataset(src: DatasetSourceConfig, streaming: bool):
    # The AlpacaEval loader is a dataset script. Current `datasets` will not run it.
    if src.name == "ybisk/piqa":
        return _open_piqa(src.split)
    if src.name == "gorilla-llm/Berkeley-Function-Calling-Leaderboard":
        return _open_bfcl(src.subset or "simple")
    if src.name == "tatsu-lab/alpaca_eval":
        return load_dataset(
            "json",
            data_files="https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json",
            split="train",
            streaming=streaming,
        )
    # peS2o / RedPajama still ship dataset scripts; datasets≥4 refuses them. Load shards directly.
    if src.name == "allenai/peS2o":
        version = src.subset or "v2"
        data_files = [
            f"https://huggingface.co/datasets/allenai/peS2o/resolve/main/data/{version}/train-{index:05d}-of-00020.json.gz"
            for index in range(20)
        ]
        return load_dataset("json", data_files=data_files, split="train", streaming=streaming)
    if src.name == "togethercomputer/RedPajama-Data-1T" and src.subset == "stackexchange":
        return load_dataset(
            "json",
            data_files="https://data.together.xyz/redpajama-data-1T/v1.0.0/stackexchange/stackexchange.jsonl",
            split="train",
            streaming=streaming,
        )
    kwargs = {"split": src.split, "streaming": streaming}
    # These benchmarks publish one train split. The preset split stays test so
    # eval sees the benchmark instead of a 5% train holdout.
    if src.split == "test" and src.name in {
        "google/IFEval",
        "HuggingFaceH4/mt_bench_prompts",
        "lmarena-ai/arena-hard-auto-v0.1",
    }:
        kwargs["split"] = "train"
    try:
        if src.subset:
            return load_dataset(src.name, src.subset, **kwargs)
        return load_dataset(src.name, **kwargs)
    except Exception:
        if src.subset:
            return load_dataset(src.name, **kwargs)
        raise


def is_hf_parquet_source(src: DatasetSourceConfig | str) -> bool:
    name = getattr(src, "name", src)
    return isinstance(name, str) and "/" in name and not str(name).startswith((".", "/", "~"))


def _arrow_examples_iterable(dataset):
    inner = getattr(dataset, "_ex_iterable", None)
    seen: set[int] = set()
    while inner is not None and id(inner) not in seen:
        seen.add(id(inner))
        files = getattr(getattr(inner, "kwargs", None), "get", None)
        if callable(files) and inner.kwargs.get("files"):
            return inner
        if hasattr(inner, "generate_tables_fn") and isinstance(getattr(inner, "kwargs", None), dict):
            return inner
        inner = getattr(inner, "ex_iterable", None)
    return None


def parquet_shard_files(dataset) -> list[str]:
    inner = _arrow_examples_iterable(dataset)
    if inner is None:
        return []
    files = inner.kwargs.get("files") or []
    return [str(item) for item in files]


_REPO_SIZE_CACHE: dict[str, dict[str, int]] = {}


def _hf_url_parts(url: str) -> tuple[str, str] | None:
    prefix = "hf://datasets/"
    if not url.startswith(prefix) or "@" not in url:
        return None
    rest = url[len(prefix) :]
    repo, right = rest.split("@", 1)
    if "/" not in right:
        return None
    _rev, path = right.split("/", 1)
    return repo, path


def parquet_shard_sizes(files: list[str]) -> list[int]:
    """Byte sizes for ``hf://datasets/...`` parquet URLs. Missing sizes are 0."""
    sizes = [0] * len(files)
    needed: dict[str, list[int]] = {}
    for index, url in enumerate(files):
        parts = _hf_url_parts(url)
        if parts is None:
            continue
        repo, path = parts
        cached = _REPO_SIZE_CACHE.get(repo)
        if cached and path in cached:
            sizes[index] = cached[path]
        else:
            needed.setdefault(repo, []).append(index)
    if not needed:
        return sizes
    from huggingface_hub import HfApi

    api = HfApi()
    for repo, indexes in needed.items():
        listing = _REPO_SIZE_CACHE.setdefault(repo, {})
        for item in api.list_repo_tree(repo, repo_type="dataset", recursive=True):
            path = getattr(item, "path", None)
            size = getattr(item, "size", None)
            if path and path.endswith(".parquet") and size:
                listing[path] = int(size)
        for index in indexes:
            parts = _hf_url_parts(files[index])
            if parts is None:
                continue
            sizes[index] = listing.get(parts[1], 0)
    return sizes


def shards_to_skip(sizes: list[int], target_tokens: int, tokens_per_byte: float = 0.20) -> int:
    """Skip whole files whose estimated packed tokens stay under ``target_tokens``.

    ``tokens_per_byte`` is an underestimate so this prefers walking the last
    shard over jumping past the resume cursor. Always leaves at least one file.
    """
    if not sizes or target_tokens <= 0:
        return 0
    skipped = 0.0
    last = len(sizes) - 1
    index = 0
    while index < last:
        estimated = sizes[index] * tokens_per_byte
        if skipped + estimated >= target_tokens:
            break
        skipped += estimated
        index += 1
    remaining = target_tokens - skipped
    while remaining > 1_500_000_000 and index < last:
        skipped += sizes[index] * tokens_per_byte
        index += 1
        remaining = target_tokens - skipped
    return index


def skip_prefix_shards(dataset, count: int):
    """Start a streaming parquet dataset at shard ``count`` without opening earlier files."""
    if count <= 0:
        return dataset
    inner = _arrow_examples_iterable(dataset)
    if inner is None:
        raise SystemExit("cannot shard-skip this streaming dataset (no parquet file list)")
    total = int(getattr(inner, "num_shards", 0) or 0)
    if total <= 1:
        return dataset
    count = min(int(count), total - 1)
    state = inner._init_state_dict()
    state["shard_idx"] = count
    if "shard_example_idx" in state:
        state["shard_example_idx"] = 0
    return dataset


def holdout_membership(key: str, ratio: float, seed: int) -> bool:
    """True when this example belongs to the train-split holdout."""
    if ratio <= 0:
        return False
    digest = hashlib.md5(f"{seed}:{key[:500]}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") / 2**32
    return bucket < ratio


def encode_pair(tokenizer, prompt: str, answer: str, seq_len: int) -> dict | None:
    """Mask the prompt. Left-truncate so the supervised answer still fits.

    The plain format still ends the prompt with a newline and the tokenizer end
    token. Any other format keeps the template text and, when that format's
    stop string is one vocabulary token, supervises that stop instead.
    """
    if answer == NO_REFERENCE:
        return None
    answer = (answer or "").strip()
    prompt = prompt or ""
    if not answer or not prompt.strip():
        return None
    plain = current_chat_format().name == "plain"
    if plain and not prompt.endswith("\n"):
        prompt += "\n"
    end = supervised_end(tokenizer)
    eos = (tokenizer.eos_token or "") if end is None else end
    full_ids = tokenizer.encode(prompt + answer + eos, add_special_tokens=False)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        answer_ids = tokenizer.encode(answer + eos, add_special_tokens=False)
        full_ids = prompt_ids + answer_ids
    else:
        answer_ids = full_ids[len(prompt_ids) :]
    if not answer_ids:
        return None
    overflow = len(full_ids) - seq_len
    if overflow > 0:
        if overflow >= len(prompt_ids):
            full_ids = answer_ids[-seq_len:]
            labels = list(full_ids)
        else:
            prompt_ids = prompt_ids[overflow:]
            full_ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + list(answer_ids)
    else:
        labels = [-100] * (len(full_ids) - len(answer_ids)) + list(answer_ids)
    if len(labels) != len(full_ids) or all(token == -100 for token in labels):
        return None
    return {"input_ids": list(full_ids), "labels": list(labels)}


def row_text(src: DatasetSourceConfig, row: dict) -> str:
    if src.preprocess_fn:
        row = src.preprocess_fn(row)
    value = row.get(src.text_column, row.get("text", row.get("content", "")))
    return value if isinstance(value, str) else ""


def row_pairs(src: DatasetSourceConfig, row: dict) -> list[tuple[str, str]]:
    if src.preprocess_fn:
        row = src.preprocess_fn(row)
    if not src.chat_template_fn:
        return []
    return as_pairs(src.chat_template_fn(row))


def _chat_overflows(tokenizer, prompt: str, answer: str, seq_len: int) -> bool:
    """True when the rendered turn is longer than the position window."""
    end = supervised_end(tokenizer)
    eos = (tokenizer.eos_token or "") if end is None else end
    return len(tokenizer.encode(prompt + answer + eos, add_special_tokens=False)) > seq_len


def _retrieval_turns(src: DatasetSourceConfig, row: dict, pairs: list[tuple[str, str]]):
    """Histories the retriever can pack, aligned with the rendered pairs.

    A single user turn has nothing earlier to retrieve, so it stays on the
    ordinary left-truncated prompt.
    """
    fn = src.chat_template_fn
    if fn is messages_format and isinstance(row.get("messages"), list):
        turns = assistant_histories(row.get("messages"))
    elif fn is format_hermes:
        turns = hermes_turns(row)
    else:
        return None
    if len(turns) != len(pairs):
        return None
    if any(gold != answer for (_, gold), (_, answer) in zip(turns, pairs)):
        return None
    return turns


def iterate_encoded(
    src: DatasetSourceConfig,
    tokenizer,
    seq_len: int,
    *,
    is_eval: bool = False,
    holdout_ratio: float = 0.05,
    seed: int = 42,
    rows: list[dict] | None = None,
    skip_shards: int = 0,
) -> Iterator[dict]:
    """Yield fixed trainer examples.

    Train and eval of a ``split='train'`` source share a hash holdout so the
    eval slice is not trained on. Test and validation splits are used whole.
    """

    def source_rows():
        if rows is not None:
            yield from rows
            return
        dataset = open_dataset(src, streaming=True)
        if not is_eval:
            # SQuAD v2's first ~2k rows are all answerable, so the buffer has to
            # reach past them or a short run never sees an abstention.
            buffer = 4096 if "squad" in (src.name or "") else 512
            dataset = dataset.shuffle(seed=seed, buffer_size=buffer)
        if skip_shards:
            dataset = skip_prefix_shards(dataset, skip_shards)
        for row in dataset:
            yield row

    use_holdout = src.split == "train" and holdout_ratio > 0

    # Pretrain documents are raw text. chat_format does not wrap them.
    if not src.is_sft:
        buffer: list[int] = []
        eos_id = tokenizer.eos_token_id
        for row in source_rows():
            text = row_text(src, row)
            if not text:
                continue
            if use_holdout:
                held = holdout_membership(text, holdout_ratio, seed)
                if held != is_eval:
                    continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            if eos_id is not None:
                ids = ids + [eos_id]
            buffer.extend(ids)
            while len(buffer) >= seq_len:
                chunk = buffer[:seq_len]
                buffer = buffer[seq_len:]
                yield {"input_ids": chunk, "labels": list(chunk)}
        return

    for row in source_rows():
        worked = src.preprocess_fn(row) if src.preprocess_fn else row
        pairs = as_pairs(src.chat_template_fn(worked)) if src.chat_template_fn else []
        turns = _retrieval_turns(src, worked, pairs)
        for index, (prompt, answer) in enumerate(pairs):
            if use_holdout:
                held = holdout_membership(prompt + "\n" + answer, holdout_ratio, seed)
                if held != is_eval:
                    continue
            encoded = encode_pair(tokenizer, prompt, answer, seq_len)
            if encoded is None:
                continue
            if src.token_loss_weight_fn is not None:
                encoded["loss_weights"] = [float(value) for value in src.token_loss_weight_fn(encoded, tokenizer)]
            history = turns[index][0] if turns is not None else None
            if history and _chat_overflows(tokenizer, prompt, answer, seq_len) and split_conversation(history)[2]:
                encoded["messages"] = history
                encoded["answer"] = answer
            image = worked.get(IMAGE_ROW_KEY)
            if image is not None:
                encoded["image"] = image
            yield encoded


class DatasetRegistry:
    """Load, encode, and mix sources. One generator is bound to one source."""

    @staticmethod
    def prepare_dataset_splits(
        sources: list[Any],
        tokenizer,
        seq_len: int,
        is_eval: bool = False,
        holdout_ratio: float = 0.05,
        seed: int = 42,
        skip_shards: list[int] | None = None,
    ):
        streams = []
        for index, src in enumerate(sources):
            skipped = 0 if not skip_shards else int(skip_shards[index])
            streams.append(
                iterate_encoded(
                    src,
                    tokenizer,
                    seq_len,
                    is_eval=is_eval,
                    holdout_ratio=holdout_ratio,
                    seed=seed,
                    skip_shards=skipped,
                )
            )
        return streams
