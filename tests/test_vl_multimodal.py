"""Vision-language dataset, message, and eval wiring (no GPU / no Hub weights)."""

from __future__ import annotations

from teapottrainer.datasets import CHARTQA, CHARTQA_VAL, COCO_CAPTIONS, TEXTVQA, attach_image
from teapottrainer.evals import selection_score, task_kind
from teapottrainer.formatting import IMAGE_TOKEN, format_chartqa, format_coco_caption, format_textvqa
from teapottrainer.modeling_teapot_vl import normalize_multimodal_messages


def test_vision_presets_are_namespaced_and_metric_tagged():
    assert CHARTQA.name.count("/") == 1
    assert TEXTVQA.name.count("/") == 1
    assert COCO_CAPTIONS.name.count("/") == 1
    assert task_kind(CHARTQA) == "chartqa"
    assert task_kind(CHARTQA_VAL) == "chartqa"
    assert task_kind(TEXTVQA) == "textvqa"
    assert task_kind(COCO_CAPTIONS) == "coco"
    assert CHARTQA.preprocess_fn is attach_image


def test_format_chartqa_inserts_image_token():
    prompt, answer = format_chartqa({"query": "What is the max?", "label": ["42"]})
    assert IMAGE_TOKEN in prompt
    assert "What is the max?" in prompt
    assert answer == "42"


def test_format_textvqa_majority_answer():
    prompt, answer = format_textvqa(
        {"question": "What word?", "answers": ["stop", "stop", "go"]}
    )
    assert IMAGE_TOKEN in prompt
    assert answer == "stop"


def test_format_coco_caption():
    prompt, answer = format_coco_caption(
        {"sentences": [{"raw": "a red bus on the street"}]}
    )
    assert IMAGE_TOKEN in prompt
    assert "red bus" in answer
    prompt2, answer2 = format_coco_caption(
        {"sentences_raw": ["A cat on a sofa.", "A feline sitting indoors."]}
    )
    assert IMAGE_TOKEN in prompt2
    assert "cat" in answer2.lower()


def test_normalize_multimodal_hf_content_list():
    class _Img:
        def convert(self, _mode):
            return self

    img = _Img()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Explain this"},
            ],
        }
    ]
    text_messages, images = normalize_multimodal_messages(messages)
    assert len(images) == 1
    assert text_messages[0]["role"] == "user"
    assert text_messages[0]["content"].startswith(IMAGE_TOKEN)
    assert "Explain this" in text_messages[0]["content"]


def test_selection_score_includes_vqa_leaves():
    score = selection_score(
        {
            "teapot-chat/train/chat_f1": 0.5,
            "HuggingFaceM4/ChartQA/val/vqa_f1": 0.25,
            "HuggingFaceM4/ChartQA/val/support": 10.0,
        }
    )
    assert score is not None
    assert abs(score - 0.375) < 1e-6
