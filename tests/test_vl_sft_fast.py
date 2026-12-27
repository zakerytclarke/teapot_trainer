"""The 12-hour VL recipe stays inside the mix that kept the fast run quick."""

from train_vl_sft_fast import NUM_IMAGE_TOKENS, TOKEN_BUDGET, build_config
from teapottrainer.datasets import (
    CHARTQA,
    COCO_CAPTIONS,
    COQA,
    HOTPOT,
    HOTPOT_CONTRASTIVE,
    SQUAD_V2_ANSWERABLE,
    SQUAD_V2_CONTRASTIVE,
    SQUAD_V2_UNANSWERABLE,
    SYNTHQA_ANSWERABLE,
    SYNTHQA_CONTRASTIVE,
    SYNTHQA_UNANSWERABLE,
    TEXTVQA,
)
from teapottrainer.formatting import (
    format_hotpot_contrastive,
    format_squad_contrastive,
    format_squad_unanswerable,
    format_synthqa_contrastive,
    format_synthqa_unanswerable,
)


VISION = {id(CHARTQA), id(TEXTVQA), id(COCO_CAPTIONS)}
ABSTAIN_FNS = {
    format_synthqa_unanswerable,
    format_synthqa_contrastive,
    format_squad_unanswerable,
    format_squad_contrastive,
    format_hotpot_contrastive,
}
ANSWERABLE = {
    id(SYNTHQA_ANSWERABLE),
    id(SQUAD_V2_ANSWERABLE),
    id(HOTPOT),
    id(COQA),
}


def test_fast_vl_recipe_fits_a_short_vision_run():
    config = build_config()
    phase = config.phases[0]
    specs = phase.datasets
    total = sum(spec.target_tokens for spec in specs)
    assert total == TOKEN_BUDGET == phase.token_budget
    assert config.batch_size == 1
    assert config.grad_accum == 16
    assert phase.lr == 1e-4
    assert NUM_IMAGE_TOKENS == 32
    assert phase.checkpoint.every_tokens == 15_000_000

    vision = sum(spec.target_tokens for spec in specs if id(spec.source) in VISION)
    abstain = sum(
        spec.target_tokens
        for spec in specs
        if getattr(spec.source, "chat_template_fn", None) in ABSTAIN_FNS
    )
    answerable = sum(spec.target_tokens for spec in specs if id(spec.source) in ANSWERABLE)
    assert vision / total >= 0.28
    assert abstain / total <= 0.06
    assert answerable > abstain * 2

    built = config.model.custom_config_cls(
        vocab_size=49152,
        hidden_size=768,
        num_hidden_layers=16,
        num_attention_heads=12,
        num_key_value_heads=4,
        intermediate_size=2048,
        max_position_embeddings=2048,
    )
    assert built.num_image_tokens == 32
