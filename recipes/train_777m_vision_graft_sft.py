# pip uninstall -y teapottrainer
# pip install -U "teapottrainer[vision] @ git+https://github.com/zakerytclarke/teapot_trainer.git@cursor/vision-graft-sft-7b35"

import teapottrainer
assert teapottrainer.__version__ >= "0.1.17", teapottrainer.__version__
print("teapottrainer", teapottrainer.__version__)

from teapottrainer import (
    CHARTQA,
    CHARTQA_VAL,
    CheckpointRule,
    COCO_CAPTIONS,
    COCO_CAPTIONS_VAL,
    DatasetSpec,
    HERMES_FUNCTION_CALLING,
    ModelConfig,
    SMOLTALK_APIGEN,
    SMOLTALK_APIGEN_TEST,
    SMOLTALK_CONSTRAINTS_TEST,
    SMOLTALK_OPENHERMES,
    SQUAD_V2,
    SQUAD_V2_VAL,
    SYNTHQA_ANSWERABLE,
    SYNTHQA_CONTRASTIVE,
    SYNTHQA_TEST,
    SYNTHQA_UNANSWERABLE,
    TEXTVQA,
    TEXTVQA_VAL,
    TEAPOT_CHAT,
    TeapotTrainer,
    TeapotVLForCausalLM,
    TrainingConfig,
    TrainingPhase,
    ULTRACHAT,
    build_vl_config,
)


def build_vl_config_graft(**kwargs):
    cfg = build_vl_config(**kwargs)
    cfg.vision_name = "google/siglip-base-patch16-512"
    cfg.vision_config = None
    cfg.pixel_shuffle_r = 2
    cfg.max_image_tiles = 4
    cfg.num_image_tokens = 256
    cfg.embedder_name = "sentence-transformers/all-MiniLM-L6-v2"
    cfg.embedder_config = None
    cfg.freeze_vision = True
    cfg.freeze_embedder = True
    return cfg


sft = TrainingPhase(
    name="vl_sft",
    token_budget=40_000_000,
    lr=1e-4,
    compile=False,
    task_eval=True,
    eval_during=True,
    checkpoint=CheckpointRule(every_tokens=10_000_000),
    datasets=[
        DatasetSpec(source=TEAPOT_CHAT, target_tokens=8_000_000, weight=4.0),
        DatasetSpec(source=SYNTHQA_ANSWERABLE, target_tokens=5_000_000, weight=4.0),
        DatasetSpec(source=SYNTHQA_UNANSWERABLE, target_tokens=3_000_000, weight=4.0),
        DatasetSpec(source=SYNTHQA_CONTRASTIVE, target_tokens=3_000_000, weight=4.0),
        DatasetSpec(source=SQUAD_V2, target_tokens=3_000_000, weight=2.0),
        DatasetSpec(source=ULTRACHAT, target_tokens=4_000_000, weight=2.0),
        DatasetSpec(source=SMOLTALK_OPENHERMES, target_tokens=3_000_000, weight=2.0),
        DatasetSpec(source=SMOLTALK_APIGEN, target_tokens=3_000_000, weight=2.0),
        DatasetSpec(source=HERMES_FUNCTION_CALLING, target_tokens=2_000_000, weight=1.5),
        DatasetSpec(source=CHARTQA, target_tokens=3_000_000, weight=2.0),
        DatasetSpec(source=TEXTVQA, target_tokens=2_000_000, weight=2.0),
        DatasetSpec(source=COCO_CAPTIONS, target_tokens=1_000_000, weight=1.5),
    ],
    eval_datasets=[
        DatasetSpec(source=TEAPOT_CHAT, target_tokens=200_000),
        DatasetSpec(source=SYNTHQA_TEST, target_tokens=200_000),
        DatasetSpec(source=SQUAD_V2_VAL, target_tokens=200_000),
        DatasetSpec(source=SMOLTALK_APIGEN_TEST, target_tokens=100_000),
        DatasetSpec(source=SMOLTALK_CONSTRAINTS_TEST, target_tokens=100_000),
        DatasetSpec(source=CHARTQA_VAL, target_tokens=100_000),
        DatasetSpec(source=TEXTVQA_VAL, target_tokens=100_000),
        DatasetSpec(source=COCO_CAPTIONS_VAL, target_tokens=100_000),
    ],
)

config = TrainingConfig(
    model=ModelConfig(
        model_type="custom",
        hidden_size=1536,
        layers=25,
        heads=12,
        kv_heads=3,
        intermediate=4608,
        seq_len=2048,
        custom_config_cls=build_vl_config_graft,
        custom_model_cls=TeapotVLForCausalLM,
    ),
    phases=[sft],
    init_from="teapotai/teapot1large",
    tokenizer="teapotai/teapot1large",
    chat_format="smollm",
    batch_size=1,
    grad_accum=16,
    lr=1e-4,
    output_dir="./runs/teapot-777m-vision-graft-sft-jan2",
)

if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    local = snapshot_download("teapotai/teapot1large", revision="vision-graft")
    config.init_from = local
    config.tokenizer = local
    trainer = TeapotTrainer(config)
    trainer.qualitative = True
    trainer.eval_example_cap = 64
    trainer.train(fresh=True)
