"""Graft a frozen SigLIP encoder onto a 777M teapot checkpoint.

The language model, MiniLM retriever, vocab, and looped recurrence stay as
they are. This script loads that text checkpoint with teapottrainer, attaches
``TeapotVLForCausalLM`` (SigLIP-B/16 at 512px, pixel-shuffle r=2, up to 4
local tiles plus a global thumbnail, MLP into hidden size 1536), and writes a
new checkpoint that later SFT can load.
It does not train.

Usage::

    pip install -e ".[vision]"
    python graft_777m_vision.py \\
        --checkpoint teapotai/teapot1large \\
        --revision 49baab-pretrain_end \\
        --output ./grafted-777m-vl

A local 777M directory works the same way::

    python graft_777m_vision.py \\
        --checkpoint runs/teapot-SmolLM2-135M-49baab/checkpoints/pretrain_end \\
        --output ./grafted-777m-vl

If the real 777M weights are not on the machine, run the tiny smoke path.
It builds a random teapot of the same width, heads, SwiGLU, vocab, and
MiniLM-shaped retriever (two layers instead of 25), grafts a tiny random
SigLIP, reloads the saved checkpoint, and runs a text-only forward::

    python graft_777m_vision.py --smoke-tiny --output /tmp/graft-777m-smoke

The 777M tokenizer already fills all 49,152 ids, so ``<image>`` is appended
as one extra row. The original text embedding rows are left unchanged.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, SiglipConfig

import teapottrainer.modeling_teapot  # noqa: F401  registers TeapotForCausalLM
import teapottrainer.modeling_teapot_vl  # noqa: F401  registers TeapotVLForCausalLM
from teapottrainer.modeling_teapot import TeapotConfig, TeapotForCausalLM
from teapottrainer.modeling_teapot_vl import (
    GRAFT_MAX_IMAGE_TILES,
    GRAFT_PIXEL_SHUFFLE_R,
    GRAFT_VISION_NAME,
    IMAGE_TOKEN,
    TeapotVLConfig,
    TeapotVLForCausalLM,
)

# Locked 777M text shape. The graft refuses a checkpoint that is not this LM.
ARCH_777M = {
    "hidden_size": 1536,
    "num_hidden_layers": 25,
    "num_attention_heads": 12,
    "num_key_value_heads": 3,
    "intermediate_size": 4608,
    "vocab_size": 49152,
    "head_dim": 128,
}
MINILM_HIDDEN = 384
SIDE_CAR_NAMES = (
    "chat_template.jinja",
    "generation_config.json",
    "formatting.py",
    "chat_formats.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
PACKAGE_SIDE_CARS = ("formatting.py", "chat_formats.py")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load a 777M teapot checkpoint, graft a frozen SigLIP-B/16-512 "
            "encoder plus an MLP projector, and save a VL checkpoint for later SFT."
        )
    )
    parser.add_argument(
        "--checkpoint",
        help="Local 777M directory or Hugging Face id. Use revision 49baab-pretrain_end for the finished base.",
    )
    parser.add_argument("--revision", default=None, help="Hub revision when --checkpoint is a repo id.")
    parser.add_argument("--output", required=True, help="Directory for the grafted checkpoint.")
    parser.add_argument(
        "--vision-name",
        default=GRAFT_VISION_NAME,
        help=f"Pretrained vision encoder (default {GRAFT_VISION_NAME}).",
    )
    parser.add_argument(
        "--pixel-shuffle-r",
        type=int,
        default=GRAFT_PIXEL_SHUFFLE_R,
        help="Pixel-shuffle factor. 2 turns a 512px SigLIP tile into 256 LM tokens.",
    )
    parser.add_argument(
        "--max-image-tiles",
        type=int,
        default=GRAFT_MAX_IMAGE_TILES,
        help="Max local 512px tiles for a large image. A global thumbnail is added when the image is split.",
    )
    parser.add_argument(
        "--smoke-tiny",
        action="store_true",
        help="Ignore --checkpoint and graft a tiny random 777M-shaped model.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def resolve_checkpoint(checkpoint: str, revision: str | None) -> Path:
    path = Path(checkpoint)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    local = snapshot_download(repo_id=checkpoint, revision=revision)
    return Path(local)


def assert_777m_text_config(config, *, require_full_depth: bool = True) -> None:
    problems = []
    for key, want in ARCH_777M.items():
        if key == "num_hidden_layers" and not require_full_depth:
            continue
        got = getattr(config, key, None)
        if key == "head_dim" and got is None:
            hidden = int(getattr(config, "hidden_size", 0) or 0)
            heads = int(getattr(config, "num_attention_heads", 0) or 0)
            got = hidden // heads if heads else None
        if got != want:
            problems.append(f"{key}: checkpoint {got}, expected {want}")
    embedder = getattr(config, "embedder_config", None) or {}
    hidden = embedder.get("hidden_size") if isinstance(embedder, dict) else None
    if hidden != MINILM_HIDDEN:
        problems.append(f"embedder hidden_size: checkpoint {hidden}, expected MiniLM {MINILM_HIDDEN}")
    name = str(getattr(config, "embedder_name", "") or "")
    if "MiniLM-L6-v2" not in name and "minilm" not in name.lower():
        problems.append(f"embedder_name: checkpoint {name!r}, expected all-MiniLM-L6-v2")
    if problems:
        detail = "\n  ".join(problems)
        raise SystemExit(f"checkpoint is not the locked 777M text model:\n  {detail}")


def _copy_sidecar_files(source: Path | None, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if source is not None:
        for name in SIDE_CAR_NAMES:
            src = source / name
            if src.is_file() and not (output / name).exists():
                shutil.copy2(src, output / name)
        embed_dir = source / "teapot_embedding"
        if embed_dir.is_dir():
            dest = output / "teapot_embedding"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(embed_dir, dest)
    package = Path(__file__).resolve().parent / "teapottrainer"
    for name in PACKAGE_SIDE_CARS:
        dest = output / name
        src = package / name
        if not dest.exists() and src.is_file():
            shutil.copy2(src, dest)
    # Remote-code load needs both modeling files beside config.json.
    for name in ("modeling_teapot.py", "modeling_teapot_vl.py"):
        dest = output / name
        src = package / name
        if src.is_file():
            shutil.copy2(src, dest)


def _text_state(model) -> dict[str, torch.Tensor]:
    skip = ("vision.", "vision_projector.")
    return {
        key: value.detach().cpu().contiguous()
        for key, value in model.state_dict().items()
        if not key.startswith(skip)
    }


def assert_text_weights_intact(before: dict[str, torch.Tensor], after_model, vocab_rows: int) -> None:
    after = after_model.state_dict()
    for key, tensor in before.items():
        if key not in after:
            raise SystemExit(f"graft dropped text tensor {key}")
        grafted = after[key].detach().cpu()
        if key in {"model.embed_tokens.weight", "lm_head.weight"} and grafted.shape[0] != tensor.shape[0]:
            if grafted.shape[0] < tensor.shape[0] or not torch.equal(grafted[: tensor.shape[0]], tensor):
                raise SystemExit(f"graft changed original rows of {key}")
            continue
        if tuple(grafted.shape) != tuple(tensor.shape) or not torch.equal(grafted, tensor):
            raise SystemExit(f"graft changed text tensor {key}")
    rows = int(after_model.get_input_embeddings().weight.shape[0])
    if rows < vocab_rows:
        raise SystemExit(f"grafted embeddings have {rows} rows, expected at least {vocab_rows}")


def build_vl_from_text(
    text_model: TeapotForCausalLM,
    *,
    vision_name: str,
    pixel_shuffle_r: int,
    max_image_tiles: int = GRAFT_MAX_IMAGE_TILES,
    vision_config: dict | None = None,
    pretrained_vision=None,
) -> TeapotVLForCausalLM:
    data = text_model.config.to_dict()
    data["model_type"] = "teapot_vl"
    data["architectures"] = ["TeapotVLForCausalLM"]
    data["vision_name"] = vision_name
    data["pixel_shuffle_r"] = int(pixel_shuffle_r)
    data["max_image_tiles"] = int(max_image_tiles)
    data["image_token"] = IMAGE_TOKEN
    data["freeze_vision"] = True
    data["freeze_embedder"] = True
    data["vision_config"] = vision_config
    data.pop("auto_map", None)
    # Keep the source MiniLM config. Do not call build_vl_config: that helper
    # still targets the 16x768 teapot1beta embedder.
    config = TeapotVLConfig(**{k: v for k, v in data.items() if k != "transformers_version"})
    config._attn_implementation = "sdpa"
    vl = TeapotVLForCausalLM(config)
    if pretrained_vision is not None:
        vl.vision.load_state_dict(pretrained_vision.state_dict())
        vl.config.vision_config = pretrained_vision.config.to_dict()
    missing, unexpected = vl.load_state_dict(text_model.state_dict(), strict=False)
    unexpected = [key for key in unexpected if not key.startswith(("vision.", "vision_projector."))]
    bad_missing = [
        key
        for key in missing
        if not key.startswith(("vision.", "vision_projector.")) and key != "lm_head.weight"
    ]
    if unexpected or bad_missing:
        raise SystemExit(
            "text checkpoint tensors do not match the VL model.\n"
            f"  missing: {bad_missing}\n  unexpected: {unexpected}"
        )
    vl.freeze_sidecars()
    return vl


def graft_checkpoint(
    source_dir: Path,
    output_dir: Path,
    *,
    vision_name: str,
    pixel_shuffle_r: int,
    max_image_tiles: int = GRAFT_MAX_IMAGE_TILES,
    require_full_depth: bool = True,
    vision_config: dict | None = None,
    pretrained_vision=None,
    tokenizer=None,
) -> TeapotVLForCausalLM:
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(source_dir, trust_remote_code=True)
    text_model = TeapotForCausalLM.from_pretrained(source_dir, dtype=torch.float32)
    assert_777m_text_config(text_model.config, require_full_depth=require_full_depth)
    before = _text_state(text_model)
    vocab_rows = int(text_model.get_input_embeddings().weight.shape[0])

    if pretrained_vision is None and vision_config is None:
        pretrained_vision = AutoModel.from_pretrained(vision_name)
        vision_config = pretrained_vision.config.to_dict()

    vl = build_vl_from_text(
        text_model,
        vision_name=vision_name,
        pixel_shuffle_r=pixel_shuffle_r,
        max_image_tiles=max_image_tiles,
        vision_config=vision_config,
        pretrained_vision=pretrained_vision,
    )
    vl.ensure_image_token(tokenizer)
    assert_text_weights_intact(before, vl, vocab_rows)

    output_dir = Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    vl.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    _copy_sidecar_files(source_dir, output_dir)
    _save_vision_processor(vl, output_dir)
    return vl


def _save_vision_processor(model: TeapotVLForCausalLM, output_dir: Path) -> None:
    """Ship the SigLIP processor next to the checkpoint when it can be loaded."""
    try:
        processor = model.vision_processor()
    except Exception:
        return
    dest = Path(output_dir) / "vision_processor"
    dest.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(dest)


def smoke_text_forward(checkpoint_dir: Path) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir, dtype=torch.float32, trust_remote_code=True
    )
    model.eval()
    prompt = "User: What is 2 + 2?\n\nAssistant:\n"
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"]
    if input_ids.numel() == 0:
        input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    with torch.no_grad():
        output = model(input_ids=input_ids, labels=input_ids)
    if output.loss is None or not torch.isfinite(output.loss):
        raise SystemExit("text-only forward did not return a finite loss")
    image_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
    return {
        "loss": float(output.loss),
        "logits": tuple(output.logits.shape),
        "image_token_id": int(image_id) if image_id is not None else None,
        "model_type": type(model).__name__,
        "num_image_tokens": int(getattr(model.config, "num_image_tokens", 0) or 0),
        "pixel_shuffle_r": int(getattr(model.config, "pixel_shuffle_r", 0) or 0),
        "max_image_tiles": int(getattr(model.config, "max_image_tiles", 1) or 1),
        "vision_name": getattr(model.config, "vision_name", None),
    }


def _tiny_embedder_config() -> dict:
    from transformers import BertConfig

    return BertConfig(
        vocab_size=128,
        hidden_size=MINILM_HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=12,
        intermediate_size=1536,
        max_position_embeddings=32,
    ).to_dict()


def _tiny_vision_config() -> dict:
    return SiglipConfig(
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=64,
            patch_size=16,
        ),
        text_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            vocab_size=64,
        ),
    ).to_dict()


def _smoke_tokenizer(vocab_size: int = 49152):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    for index in range(3, vocab_size):
        vocab[f"tok{index}"] = index
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        bos_token="<|endoftext|>",
        eos_token="<|im_end|>",
    )
    tokenizer.model_max_length = 2048
    return tokenizer


def build_tiny_777m_checkpoint(directory: Path, seed: int = 0) -> Path:
    """Random teapot with the 777M width / GQA / vocab / MiniLM shape, 2 layers."""
    torch.manual_seed(seed)
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    config = TeapotConfig(
        vocab_size=49152,
        hidden_size=1536,
        num_hidden_layers=2,
        num_attention_heads=12,
        num_key_value_heads=3,
        intermediate_size=4608,
        max_position_embeddings=2048,
        pack_context_length=2048,
        rope_theta=500_000.0,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        bos_token_id=0,
        eos_token_id=2,
        pad_token_id=0,
        embedder_name="sentence-transformers/all-MiniLM-L6-v2",
        embedder_config=_tiny_embedder_config(),
        embedder_max_length=32,
    )
    config._attn_implementation = "sdpa"
    model = TeapotForCausalLM(config)
    tokenizer = _smoke_tokenizer(49152)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory


def run_smoke_tiny(output_dir: Path, seed: int = 0) -> dict:
    source = Path(output_dir).with_name(Path(output_dir).name + "-text")
    build_tiny_777m_checkpoint(source, seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(source)
    graft_checkpoint(
        source,
        output_dir,
        vision_name="tiny-random-siglip",
        pixel_shuffle_r=2,
        max_image_tiles=1,
        require_full_depth=False,
        vision_config=_tiny_vision_config(),
        tokenizer=tokenizer,
    )
    result = smoke_text_forward(Path(output_dir))
    result["source"] = str(source)
    result["note"] = (
        "Real 777M weights were not used. Smoke grafted a random 2-layer model "
        "with the locked 777M width, heads, SwiGLU, vocab, and MiniLM-shaped retriever."
    )
    return result


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output = Path(args.output)
    if args.smoke_tiny:
        result = run_smoke_tiny(output, seed=args.seed)
        print("smoke-tiny ok")
        for key, value in result.items():
            print(f"  {key}: {value}")
        return
    if not args.checkpoint:
        raise SystemExit("pass --checkpoint, or --smoke-tiny when 777M weights are absent")
    source = resolve_checkpoint(args.checkpoint, args.revision)
    graft_checkpoint(
        source,
        output,
        vision_name=args.vision_name,
        pixel_shuffle_r=args.pixel_shuffle_r,
        max_image_tiles=args.max_image_tiles,
        require_full_depth=True,
    )
    result = smoke_text_forward(output)
    print(f"grafted checkpoint written to {output}")
    for key, value in result.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
