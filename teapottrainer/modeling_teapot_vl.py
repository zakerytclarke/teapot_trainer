"""Teapot LM + text RAG embedder + grafted vision tower.

``TeapotVLForCausalLM`` keeps the same packing / ``teapotembedding`` path as
``TeapotForCausalLM``, and adds a frozen SigLIP tower with a trainable MLP
projector.

Public chat interface matches other Hugging Face multimodal models:

```python
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "pic.jpg"},
            {"type": "text", "text": "Explain this"},
        ],
    }
]
model.generate(messages=messages, tokenizer=tok, max_new_tokens=64)
```

Internally, image parts become ``<image>`` placeholders in the rendered chat
string and expand to ``num_image_tokens`` projected visual embeddings.

Load an existing SFT teapot checkpoint with ``init_from`` (e.g.
``teapotai/teapot1beta``). Vision and projector weights are new; the embedder
and LM come from the checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

from .modeling_teapot import TeapotConfig, TeapotForCausalLM, build_rag_config

IMAGE_TOKEN = "<image>"
DEFAULT_VISION_NAME = "google/siglip-base-patch16-224"
DEFAULT_NUM_IMAGE_TOKENS = 32
# 777M graft default. SmolVLM-scale LMs do better with SigLIP-B/16 than SO400M.
# r=4 / 64 tokens per 512 tile is the SmolVLM-256/500 compression; the SmolVLM
# paper notes that higher shuffle ratios hurt OCR and localization. InternVL
# and Idefics3 keep r=2 (256 tokens per tile). Documents also need more than
# one squashed 512 view, so the graft tiles large images.
GRAFT_VISION_NAME = "google/siglip-base-patch16-512"
GRAFT_PIXEL_SHUFFLE_R = 2
GRAFT_MAX_IMAGE_TILES = 4


def load_image_value(value: Any):
    """Load a PIL RGB image from a path, URL-ish path, PIL image, or bytes dict."""
    if value is None:
        return None
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Vision input needs Pillow. pip install 'teapottrainer[vision]'") from exc
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            import io

            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
        if value.get("image") is not None and value.get("image") is not value:
            return load_image_value(value["image"])
    if isinstance(value, (bytes, bytearray)):
        import io

        return Image.open(io.BytesIO(value)).convert("RGB")
    if isinstance(value, (str, Path)):
        return Image.open(value).convert("RGB")
    try:
        return value.convert("RGB")
    except Exception as exc:
        raise TypeError(f"Unsupported image value: {type(value)!r}") from exc


def normalize_multimodal_messages(
    messages: list[dict] | None,
    *,
    image_token: str = IMAGE_TOKEN,
) -> tuple[list[dict], list]:
    """Convert HF multimodal ``content`` lists into string chats + ordered images.

    Accepts either plain string ``content`` or a list of parts like
    ``{"type": "image", "image": ...}`` / ``{"type": "text", "text": "..."}``.
    Image parts become ``image_token`` in the rendered text, in order.
    """
    images: list = []
    cleaned: list[dict] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").lower()
        content = message.get("content")
        if isinstance(content, str):
            text = content.strip()
            if role and text:
                cleaned.append({"role": role, "content": text})
            continue
        if not isinstance(content, list):
            continue
        chunks: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = str(part.get("type") or "").lower()
            if kind in {"image", "image_url"}:
                raw = part.get("image", part.get("image_url", part.get("url")))
                if isinstance(raw, dict) and "url" in raw and "image" not in raw and "bytes" not in raw:
                    raw = raw.get("url")
                image = load_image_value(raw)
                if image is None:
                    continue
                images.append(image)
                chunks.append(image_token)
            elif kind in {"text", "input_text"} or "text" in part:
                text = str(part.get("text") or "").strip()
                if text:
                    chunks.append(text)
        text = "\n".join(chunk for chunk in chunks if chunk).strip()
        if role and text:
            cleaned.append({"role": role, "content": text})
    return cleaned, images


class TeapotVLConfig(TeapotConfig):
    """Teapot RAG config plus a vision tower / projector."""

    model_type = "teapot_vl"

    vision_name: str = DEFAULT_VISION_NAME
    vision_config: dict | None = None
    num_image_tokens: int = DEFAULT_NUM_IMAGE_TOKENS
    # 0 keeps the older average-pool path used by the teapot1beta VL recipes.
    # 2 is the 777M graft: each 2x2 patch group becomes one LM token, 256
    # tokens per 512px SigLIP tile.
    pixel_shuffle_r: int = 0
    # 1 keeps a single squashed view. The 777M graft uses 4 local tiles plus a
    # global thumbnail when the image is larger than one encoder tile.
    max_image_tiles: int = 1
    image_token: str = IMAGE_TOKEN
    freeze_vision: bool = True
    freeze_embedder: bool = True


class VisionProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TeapotVLForCausalLM(TeapotForCausalLM):
    """TeapotForCausalLM with a SigLIP tower grafted on for native pixels."""

    config_class = TeapotVLConfig

    def __init__(self, config: TeapotVLConfig):
        super().__init__(config)
        self.vision = self._build_vision(config)
        vision_dim = self._vision_hidden_size()
        shuffle_r = int(getattr(config, "pixel_shuffle_r", 0) or 0)
        projector_in = vision_dim * (shuffle_r ** 2) if shuffle_r > 1 else vision_dim
        if shuffle_r > 1:
            config.num_image_tokens = self._shuffled_token_count(shuffle_r)
        self.vision_projector = VisionProjector(projector_in, int(config.hidden_size))
        self._vision_processor = None
        self._image_token_id: int | None = None
        self._tile_counts: list[int] | None = None
        self.freeze_sidecars()

    def freeze_sidecars(self) -> None:
        """Keep the vision tower and MiniLM retriever frozen when the config says so.

        ``from_pretrained`` rebuilds parameters after ``__init__``, so reload
        has to freeze again or later SFT would train SigLIP and MiniLM.
        """
        if getattr(self.config, "freeze_vision", True) and hasattr(self, "vision"):
            self.vision.requires_grad_(False)
            self.vision.eval()
        if getattr(self.config, "freeze_embedder", True) and hasattr(self, "embedder"):
            self.embedder.requires_grad_(False)
            self.embedder.eval()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        model = super().from_pretrained(*args, **kwargs)
        if hasattr(model, "freeze_sidecars"):
            model.freeze_sidecars()
        return model

    def _build_vision(self, config: TeapotVLConfig):
        if config.vision_config is None:
            pretrained = AutoModel.from_pretrained(config.vision_name)
            config.vision_config = pretrained.config.to_dict()
            return pretrained
        from transformers import AutoConfig

        data = dict(config.vision_config)
        model_type = data.pop("model_type", None)
        if model_type is None and "vision_config" in data:
            # SigLIP root config dict from to_dict()
            return AutoModel.from_config(AutoConfig.from_dict(config.vision_config))
        return AutoModel.from_config(AutoConfig.for_model(model_type, **data))

    def _vision_config(self):
        cfg = self.vision.config
        return getattr(cfg, "vision_config", cfg)

    def _vision_hidden_size(self) -> int:
        return int(self._vision_config().hidden_size)

    def _patch_grid_side(self) -> int:
        vision_cfg = self._vision_config()
        image_size = int(vision_cfg.image_size)
        patch_size = int(vision_cfg.patch_size)
        if image_size % patch_size:
            raise ValueError(f"image_size {image_size} is not divisible by patch_size {patch_size}.")
        return image_size // patch_size

    def _shuffled_token_count(self, shuffle_r: int) -> int:
        side = self._patch_grid_side()
        if side % shuffle_r:
            raise ValueError(f"patch grid {side} is not divisible by pixel_shuffle_r={shuffle_r}.")
        reduced = side // shuffle_r
        return reduced * reduced

    def pixel_shuffle(self, hidden: torch.Tensor, shuffle_r: int) -> torch.Tensor:
        """Fold each ``r x r`` patch neighborhood into the channel axis.

        ``hidden`` is ``[batch, patches, dim]`` on a square grid. The result is
        ``[batch, patches / r^2, dim * r^2]``.
        """
        batch, patches, dim = hidden.shape
        side = int(patches ** 0.5)
        if side * side != patches:
            raise ValueError(f"pixel shuffle needs a square patch grid, got {patches} patches.")
        if side % shuffle_r:
            raise ValueError(f"patch grid {side} is not divisible by pixel_shuffle_r={shuffle_r}.")
        hidden = hidden.view(batch, side, side, dim)
        hidden = hidden.view(batch, side // shuffle_r, shuffle_r, side // shuffle_r, shuffle_r, dim)
        hidden = hidden.permute(0, 1, 3, 2, 4, 5).contiguous()
        return hidden.view(batch, (side // shuffle_r) * (side // shuffle_r), dim * shuffle_r * shuffle_r)

    def vision_processor(self):
        if self._vision_processor is None:
            local = getattr(self.config, "_name_or_path", None) or getattr(self, "name_or_path", None)
            processor_dir = None
            if local:
                candidate = Path(str(local)) / "vision_processor"
                if candidate.is_dir():
                    processor_dir = candidate
            if processor_dir is not None:
                self._vision_processor = AutoProcessor.from_pretrained(processor_dir)
            else:
                name = getattr(self.config, "vision_name", DEFAULT_VISION_NAME)
                self._vision_processor = AutoProcessor.from_pretrained(name)
        return self._vision_processor

    def tile_size(self) -> int:
        return int(self._vision_config().image_size)

    def max_image_tiles(self) -> int:
        return max(1, int(getattr(self.config, "max_image_tiles", 1) or 1))

    def choose_tile_grid(self, width: int, height: int) -> tuple[int, int]:
        """Pick a cols x rows grid whose aspect is closest to the image.

        A single tile is used when the image already fits in one encoder view
        or when ``max_image_tiles`` is 1. Ties prefer the grid with more tiles
        when the image has more than half a tile of extra pixels, matching the
        InternVL high-resolution split.
        """
        max_tiles = self.max_image_tiles()
        tile = self.tile_size()
        if max_tiles <= 1 or max(width, height) <= tile:
            return 1, 1
        aspect = width / max(height, 1)
        best = (1, 1)
        best_diff = abs(aspect - 1.0)
        best_tiles = 1
        area = width * height
        for tiles in range(1, max_tiles + 1):
            for cols in range(1, tiles + 1):
                if tiles % cols:
                    continue
                rows = tiles // cols
                diff = abs(aspect - (cols / rows))
                prefer_more = (
                    abs(diff - best_diff) <= 1e-6
                    and tiles > best_tiles
                    and area > 0.5 * tile * tile * tiles
                )
                if diff < best_diff - 1e-6 or prefer_more:
                    best = (cols, rows)
                    best_diff = diff
                    best_tiles = tiles
        return best

    def split_image_tiles(self, image) -> list:
        """Turn one RGB image into SigLIP tiles, plus a global view when split."""
        from PIL import Image

        image = load_image_value(image)
        tile = self.tile_size()
        cols, rows = self.choose_tile_grid(*image.size)
        if cols == 1 and rows == 1:
            return [image]
        resample = getattr(Image, "Resampling", Image).BICUBIC
        canvas = image.resize((cols * tile, rows * tile), resample)
        tiles = []
        for row in range(rows):
            for col in range(cols):
                tiles.append(
                    canvas.crop((col * tile, row * tile, (col + 1) * tile, (row + 1) * tile))
                )
        tiles.append(image.resize((tile, tile), resample))
        return tiles

    def _embedder_tokenizer(self):
        """Resolve the text-retriever tokenizer (hub folder or teapot1beta subfolder)."""
        if self._embedder_tokenizer_obj is None:
            from transformers import AutoTokenizer

            name = getattr(self.config, "embedder_name", None) or "teapotai/teapotembedding"
            try:
                self._embedder_tokenizer_obj = AutoTokenizer.from_pretrained(name)
            except Exception:
                self._embedder_tokenizer_obj = AutoTokenizer.from_pretrained(
                    "teapotai/teapot1beta", subfolder="teapot_embedding"
                )
        return self._embedder_tokenizer_obj

    def ensure_image_token(self, tokenizer) -> int:
        """Register ``<image>`` on the tokenizer and resize LM embeddings if needed."""
        token = getattr(self.config, "image_token", IMAGE_TOKEN) or IMAGE_TOKEN
        added = tokenizer.add_special_tokens({"additional_special_tokens": [token]})
        if added:
            self.resize_token_embeddings(len(tokenizer))
        token_id = tokenizer.convert_tokens_to_ids(token)
        self._image_token_id = int(token_id)
        return self._image_token_id

    def image_token_id(self, tokenizer=None) -> int:
        if self._image_token_id is not None:
            return self._image_token_id
        if tokenizer is not None:
            return self.ensure_image_token(tokenizer)
        token = getattr(self.config, "image_token", IMAGE_TOKEN)
        # Fall back: unset until ensure_image_token runs.
        raise RuntimeError(f"Call ensure_image_token(tokenizer) before using {token!r}.")

    def prepare_images(self, images: list) -> torch.Tensor:
        """Split each image into SigLIP tiles and stack ``pixel_values``.

        Tile counts are stored on the model so ``encode_images`` can join the
        tiles that belong to the same source image.
        """
        tiles: list = []
        counts: list[int] = []
        for image in images:
            split = self.split_image_tiles(image)
            tiles.extend(split)
            counts.append(len(split))
        self._tile_counts = counts
        proc = self.vision_processor()
        batch = proc(images=tiles, return_tensors="pt")
        return batch["pixel_values"].to(device=self.device, dtype=self.vision_projector.net[0].weight.dtype)

    def encode_images(
        self,
        pixel_values: torch.Tensor,
        tile_counts: list[int] | None = None,
    ) -> list[torch.Tensor]:
        was_training = self.vision.training
        if getattr(self.config, "freeze_vision", True):
            self.vision.eval()
        try:
            with torch.set_grad_enabled(not getattr(self.config, "freeze_vision", True)):
                hidden = self.vision.vision_model(pixel_values=pixel_values).last_hidden_state
        finally:
            self.vision.train(was_training)
        shuffle_r = int(getattr(self.config, "pixel_shuffle_r", 0) or 0)
        if shuffle_r > 1:
            pooled = self.pixel_shuffle(hidden, shuffle_r)
        else:
            b, patches, dim = hidden.shape
            n = max(1, int(getattr(self.config, "num_image_tokens", DEFAULT_NUM_IMAGE_TOKENS)))
            if patches % n == 0:
                pooled = hidden.view(b, n, patches // n, dim).mean(dim=2)
            else:
                pooled = F.adaptive_avg_pool1d(hidden.transpose(1, 2), n).transpose(1, 2)
        per_tile = self.vision_projector(pooled.to(dtype=self.vision_projector.net[0].weight.dtype))
        counts = tile_counts if tile_counts is not None else self._tile_counts
        if not counts or sum(counts) != per_tile.size(0):
            counts = [1] * int(per_tile.size(0))
        grouped: list[torch.Tensor] = []
        offset = 0
        for count in counts:
            block = per_tile[offset : offset + count]
            grouped.append(block.reshape(-1, block.size(-1)))
            offset += count
        return grouped

    def _embed_tokens(self):
        return self.model.embed_tokens

    def expand_image_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        labels: torch.Tensor | None,
        pixel_values: torch.Tensor,
        has_image: torch.Tensor,
        image_token_id: int,
        tile_counts: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Replace each image token with that image's visual embeddings."""
        embed = self._embed_tokens()
        image_embeds = self.encode_images(pixel_values, tile_counts=tile_counts)
        bsz = input_ids.size(0)
        out_embeds, out_mask, out_labels = [], [], []
        img_i = 0
        for b in range(bsz):
            ids = input_ids[b]
            mask = (
                attention_mask[b]
                if attention_mask is not None
                else torch.ones_like(ids, dtype=torch.long)
            )
            lab = labels[b] if labels is not None else None
            pieces, masks, labs = [], [], []
            for t, tid in enumerate(ids.tolist()):
                if tid == image_token_id and bool(has_image[b]):
                    block = image_embeds[img_i]
                    n = int(block.size(0))
                    pieces.append(block)
                    masks.append(torch.ones(n, device=ids.device, dtype=mask.dtype))
                    if lab is not None:
                        labs.append(
                            torch.full((n,), -100, device=lab.device, dtype=lab.dtype)
                        )
                else:
                    pieces.append(embed(ids[t : t + 1]))
                    masks.append(mask[t : t + 1])
                    if lab is not None:
                        labs.append(lab[t : t + 1])
            if bool(has_image[b]):
                img_i += 1
            out_embeds.append(torch.cat(pieces, dim=0))
            out_mask.append(torch.cat(masks, dim=0))
            if lab is not None:
                out_labels.append(torch.cat(labs, dim=0))

        max_len = max(x.size(0) for x in out_embeds)
        hidden = out_embeds[0].size(-1)
        padded = torch.zeros(
            (bsz, max_len, hidden), device=input_ids.device, dtype=out_embeds[0].dtype
        )
        padded_mask = torch.zeros(
            (bsz, max_len), device=input_ids.device, dtype=out_mask[0].dtype
        )
        padded_labels = None
        if labels is not None:
            padded_labels = torch.full(
                (bsz, max_len), -100, device=input_ids.device, dtype=labels.dtype
            )
        for b, (emb, m) in enumerate(zip(out_embeds, out_mask)):
            padded[b, : emb.size(0)] = emb
            padded_mask[b, : m.size(0)] = m
            if padded_labels is not None:
                padded_labels[b, : out_labels[b].size(0)] = out_labels[b]
        return padded, padded_mask, padded_labels

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        pixel_values=None,
        has_image=None,
        image_token_id=None,
        tile_counts=None,
        **kwargs,
    ):
        if (
            pixel_values is not None
            and has_image is not None
            and bool(has_image.any())
            and inputs_embeds is None
            and input_ids is not None
        ):
            if image_token_id is None:
                image_token_id = self._image_token_id
            if image_token_id is None:
                raise RuntimeError("image_token_id is unset; call ensure_image_token(tokenizer).")
            inputs_embeds, attention_mask, labels = self.expand_image_tokens(
                input_ids,
                attention_mask,
                labels,
                pixel_values,
                has_image,
                int(image_token_id),
                tile_counts=tile_counts,
            )
            input_ids = None
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    def pack_messages(self, messages: list[dict], tokenizer, max_new_tokens: int = 0) -> str:
        """Pack after flattening HF multimodal ``content`` lists to strings."""
        text_messages, _images = normalize_multimodal_messages(
            messages, image_token=getattr(self.config, "image_token", IMAGE_TOKEN)
        )
        return super().pack_messages(text_messages, tokenizer, max_new_tokens=max_new_tokens)

    @torch.no_grad()
    def generate_from_messages(self, messages: list[dict], tokenizer, max_new_tokens: int = 256, **kwargs):
        """HF multimodal chat → pack text, inject native image tokens, generate.

        ``messages`` may use string content or a list of
        ``{"type": "image"|"text", ...}`` parts (same shape as Qwen2-VL / LLaVA).
        """
        self.ensure_image_token(tokenizer)
        token = getattr(self.config, "image_token", IMAGE_TOKEN)
        text_messages, images = normalize_multimodal_messages(messages, image_token=token)
        prompt = super().pack_messages(text_messages, tokenizer, max_new_tokens=max_new_tokens)
        if not images:
            return super().generate_from_messages(text_messages, tokenizer, max_new_tokens=max_new_tokens, **kwargs)

        encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        pixel_values = self.prepare_images(images)
        # One training/eval example may reference several images in order.
        has_image = torch.tensor([True], device=self.device)
        # expand_image_tokens expects one image embedding row per sample that
        # has_image; multiple images in one prompt need one encode batch and
        # sequential replacement of each ``<image>`` token.
        inputs_embeds, attn = self._expand_all_image_tokens(
            input_ids, attention_mask, pixel_values, tokenizer
        )
        generated: list[int] = []
        cur_embeds = inputs_embeds
        cur_attn = attn
        eos_id = kwargs.pop("eos_token_id", tokenizer.eos_token_id)
        pad_id = kwargs.pop("pad_token_id", eos_id)
        _ = pad_id
        for _ in range(max_new_tokens):
            out = super().forward(inputs_embeds=cur_embeds, attention_mask=cur_attn)
            next_id = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if eos_id is not None and next_id == eos_id:
                break
            generated.append(next_id)
            next_emb = self._embed_tokens()(torch.tensor([[next_id]], device=self.device))
            cur_embeds = torch.cat([cur_embeds, next_emb.to(cur_embeds.dtype)], dim=1)
            cur_attn = torch.cat(
                [cur_attn, torch.ones((1, 1), device=self.device, dtype=cur_attn.dtype)],
                dim=1,
            )
        # Return only newly generated tokens. Callers decode this as the answer
        # (HF multimodal evals compare the reply, not the prompt+reply blob).
        if not generated:
            generated = [int(getattr(tokenizer, "eos_token_id", None) or 0)]
        return torch.tensor([generated], dtype=torch.long, device=self.device)

    def _expand_all_image_tokens(self, input_ids, attention_mask, pixel_values, tokenizer):
        """Replace every image-token id with its own projected visual block."""
        embed = self._embed_tokens()
        image_embeds = self.encode_images(pixel_values)  # one token block per source image
        token_id = self.image_token_id(tokenizer)
        ids = input_ids[0]
        mask = attention_mask[0]
        pieces, masks = [], []
        img_i = 0
        for t, tid in enumerate(ids.tolist()):
            if tid == token_id:
                if img_i >= len(image_embeds):
                    raise ValueError("More <image> tokens in the prompt than images provided.")
                block = image_embeds[img_i]
                pieces.append(block)
                masks.append(torch.ones(block.size(0), device=ids.device, dtype=mask.dtype))
                img_i += 1
            else:
                pieces.append(embed(ids[t : t + 1]))
                masks.append(mask[t : t + 1])
        if img_i != len(image_embeds):
            raise ValueError(
                f"Prompt has {img_i} <image> slots but {len(image_embeds)} images were provided."
            )
        return torch.cat(pieces, dim=0).unsqueeze(0), torch.cat(masks, dim=0).unsqueeze(0)

    @torch.no_grad()
    def generate_with_image(self, tokenizer, prompt: str, image, *, max_new_tokens: int = 64, **kwargs):
        """Convenience wrapper around the HF multimodal messages interface."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        out = self.generate_from_messages(
            messages, tokenizer, max_new_tokens=max_new_tokens, **kwargs
        )
        # Decode only the continuation past the last prompt token count is hard
        # after expansion; decode newly generated ids when present.
        return tokenizer.decode(out[0], skip_special_tokens=True)


def _teapot1beta_embedder_fields() -> dict:
    """Use the 384-d embedder config shipped with teapot1beta when available.

    A bare ``teapotai/teapotembedding`` pull can be a different width than the
    tower bundled inside ``teapotai/teapot1beta`` (384). Building TeapotVL with
    that Hub default causes ``load_state_dict`` size mismatches on graft.
    """
    try:
        import json

        from huggingface_hub import hf_hub_download

        path = hf_hub_download("teapotai/teapot1beta", "config.json")
        hub = json.loads(Path(path).read_text())
    except Exception:
        return {}
    out = {}
    if isinstance(hub.get("embedder_config"), dict):
        out["embedder_config"] = dict(hub["embedder_config"])
    if hub.get("embedder_name"):
        out["embedder_name"] = hub["embedder_name"]
    if hub.get("embedder_max_length") is not None:
        out["embedder_max_length"] = hub["embedder_max_length"]
    for key in ("pack_top_k", "pack_context_length", "rag_retriever"):
        if key in hub:
            out[key] = hub[key]
    return out


def build_vl_config(**kwargs) -> TeapotVLConfig:
    """Same 16×768 RAG shape as ``build_rag_config``, plus vision defaults."""
    from transformers import AutoConfig, AutoModelForCausalLM

    base = build_rag_config(**kwargs)
    data = base.to_dict()
    data["model_type"] = "teapot_vl"
    data.setdefault("vision_name", DEFAULT_VISION_NAME)
    data.setdefault("num_image_tokens", DEFAULT_NUM_IMAGE_TOKENS)
    data.setdefault("pixel_shuffle_r", 0)
    data.setdefault("max_image_tiles", 1)
    data.setdefault("image_token", IMAGE_TOKEN)
    data.setdefault("freeze_vision", True)
    data.setdefault("freeze_embedder", True)
    data.pop("architectures", None)
    # Prefer teapot1beta's embedder architecture (usually 384-d BERT).
    for key, value in _teapot1beta_embedder_fields().items():
        data[key] = value
    config = TeapotVLConfig(**data)
    AutoConfig.register("teapot_vl", TeapotVLConfig, exist_ok=True)
    AutoModelForCausalLM.register(TeapotVLConfig, TeapotVLForCausalLM, exist_ok=True)
    TeapotVLConfig.register_for_auto_class()
    TeapotVLForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    return config


# Register on import so ``trust_remote_code`` checkpoints can resolve the class.
try:
    from transformers import AutoConfig, AutoModelForCausalLM

    AutoConfig.register("teapot_vl", TeapotVLConfig, exist_ok=True)
    AutoModelForCausalLM.register(TeapotVLConfig, TeapotVLForCausalLM, exist_ok=True)
except Exception:
    pass
