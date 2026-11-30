"""CPU greedy rewrite/reformat probes. Does not touch CUDA 0."""
from __future__ import annotations

import argparse
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from transformers import AutoTokenizer
from teapottrainer.chat_formats import push_chat_format
from teapottrainer.evals import _generate
from teapottrainer.formatting import render_prompt

import train_clean_sft as clean
from train_clean_sft import FIXED_SAMPLES, GENERIC_ASSISTANT_SYSTEM, set_tokenizer

PROBE_NAMES = (
    "rewrite_formal",
    "rewrite_casual_email",
    "rewrite_rant",
    "rewrite_terse_notes",
    "rewrite_reformat_bullets",
    "reformat_recipe_numbered",
    "reformat_office_bullets",
)


def prompt_for(spec: dict) -> str:
    messages = []
    if spec.get("system"):
        messages.append({"role": "system", "content": spec["system"]})
    messages.append({"role": "user", "content": spec["user"]})
    return render_prompt(messages)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    push_chat_format("smollm")
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=True)
    set_tokenizer(tokenizer)
    print("loading CPU model", args.ckpt, flush=True)
    model = clean.TeapotForCausalLM.from_pretrained(args.ckpt)
    model.to("cpu")
    model.eval()
    specs = [next(s for s in FIXED_SAMPLES if s["name"] == name) for name in PROBE_NAMES]
    prompts = [prompt_for(spec) for spec in specs]
    preds = _generate(model, tokenizer, prompts, 80, 2048, "cpu")
    label = args.label or args.ckpt
    print(f"PROBES {label}", flush=True)
    for spec, pred in zip(specs, preds):
        assert spec.get("system") != clean.AGENT_SYSTEM
        if spec["name"] != "rewrite_formal" and spec["name"] != "rewrite_reformat_bullets":
            assert spec.get("system") == GENERIC_ASSISTANT_SYSTEM
            assert "Rewrite the following" in spec["user"] or "Reformat the following" in spec["user"]
        print(f" sample [{spec['name']}] gold={spec['gold'][:80]!r} pred={pred[:160]!r}", flush=True)
        print(f"---PRED {spec['name']}---\n{pred}\n---END---", flush=True)


if __name__ == "__main__":
    main()
