#!/usr/bin/env python3
"""Deprecated stub — use the library recipe instead.

    pip install -e ".[vision]"
    python train_vl_sft.py

Or::

    from train_vl_sft import build_config
    from teapottrainer import TeapotTrainer
    TeapotTrainer(build_config()).train(fresh=True)
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    script = root / "train_vl_sft.py"
    print(
        "scripts/finetune_teapot1beta_vl_colab.py now delegates to train_vl_sft.py\n"
        "which uses TeapotVLForCausalLM + teapottrainer datasets/evals.\n",
        file=sys.stderr,
    )
    sys.path.insert(0, str(root))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
