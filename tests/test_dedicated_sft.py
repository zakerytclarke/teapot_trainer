"""Lock the dedicated 63B assistant SFT recipe. train.py is the 2191bc mix."""

from collections import Counter

from train_dedicated_sft import (
    INIT_FROM,
    REASONING_CHOICES,
    REASONING_WEIGHTS,
    DedicatedTrainer,
    build_config,
    set_reasoning_effort_1_2_4,
)


def _names(specs):
    rows = []
    for spec in specs:
        source = spec.source
        fn = getattr(source, "chat_template_fn", None)
        rows.append(
            (
                source.name,
                source.subset,
                source.split,
                None if fn is None else fn.__name__,
                int(spec.target_tokens),
                float(spec.weight),
            )
        )
    return rows


def test_dedicated_sft_is_500m_from_63b_base_not_probe():
    config = build_config()
    assert config.init_from == INIT_FROM
    assert "sft_250039453tok_r1" in config.init_from
    assert not config.init_from.endswith("_sft")
    assert "pretrain_63000018944tok_sft" not in config.init_from
    assert config.compile is False
    assert config.lr == 6e-4
    assert config.sft_lr == 6e-4
    assert config.chat_format == "smollm"
    assert config.pretrain_datasets == []
    assert config.bridge_datasets == []
    assert len(config.phases) == 1

    phase = config.phases[0]
    assert phase.name == "sft"
    assert phase.token_budget == 250_000_000
    assert phase.lr == 6e-4
    assert phase.compile is False
    assert phase.eval_during is True
    assert phase.fork is False
    assert phase.task_eval is False
    assert phase.save is True
    assert phase.checkpoint.every_tokens == 250_000_000
    # Writing frozen: remaining mix is 440M targets scaled to 250M remainder.
    assert sum(spec.target_tokens for spec in phase.datasets) == 440_000_000

    train = _names(phase.datasets)
    assert ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "messages_format", 82_500_000, 4.0) in train
    assert ("teapotai/synthqa", None, "train", "format_synthqa_unanswerable", 15_000_000, 4.0) in train
    assert ("HuggingFaceTB/smoltalk", "apigen-80k", "train", "format_apigen_aliased", 60_000_000, 4.0) in train
    assert ("openai/gsm8k", "main", "train", "format_gsm8k", 20_000_000, 1.0) in train
    assert ("HuggingFaceFW/fineweb-edu", None, "train", None, 25_000_000, 1.0) in train
    train_subsets = {row[1] for row in train}
    assert "smol-summarize" not in train_subsets
    assert "smol-rewrite" not in train_subsets

    train_keys = {(row[0], row[1], row[3]) for row in train}
    assert ("nvidia/When2Call", "train_sft", "format_when2call_ask") not in train_keys
    assert ("nvidia/When2Call", "train_sft", "format_when2call_refuse") not in train_keys
    assert ("HuggingFaceTB/smoltalk", "magpie-ultra", "messages_format") not in train_keys
    assert ("HuggingFaceTB/smoltalk", "openhermes-100k", "messages_format") not in train_keys
    assert ("HuggingFaceTB/smoltalk", "metamathqa-50k", "messages_format") not in train_keys
    assert ("tatsu-lab/alpaca", None, "format_alpaca") not in train_keys
    assert ("ucinlp/drop", None, "format_drop") not in train_keys
    assert ("stanfordnlp/coqa", None, "format_coqa") not in train_keys

    eval_names = {(spec.source.name, spec.source.split) for spec in phase.eval_datasets}
    assert ("teapotai/synthqa", "test") in eval_names
    assert ("HuggingFaceH4/ultrachat_200k", "test_sft") in eval_names
    assert ("nvidia/When2Call", "mcq") in eval_names
    assert ("openai/gsm8k", "test") in eval_names
    eval_subsets = {getattr(spec.source, "subset", None) for spec in phase.eval_datasets}
    assert "smol-summarize" in eval_subsets
    assert "smol-rewrite" in eval_subsets
    assert phase.before_batch[0] is set_reasoning_effort_1_2_4
    assert REASONING_CHOICES == (1, 2, 4)
    assert REASONING_WEIGHTS == (10, 3, 1)
    wall = sum(choice * weight for choice, weight in zip(REASONING_CHOICES, REASONING_WEIGHTS))
    assert REASONING_CHOICES[0] * REASONING_WEIGHTS[0] / wall == 0.5
    assert DedicatedTrainer is not None


def test_reasoning_draw_is_only_1_2_4():
    class Probe:
        def __init__(self):
            self.config = type("Config", (), {"reasoning_effort": 0})()

    import random

    random.seed(0)
    counts = Counter()
    for _ in range(1400):
        probe = Probe()
        set_reasoning_effort_1_2_4(probe, "sft")
        counts[probe.config.reasoning_effort] += 1
    assert set(counts) == {1, 2, 4}
    # 10/14 of draws at r=1 (~1000 of 1400). Loose bounds, not a flake hunt.
    assert 850 <= counts[1] <= 1150
    probe = Probe()
    set_reasoning_effort_1_2_4(probe, "pretrain")
    assert probe.config.reasoning_effort == 1
