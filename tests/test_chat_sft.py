"""Lock the chat-first SFT recipe. train.py is the 2191bc mix."""

from collections import Counter

from train_chat_sft import (
    FINEWEB_TOKENS,
    INIT_FROM,
    REASONING_CHOICES,
    REASONING_WEIGHTS,
    SQUAD_ANSWERABLE_TOKENS,
    SYNTHQA_ANSWERABLE_TOKENS,
    SYNTHQA_CONTRASTIVE_TOKENS,
    SYNTHQA_UNANS_TOKENS,
    TEAPOT_CHAT_TOKENS,
    TOKEN_BUDGET,
    ULTRACHAT_TOKENS,
    ChatSftTrainer,
    build_config,
    collapse_reasons,
    set_reasoning_effort_chat_1_2_4,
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


def test_chat_sft_mix_from_250m_r1_not_c361db():
    config = build_config()
    assert config.init_from == INIT_FROM
    assert "sft_250039453tok_r1" in config.init_from
    assert "c361db" not in config.init_from
    assert config.compile is False
    assert config.lr == 6e-4
    assert config.chat_format == "smollm"

    phase = config.phases[0]
    assert phase.token_budget == TOKEN_BUDGET == 250_000_000
    assert phase.checkpoint.every_tokens == 50_000_000
    assert phase.eval_during is True
    assert phase.compile is False
    assert sum(spec.target_tokens for spec in phase.datasets) == TOKEN_BUDGET

    train = _names(phase.datasets)
    targets = {row[3]: row[4] for row in train}
    assert targets["format_synthqa_answerable"] == SYNTHQA_ANSWERABLE_TOKENS
    assert targets["format_synthqa_unanswerable"] == SYNTHQA_UNANS_TOKENS
    assert targets["format_synthqa_contrastive"] == SYNTHQA_CONTRASTIVE_TOKENS
    synthqa = (
        SYNTHQA_ANSWERABLE_TOKENS
        + SYNTHQA_UNANS_TOKENS
        + SYNTHQA_CONTRASTIVE_TOKENS
    )
    assert synthqa == 87_500_000
    assert synthqa / TOKEN_BUDGET == 0.35
    assert SYNTHQA_ANSWERABLE_TOKENS >= (
        SYNTHQA_UNANS_TOKENS + SYNTHQA_CONTRASTIVE_TOKENS
    )
    # 111 unans rows * 80,539 tok/epoch; 41 restarts = 3,302,099.
    assert SYNTHQA_UNANS_TOKENS < 41 * 80_539
    assert SYNTHQA_UNANS_TOKENS == 1_200_000

    teapot = next(row[4] for row in train if row[0] == "teapotai/teapot-chat")
    ultra = next(row[4] for row in train if row[0] == "HuggingFaceH4/ultrachat_200k")
    assert TEAPOT_CHAT_TOKENS == 41 * 274_711 == 11_263_151
    assert teapot == TEAPOT_CHAT_TOKENS
    assert ultra == ULTRACHAT_TOKENS == 126_236_849
    leftover = FINEWEB_TOKENS + SQUAD_ANSWERABLE_TOKENS
    assert leftover == 25_000_000
    assert leftover / TOKEN_BUDGET == 0.10
    assert (
        synthqa + teapot + ultra + leftover
        == TOKEN_BUDGET
    )

    train_subsets = {row[1] for row in train}
    assert "smol-summarize" not in train_subsets
    assert "smol-rewrite" not in train_subsets
    train_keys = {(row[0], row[1], row[3]) for row in train}
    assert ("nvidia/When2Call", "train_sft", "format_when2call_ask") not in train_keys
    assert ("HuggingFaceTB/smoltalk", "apigen-80k", "format_apigen_aliased") not in train_keys
    assert ("openai/gsm8k", "main", "format_gsm8k") not in train_keys

    eval_names = {(spec.source.name, spec.source.split) for spec in phase.eval_datasets}
    assert eval_names == {
        ("teapotai/synthqa", "test"),
        ("teapotai/teapot-chat", "train"),
        ("rajpurkar/squad_v2", "validation"),
    }
    assert phase.before_batch[0] is set_reasoning_effort_chat_1_2_4
    assert REASONING_CHOICES == (1, 2, 4)
    assert REASONING_WEIGHTS == (10, 3, 1)
    wall = sum(choice * weight for choice, weight in zip(REASONING_CHOICES, REASONING_WEIGHTS))
    assert REASONING_CHOICES[0] * REASONING_WEIGHTS[0] / wall == 0.5
    assert ChatSftTrainer is not None


def test_chat_reasoning_draw_is_only_1_2_4():
    class Probe:
        def __init__(self):
            self.config = type("Config", (), {"reasoning_effort": 0})()

    random_mod = __import__("random")
    random_mod.seed(0)
    counts = Counter()
    for _ in range(1400):
        probe = Probe()
        set_reasoning_effort_chat_1_2_4(probe, "sft")
        counts[probe.config.reasoning_effort] += 1
    assert set(counts) == {1, 2, 4}
    assert 850 <= counts[1] <= 1150
    probe = Probe()
    set_reasoning_effort_chat_1_2_4(probe, "pretrain")
    assert probe.config.reasoning_effort == 1


def test_collapse_reasons_stops_on_f1_drop_or_loss_uptick():
    prev = {
        "synthqa/test/answerable_f1": 0.23,
        "synthqa/test/loss": 1.17,
        "teapot-chat/train/chat_f1": 0.335,
        "teapot-chat/train/loss": 2.33,
        "squad_v2/validation/answerable_f1": 0.241,
        "squad_v2/validation/answerable_em": 0.198,
        "squad_v2/validation/loss": 0.838,
    }
    same = dict(prev)
    assert collapse_reasons(same, prev) == []
    better = dict(prev)
    better["synthqa/test/answerable_f1"] = 0.24
    better["synthqa/test/loss"] = 1.10
    assert collapse_reasons(better, prev) == []
    f1_drop = dict(prev)
    f1_drop["teapot-chat/train/chat_f1"] = 0.19
    reasons = collapse_reasons(f1_drop, prev)
    assert any("teapot-chat F1" in row for row in reasons)
    loss_up = dict(prev)
    loss_up["squad_v2/validation/loss"] = 0.90
    reasons = collapse_reasons(loss_up, prev)
    assert any("squad loss" in row for row in reasons)
    em_drop = dict(prev)
    em_drop["squad_v2/validation/answerable_em"] = 0.15
    reasons = collapse_reasons(em_drop, prev)
    assert any("squad EM" in row for row in reasons)
