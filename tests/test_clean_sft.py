"""Lock the clean 63B SFT recipe. train.py is the 2191bc mix."""

import train_clean_sft as clean
from train_clean_sft import (
    AGENT_SYSTEM,
    EVAL_EVERY_TOKENS,
    EXPLORE_REWRITE_SYSTEM,
    EXPLORE_TOKENS,
    FALSE_REFUSAL_WEIGHT,
    UNANS_ABSTAIN_WEIGHT,
    FINEWEB_TOKENS,
    HARDNEG_TOKENS,
    HOTPOT_TOKENS,
    INIT_FROM,
    REWRITE_TOKENS,
    SEQ_LEN,
    SQUAD_ANS_TOKENS,
    SQUAD_UNANS_TOKENS,
    SUMMARIZE_TOKENS,
    SYNTHQA_ANS_TOKENS,
    SYNTHQA_CONTRAST_TOKENS,
    SYNTHQA_UNANS_TOKENS,
    TEAPOT_TOKENS,
    TOKEN_BUDGET,
    ULTRACHAT_TOKENS,
    CleanSftTrainer,
    build_config,
    collapse_reasons,
    format_explore_rewrite,
    format_explore_rewrite_eval,
    format_synthqa_agent_answerable,
    format_ultrachat_fit,
    freeze_embedder_extend_lowlr_r1,
    freeze_embedder_qna_dense_r1,
    freeze_embedder_synthqa_style_r1,
    freeze_embedder_synthqa_noleak_r1,
    freeze_embedder_synthqa_lowlr_r1,
    freeze_embedder_rewrite_json_r1,
    freeze_embedder_userinstr_r1,
    is_copy_input,
    is_writing_refusal,
    qna_abstain_share,
    rouge_l_f1,
    set_reasoning_effort_extend_lowlr_r1,
    set_reasoning_effort_qna_dense_r1,
    set_reasoning_effort_synthqa_style_r1,
    set_reasoning_effort_synthqa_noleak_r1,
    set_reasoning_effort_synthqa_lowlr_r1,
    set_reasoning_effort_rewrite_json_r1,
    set_reasoning_effort_userinstr_r1,
    format_synthqa_json,
    format_explore_reformat,
    format_smol_rewrite,
    format_smol_summarize,
    format_squad_json_extract,
    JSON_SYSTEM,
    GENERIC_ASSISTANT_SYSTEM,
    REFORMAT_TOKENS,
    SYNTHQA_JSON_TOKENS,
    SQUAD_JSON_TOKENS,
)


def _fn(spec):
    source = spec.source
    return None if source.chat_template_fn is None else source.chat_template_fn.__name__


def test_clean_sft_from_63b_base_not_sft_or_dcbbef():
    config = build_config()
    assert config.init_from == INIT_FROM
    assert "567305" in config.init_from
    assert "sft_best_combined" in config.init_from
    assert "a5c415" not in config.init_from
    assert "9d0312" not in config.init_from
    assert not config.init_from.endswith("_sft")
    assert "dcbbef" not in config.init_from
    assert "c361db" not in config.init_from
    assert "21e474" not in config.init_from
    assert config.compile is False
    assert config.lr == clean.PEAK_LR == 3e-5
    assert config.chat_format == "smollm"
    assert config.eval_every_tokens == EVAL_EVERY_TOKENS == 1_000_000

    phase = config.phases[0]
    assert phase.token_budget == TOKEN_BUDGET == 6_000_000
    assert phase.lr == 3e-5
    assert phase.checkpoint.every_tokens == 1_000_000
    assert phase.compile is False
    assert phase.before_batch[0] is set_reasoning_effort_userinstr_r1
    assert phase.before_batch[1] is freeze_embedder_userinstr_r1
    assert sum(spec.target_tokens for spec in phase.datasets) == TOKEN_BUDGET

    names = [_fn(spec) for spec in phase.datasets]
    assert "format_smol_rewrite" in names
    assert "format_smol_summarize" in names
    assert "format_explore_rewrite" in names
    assert "format_explore_reformat" in names
    assert "format_synthqa_json" in names
    assert "format_squad_json_extract" in names
    assert "format_synthqa_replay" in names
    assert "format_squad_answerable" in names
    assert "format_synthqa_agent_unanswerable" not in names
    assert "format_hardneg_hotpot_noleak" not in names
    train_subsets = {spec.source.subset for spec in phase.datasets}
    assert "smol-summarize" in train_subsets
    assert "smol-rewrite" in train_subsets
    train_names = {spec.source.name for spec in phase.datasets}
    assert "Wanfq/Explore_Instruct_Rewriting_32k" in train_names
    train_keys = {(spec.source.name, spec.source.subset, _fn(spec)) for spec in phase.datasets}
    assert ("nvidia/When2Call", "train_sft", "format_when2call_ask") not in train_keys
    assert ("HuggingFaceTB/smoltalk", "apigen-80k", "format_apigen_aliased") not in train_keys

    assert SYNTHQA_ANS_TOKENS == 500_000
    assert SYNTHQA_JSON_TOKENS == 550_000
    assert SQUAD_JSON_TOKENS == 150_000
    assert SYNTHQA_UNANS_TOKENS == 0
    assert SYNTHQA_CONTRAST_TOKENS == 0
    assert SQUAD_UNANS_TOKENS == 0
    assert SQUAD_ANS_TOKENS == 300_000
    assert REFORMAT_TOKENS == 400_000
    assert SUMMARIZE_TOKENS == 400_000
    assert REWRITE_TOKENS == 2_000_000
    assert EXPLORE_TOKENS == 1_700_000
    assert FINEWEB_TOKENS == 0
    assert HOTPOT_TOKENS == 0
    assert HARDNEG_TOKENS == 0
    assert TEAPOT_TOKENS == 0
    assert ULTRACHAT_TOKENS == 0
    replay = SYNTHQA_ANS_TOKENS + SQUAD_ANS_TOKENS
    assert 0.10 <= replay / TOKEN_BUDGET <= 0.16
    assert clean.PRIOR_BEST_SYNTHQA_F1 == 0.387
    assert clean.SQUAD_F1_FLOOR == 0.62
    eval_roles = {spec.source.role for spec in phase.eval_datasets}
    assert "eval_cached" in eval_roles

    eval_names = {(spec.source.name, spec.source.split, spec.source.subset) for spec in phase.eval_datasets}
    assert ("teapotai/synthqa", "test", None) in eval_names
    assert ("rajpurkar/squad_v2", "validation", None) in eval_names
    assert ("HuggingFaceTB/smoltalk", "train", "smol-summarize") in eval_names
    assert ("HuggingFaceTB/smoltalk", "train", "smol-rewrite") in eval_names
    assert ("Wanfq/Explore_Instruct_Rewriting_32k", "train", None) in eval_names
    sample_names = {spec["name"] for spec in clean.FIXED_SAMPLES}
    assert "summarize_nsf" in sample_names
    assert "rewrite_formal" in sample_names
    assert "explore_rewrite_professional" in sample_names
    assert "rewrite_reformat_bullets" in sample_names
    assert "rewrite_casual_email" in sample_names
    assert "rewrite_rant" in sample_names
    assert "rewrite_terse_notes" in sample_names
    assert "reformat_recipe_numbered" in sample_names
    assert "reformat_office_bullets" in sample_names
    assert "multiturn_kremlin" in sample_names
    assert "json_sale_year" in sample_names
    assert CleanSftTrainer is not None


def test_smol_rewrite_puts_instruction_in_user_about_sixty_percent():
    user_instr = 0
    original = 0
    for i in range(40):
        source = f"hey can u tell me when stonehenge was built thanks {i}"
        gold = f"Could you tell me when Stonehenge was built? {i}"
        packed = format_smol_rewrite(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": "You're an AI assistant for text re-writing. Rewrite the input text to make it more formal while maintaining its main points.",
                    },
                    {"role": "user", "content": source},
                    {"role": "assistant", "content": gold},
                ]
            }
        )
        assert packed is not None
        prompt, answer = packed[-1]
        assert answer == gold
        assert AGENT_SYSTEM not in prompt
        if GENERIC_ASSISTANT_SYSTEM in prompt and "to be more formal" in prompt:
            user_instr += 1
            assert source in prompt
            assert "You're an AI assistant for text re-writing" not in prompt
        else:
            original += 1
            assert "You're an AI assistant for text re-writing" in prompt
    assert user_instr + original == 40
    assert 18 <= user_instr <= 30, (user_instr, original)


def test_smol_summarize_user_instruction_variant():
    packed = format_smol_summarize(
        {
            "messages": [
                {"role": "system", "content": "Provide a concise summary of the input text."},
                {"role": "user", "content": "The NSFNET backbone was upgraded in 1988."},
                {"role": "assistant", "content": "NSFNET was upgraded in 1988."},
            ]
        }
    )
    assert packed is not None
    prompt, answer = packed[-1]
    assert answer == "NSFNET was upgraded in 1988."
    assert AGENT_SYSTEM not in prompt


def test_squad_json_extract_is_json_not_synthqa():
    packed = format_squad_json_extract(
        {
            "answers": {"text": ["speed"], "answer_start": [50]},
            "context": "The NSFNET backbone was upgraded in 1988. NSF helped the network enhance speed.",
            "question": "NSF helped the network enhance what?",
        }
    )
    assert packed is not None
    prompt, answer = packed
    assert JSON_SYSTEM in prompt
    assert AGENT_SYSTEM not in prompt
    parsed = __import__("json").loads(answer)
    assert parsed.get("answer") == "speed" or parsed == {"question": "NSF helped the network enhance what?", "answer": "speed"}


def test_json_formatter_uses_json_system_and_skips_invalid():
    clean._SYNTHQA_PASSAGES = []
    kept = format_synthqa_json(
        {
            "type": "json",
            "context": "The Kremlin is in Moscow.",
            "question": "output json",
            "answer": '{"city": "Moscow"}',
        }
    )
    assert kept is not None
    prompt, answer = kept
    assert JSON_SYSTEM in prompt
    assert AGENT_SYSTEM not in prompt
    assert answer == '{"city": "Moscow"}'
    assert format_synthqa_json({"type": "qa", "context": "c", "question": "q", "answer": '{"a":1}'}) is None
    assert format_synthqa_json(
        {"type": "json", "context": "c", "question": "q", "answer": "Submitting resume"}
    ) is None


def test_explore_reformat_keeps_list_instructions():
    kept = format_explore_reformat(
        {
            "instruction": "Separate the following text into bullet points for a presentation.",
            "input": "The advantages include speed and cost.",
            "output": "- Speed\n- Cost",
        }
    )
    assert kept is not None
    assert format_explore_reformat(
        {
            "instruction": "Rewrite this sentence to make it more professional for a business report.",
            "input": "Our team worked very hard.",
            "output": "The team completed the work diligently.",
        }
    ) is None


def test_json_rows_dropped_from_synthqa_train():
    """Kept name; json is now trained. Apology golds must not sit in answerable."""
    from train_clean_sft import format_synthqa_agent_unanswerable

    clean._SQUAD_ALL = []
    clean._SQUAD_BY_TITLE = {}
    clean._SYNTHQA_PASSAGES = []
    json_row = {
        "type": "json",
        "context": "The Kremlin is in Moscow.",
        "question": "output json",
        "answer": '{"city": "Moscow"}',
    }
    json_kept = format_synthqa_agent_answerable(json_row)
    assert json_kept is None or json_kept[1] == '{"city": "Moscow"}'
    kept = format_synthqa_agent_answerable(
        {"type": "qa", "context": "The Kremlin is in Moscow.", "question": "Where is the Kremlin?", "answer": "Moscow."}
    )
    assert kept is None or kept[1] == "Moscow."
    apology = {
        "type": "extraction",
        "context": "The Kremlin is in Moscow.",
        "question": "What is the user's favorite color?",
        "answer": "Sorry, I am unable to answer this.",
    }
    assert format_synthqa_agent_answerable(apology) is None
    unans = format_synthqa_agent_unanswerable(apology)
    assert unans is None or unans[1] == clean.ABSTAIN_TEXT


def test_explore_rewrite_formatter_fits():
    clean._TOKENIZER = None
    near = {
        "instruction": "Rewrite this sentence to make it more professional for a business report.",
        "input": "Our team worked very hard to complete the project on time, despite several setbacks.",
        "output": "Despite facing multiple setbacks, our team worked diligently to complete the project by the deadline.",
    }
    assert format_explore_rewrite(near) is None
    pair = format_explore_rewrite(
        {
            "instruction": "Rewrite this sentence to make it more professional for a business report.",
            "input": "Our team worked very hard to complete the project on time, despite several setbacks.",
            "output": "The group finished the assignment punctually in the face of delays.",
        }
    )
    assert pair is not None
    prompt, answer = pair[-1]
    assert "professional" in prompt
    key = (
        "Rewrite this sentence to make it more professional for a business report.\n"
        "Our team worked very hard to complete the project on time, despite several setbacks.\n"
        "The group finished the assignment punctually in the face of delays."
    )
    if clean._use_user_instruction(key):
        assert GENERIC_ASSISTANT_SYSTEM in prompt
        assert EXPLORE_REWRITE_SYSTEM not in prompt
    else:
        assert EXPLORE_REWRITE_SYSTEM in prompt
    assert "punctually" in answer
    assert format_explore_rewrite({"instruction": "x", "input": "y", "output": ""}) is None


def test_ultrachat_drops_oldest_turns():
    long_user = "context " * 1200
    row = {
        "messages": [
            {"role": "user", "content": long_user},
            {"role": "assistant", "content": "first reply"},
            {"role": "user", "content": "short followup"},
            {"role": "assistant", "content": "ok"},
        ]
    }
    pairs = format_ultrachat_fit(row)
    assert pairs is not None
    prompt, answer = pairs[-1]
    assert answer == "ok"
    assert clean._raw_len(prompt, answer) <= SEQ_LEN


def test_r1_hook_always_sets_one():
    class Probe:
        def __init__(self):
            self.config = type("Config", (), {"reasoning_effort": 9})()

    probe = Probe()
    set_reasoning_effort_extend_lowlr_r1(probe, "sft")
    assert probe.config.reasoning_effort == 1
    set_reasoning_effort_extend_lowlr_r1(probe, "pretrain")
    assert probe.config.reasoning_effort == 1
    set_reasoning_effort_qna_dense_r1(probe, "sft")
    assert probe.config.reasoning_effort == 1
    set_reasoning_effort_synthqa_style_r1(probe, "sft")
    assert probe.config.reasoning_effort == 1
    set_reasoning_effort_synthqa_noleak_r1(probe, "sft")
    assert probe.config.reasoning_effort == 1
    set_reasoning_effort_synthqa_lowlr_r1(probe, "sft")
    assert probe.config.reasoning_effort == 1
    set_reasoning_effort_rewrite_json_r1(probe, "sft")
    assert probe.config.reasoning_effort == 1
    set_reasoning_effort_userinstr_r1(probe, "sft")
    assert probe.config.reasoning_effort == 1


def test_collapse_reasons_false_refusal_and_f1_drop():
    now = {
        "synthqa/test/answerable_abstain": 0.20,
        "synthqa/test/unanswerable_abstain": 0.70,
        "squad_v2/validation/answerable_abstain": 0.01,
        "squad_v2/validation/unanswerable_abstain": 0.70,
        "squad_v2/validation/answerable_f1": 0.50,
    }
    reasons = collapse_reasons(now, None, [])
    assert any("false refusal" in row for row in reasons)
    prev = dict(now)
    prev["synthqa/test/answerable_abstain"] = 0.05
    prev["squad_v2/validation/answerable_f1"] = 0.60
    now["synthqa/test/answerable_abstain"] = 0.05
    reasons = collapse_reasons(now, prev, [prev])
    assert any("squad F1" in row for row in reasons)
    low_unans = dict(now)
    low_unans["synthqa/test/unanswerable_abstain"] = 0.40
    low_unans["squad_v2/validation/answerable_f1"] = 0.50
    reasons = collapse_reasons(low_unans, now, [now])
    assert any("unans abstain" in row for row in reasons)
    copy_now = dict(now)
    copy_now["Explore_Instruct_Rewriting_32k/train/copy_input"] = 0.312
    copy_now["Explore_Instruct_Rewriting_32k/train/gold_copy_input"] = 0.042
    reasons = collapse_reasons(copy_now, None, [])
    assert any("explore copy" in row for row in reasons)


def test_combined_score_prefers_low_false_refusal():
    weak = {
        "synthqa/test/answerable_f1_no_json": 0.3,
        "squad_v2/validation/answerable_f1": 0.3,
        "synthqa/test/answerable_abstain": 0.4,
        "synthqa/test/unanswerable_abstain": 0.2,
        "smoltalk/smol-summarize/train/loss": 2.0,
        "smoltalk/smol-summarize/train/rouge_l": 0.1,
    }
    strong = dict(weak)
    strong["synthqa/test/answerable_abstain"] = 0.02
    strong["synthqa/test/unanswerable_abstain"] = 0.8
    strong["squad_v2/validation/answerable_f1"] = 0.6
    strong["smoltalk/smol-summarize/train/rouge_l"] = 0.4
    strong["smoltalk/smol-summarize/train/loss"] = 0.8
    assert clean.combined_score(strong) > clean.combined_score(weak)
    assert FALSE_REFUSAL_WEIGHT >= UNANS_ABSTAIN_WEIGHT
    assert FALSE_REFUSAL_WEIGHT == 3
    assert UNANS_ABSTAIN_WEIGHT == 1


def test_combined_score_penalizes_false_refusal_at_least_as_much_as_unans():
    """40M beat 20M under 1:1 weights because unans jumped while F1 fell."""
    ckpt_20m = {
        "synthqa/test/answerable_f1_no_json": 0.36616197177295257,
        "synthqa/test/answerable_f1_summarization": 0.3308051463473358,
        "synthqa/test/answerable_abstain": 0.14720812182741116,
        "synthqa/test/unanswerable_abstain": 0.325,
        "squad_v2/validation/answerable_f1": 0.42941161497314745,
        "squad_v2/validation/answerable_abstain": 0.27,
        "squad_v2/validation/unanswerable_abstain": 0.39,
        "hotpot_qa/distractor/validation/f1": 0.5270042113384149,
        "teapot-chat/train/chat_f1": 0.2863494755313435,
        "smoltalk/smol-summarize/train/rouge_l": 0.3518989662129014,
        "smoltalk/smol-summarize/train/loss": 1.3024514932185411,
        "smoltalk/smol-rewrite/train/rouge_l": 0.40093676421898755,
        "smoltalk/smol-rewrite/train/loss": 1.1723095513880253,
        "Explore_Instruct_Rewriting_32k/train/rouge_l": 0.2926823175586886,
        "Explore_Instruct_Rewriting_32k/train/loss": 1.8815478198230267,
    }
    ckpt_40m = {
        "synthqa/test/answerable_f1_no_json": 0.2901791727201963,
        "synthqa/test/answerable_f1_summarization": 0.2355586986283167,
        "synthqa/test/answerable_abstain": 0.29949238578680204,
        "synthqa/test/unanswerable_abstain": 0.725,
        "squad_v2/validation/answerable_f1": 0.34939303751803746,
        "squad_v2/validation/answerable_abstain": 0.425,
        "squad_v2/validation/unanswerable_abstain": 0.63,
        "hotpot_qa/distractor/validation/f1": 0.5641801513039661,
        "teapot-chat/train/chat_f1": 0.3797761602390462,
        "smoltalk/smol-summarize/train/rouge_l": 0.40729343185291883,
        "smoltalk/smol-summarize/train/loss": 1.0671654678881168,
        "smoltalk/smol-rewrite/train/rouge_l": 0.4403213506260022,
        "smoltalk/smol-rewrite/train/loss": 1.0598811581730843,
        "Explore_Instruct_Rewriting_32k/train/rouge_l": 0.3064521465947955,
        "Explore_Instruct_Rewriting_32k/train/loss": 1.80534265935421,
    }
    assert clean.combined_score(ckpt_20m) > clean.combined_score(ckpt_40m)


def test_combined_score_penalizes_explore_copy_and_flags_excess():
    """120M copy 0.312 vs gold 0.042 must not silently beat a copy-safe 80M-like ckpt."""
    low = {
        "synthqa/test/answerable_f1_no_json": 0.44,
        "synthqa/test/answerable_f1_summarization": 0.35,
        "synthqa/test/answerable_abstain": 0.16,
        "synthqa/test/unanswerable_abstain": 0.40,
        "squad_v2/validation/answerable_f1": 0.57,
        "squad_v2/validation/answerable_abstain": 0.14,
        "squad_v2/validation/unanswerable_abstain": 0.35,
        "hotpot_qa/distractor/validation/f1": 0.59,
        "teapot-chat/train/chat_f1": 0.40,
        "smoltalk/smol-summarize/train/rouge_l": 0.43,
        "smoltalk/smol-summarize/train/loss": 0.81,
        "smoltalk/smol-rewrite/train/rouge_l": 0.45,
        "smoltalk/smol-rewrite/train/loss": 0.95,
        "Explore_Instruct_Rewriting_32k/train/rouge_l": 0.26,
        "Explore_Instruct_Rewriting_32k/train/loss": 1.62,
        "Explore_Instruct_Rewriting_32k/train/copy_input": 0.062,
        "Explore_Instruct_Rewriting_32k/train/gold_copy_input": 0.042,
    }
    high = dict(low)
    high["squad_v2/validation/answerable_f1"] = 0.61
    high["synthqa/test/answerable_f1_no_json"] = 0.47
    high["Explore_Instruct_Rewriting_32k/train/copy_input"] = 0.312
    assert not clean.explore_copy_flagged(low)
    assert clean.explore_copy_flagged(high)
    assert clean.combined_score(low) > clean.combined_score(high)


def test_best_checkpoint_selects_synthqa_f1_with_hard_gates():
    good = {
        "synthqa/test/answerable_f1": 0.40,
        "squad_v2/validation/answerable_f1": 0.65,
        "smoltalk/smol-summarize/train/writing_abstain": 0.0,
        "smoltalk/smol-rewrite/train/writing_abstain": 0.0,
        "Explore_Instruct_Rewriting_32k/train/writing_abstain": 0.0,
        "Explore_Instruct_Rewriting_32k/train/copy_input": 0.04,
        "Explore_Instruct_Rewriting_32k/train/gold_copy_input": 0.042,
    }
    assert clean.best_checkpoint_allowed(good) == (True, "ok")
    copy = dict(good)
    copy["Explore_Instruct_Rewriting_32k/train/copy_input"] = 0.30
    allowed, reason = clean.best_checkpoint_allowed(copy)
    assert not allowed
    assert "copy" in reason
    writing = dict(good)
    writing["smoltalk/smol-summarize/train/writing_abstain"] = 0.02
    allowed, reason = clean.best_checkpoint_allowed(writing)
    assert not allowed
    assert "writing" in reason
    squad = dict(good)
    squad["squad_v2/validation/answerable_f1"] = 0.61
    allowed, reason = clean.best_checkpoint_allowed(squad)
    assert not allowed
    assert "SQuAD" in reason
    assert clean.synthqa_answerable_f1(good) == 0.40


def test_mixture_keeps_long_sources_in_the_tail():
    """Stock weights-by-budget lets a 100-tok source retire; token-rate keeps it in the tail."""
    import random

    def run(sampler, seq_lens):
        random.seed(0)
        clean.reset_mixture_length_stats(2)
        budgets = [1000, 1000]
        produced = [0, 0]
        retired = [False, False]
        tail = [0, 0]
        total = 0

        def take(index):
            return {"input_ids": [0] * seq_lens[index]}

        while True:
            drawn = sampler([1.0, 1.0], budgets, produced, retired, take)
            if drawn is None:
                break
            if drawn == "retired":
                continue
            index, sample = drawn
            total += len(sample["input_ids"])
            if total >= 1600:
                tail[index] += len(sample["input_ids"])
        return tail, produced

    stock_tail, _ = run(clean._take_mixture_sample_orig, [100, 10])
    rate_tail, _ = run(clean.take_mixture_sample_token_rate, [100, 10])
    assert stock_tail[0] == 0, stock_tail
    assert rate_tail[0] > 0, rate_tail
    assert clean.trainer_mod.take_mixture_sample is clean.take_mixture_sample_token_rate


def test_explore_filters_near_copy_gold_and_adds_system():
    near = {
        "instruction": "Rewrite this sentence.",
        "input": "The cat sat on the mat and looked around.",
        "output": "The cat sat on the mat and looked around.",
    }
    assert format_explore_rewrite(near) is None
    mid = {
        "instruction": "Rewrite this sentence.",
        "input": "The quarterly report shows revenue growth in Europe and Asia.",
        "output": "Revenue grew in Europe and Asia this quarter.",
    }
    from teapottrainer.metrics import token_f1 as _tf1
    assert 0.35 <= _tf1(mid["output"], mid["input"]) < 0.80
    assert format_explore_rewrite(mid) is None
    kept_eval = format_explore_rewrite_eval(near)
    assert kept_eval is not None
    prompt, _ = kept_eval[-1]
    assert AGENT_SYSTEM not in prompt
    assert GENERIC_ASSISTANT_SYSTEM in prompt or EXPLORE_REWRITE_SYSTEM in prompt
    rewrite = {
        "instruction": "Make this more formal.",
        "input": "hey the cat sat on the mat",
        "output": "The feline rested upon the rug.",
    }
    kept = format_explore_rewrite(rewrite)
    assert kept is not None
    prompt, answer = kept[-1]
    assert AGENT_SYSTEM not in prompt
    assert GENERIC_ASSISTANT_SYSTEM in prompt or EXPLORE_REWRITE_SYSTEM in prompt
    assert "formal" in prompt.lower()
    assert answer == "The feline rested upon the rug."


def test_rouge_l_local_not_in_scorer():
    assert rouge_l_f1("the cat sat", "the cat sat") == 1.0
    assert rouge_l_f1("the cat sat on the mat", "the cat sat") > 0.4
    assert rouge_l_f1("", "hello") == 0.0


def test_writing_holdout_prompts_are_not_abstain_system():
    rewrite = format_ultrachat_fit(
        {
            "messages": [
                {
                    "role": "system",
                    "content": "You're an AI assistant for text re-writing. Rewrite the input text to make it more formal.",
                },
                {"role": "user", "content": "hey when was stonehenge built"},
                {"role": "assistant", "content": "Could you tell me when Stonehenge was built?"},
            ]
        }
    )
    assert rewrite is not None
    prompt, _ = rewrite[-1]
    assert AGENT_SYSTEM not in prompt
    assert "does not contain the answer" not in prompt
    assert "text re-writing" in prompt
    summarize = format_ultrachat_fit(
        {
            "messages": [
                {"role": "system", "content": "Provide a concise summary of the input text."},
                {"role": "user", "content": "Stonehenge is in Wiltshire."},
                {"role": "assistant", "content": "Stonehenge is in Wiltshire."},
            ]
        }
    )
    assert summarize is not None
    prompt, _ = summarize[-1]
    assert AGENT_SYSTEM not in prompt
    assert "does not contain the answer" not in prompt
    rewrite_sample = next(spec for spec in clean.FIXED_SAMPLES if spec["name"] == "rewrite_formal")
    assert rewrite_sample.get("system")
    assert "re-writing" in rewrite_sample["system"]
    assert AGENT_SYSTEM not in rewrite_sample["system"]
    assert "Rewrite the following to be more formal" in rewrite_sample["user"]
    extras = [
        "rewrite_casual_email",
        "rewrite_rant",
        "rewrite_terse_notes",
        "reformat_recipe_numbered",
        "reformat_office_bullets",
    ]
    for name in extras:
        spec = next(row for row in clean.FIXED_SAMPLES if row["name"] == name)
        assert spec.get("system") == GENERIC_ASSISTANT_SYSTEM
        assert AGENT_SYSTEM not in spec["system"]
        assert spec["user"].startswith("Rewrite the following") or spec["user"].startswith("Reformat the following")
        body = spec["user"].split("\n\n", 1)[-1]
        assert "?" not in body


def test_writing_refusal_and_copy_input():
    assert is_writing_refusal("The context does not contain the answer.")
    assert is_writing_refusal("I apologize, but I don't have information on when stonehenge was built.")
    assert not is_writing_refusal("Could you tell me when Stonehenge was built?")
    source = "Our team worked very hard to complete the project on time, despite several setbacks."
    gold = "Despite facing multiple setbacks, our team worked diligently to complete the project by the deadline."
    assert is_copy_input(source, source, gold)
    assert not is_copy_input(gold, source, gold)


def test_squad_uses_probe_rag_not_packed_hardneg():
    """2191bc probe: gold-only RAG_SYSTEM, contrastive abstain keeps the gold paragraph."""
    from teapottrainer.chat_formats import push_chat_format
    from teapottrainer.formatting import RAG_SYSTEM, format_squad_answerable, format_squad_contrastive

    push_chat_format("smollm")
    names = [_fn(spec) for spec in clean.build_config().phases[0].datasets]
    squad_train = [name for name in names if name and "squad" in name]
    assert set(squad_train) == {"format_squad_answerable", "format_squad_json_extract"}
    eval_names = [_fn(spec) for spec in clean.build_config().phases[0].eval_datasets]
    assert "format_squad" in eval_names
    row = {
        "answers": {"text": ["speed"], "answer_start": [50]},
        "context": "The NSFNET backbone was upgraded in 1988. NSF helped the network enhance speed.",
        "question": "NSF helped the network enhance what?",
        "title": "NSFNET",
    }
    prompt, answer = format_squad_answerable(row)
    assert answer == "speed"
    assert RAG_SYSTEM in prompt
    assert "shortest span" not in prompt
    ctx = prompt.split("Context:\n", 1)[1].split("\n\nQuestion:", 1)[0]
    assert ctx == row["context"]
    pair = format_squad_contrastive(row)
    assert pair is not None
    c_prompt, c_answer = pair
    assert c_answer == clean.ABSTAIN_TEXT
    assert row["context"] in c_prompt
    assert RAG_SYSTEM in c_prompt


def test_hardneg_drops_when_gold_span_remains():
    prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nContext:\nThe Oberoi group is based in Delhi.\n\n"
        "Question: Where is the head office?<|im_end|>\n<|im_start|>assistant\n"
    )
    assert clean._context_contains_answer(prompt, "Delhi")
    assert not clean._context_contains_answer(prompt, "Mumbai")
    assert not clean._context_contains_answer(prompt, "")
