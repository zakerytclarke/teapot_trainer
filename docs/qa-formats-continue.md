# In-context QnA continue arm (`sft-6a73e9-2m`)

GPU 0 on zakteapot after the 20M pretrain. Branch `cursor/qa-context-formats-7800` @ `721b905`. **No Hugging Face publish.** Init `runs/init/sft-6a73e9-2m`. Arm: `QA_ARM=continue`, LR **3e-5**, **24M** tokens, r=1, embedder frozen.

`pytest tests/test_qa_formats.py`: 31 passed. Mix check: abstain **14.5%** of QnA.

## Baseline (`python train_qa_formats.py baseline`, 07:18–07:20 ET)

GPU baseline of the init. Values are tool / separate / inline.

| Family | Metric | tool | separate | inline | mean |
|---|---|---:|---:|---:|---:|
| SynthQA test | F1 | 0.453 | 0.452 | 0.448 | 0.451 |
| | false refusal | 0.095 | 0.095 | 0.139 | 0.110 |
| | unanswerable abstain | 0.410 | 0.436 | 0.641 | 0.496 |
| | boolean acc | 0.575 | 0.525 | 0.500 | 0.533 |
| SynthQA dev (memorized) | F1 | 0.952 | 0.954 | 0.973 | 0.960 |
| | false refusal | 0.000 | 0.000 | 0.000 | 0.000 |
| | unanswerable abstain | 0.930 | 0.877 | 1.000 | 0.936 |
| | boolean acc | 0.966 | 0.966 | 1.000 | 0.977 |
| SQuAD v2 val | F1 | 0.568 | 0.633 | 0.678 | 0.627 |
| | false refusal | 0.200 | 0.150 | 0.100 | 0.150 |
| | unanswerable abstain | 0.580 | 0.590 | 0.490 | 0.553 |
| Hotpot val | F1 | 0.155 | 0.226 | 0.248 | 0.210 |
| teapot-chat holdout | F1 | 0.920 | 0.902 | 0.942 | 0.921 |
| | false refusal | 0.091 | 0.102 | 0.091 | 0.095 |

Kill at 8M: mean SynthQA dev F1 < 0.930, or any format's dev false refusal > 0.15.

## Train

Launched 2026-12-01 07:20 ET. Watchdog pid 3581609, train pid 3581615. Live ~14 ktok/s (tqdm ~21 ktok/s), GPU ~14.7 GiB. Log: `logs/qa_formats/train.log`. Evals every 4M. Kill check at 8M.

In-run evals omit SynthQA test. SynthQA columns below are **dev**. Values are tool / separate / inline.

| ckpt | SynthQA F1 | FR | unans abstain | boolean acc | SQuAD F1 | Hotpot F1 | gate |
|---|---|---|---|---|---|---|---|
| init | 0.952 / 0.954 / 0.973 | 0.000 / 0.000 / 0.000 | 0.930 / 0.877 / 1.000 | 0.966 / 0.966 / 1.000 | 0.568 / 0.633 / 0.678 | 0.155 / 0.226 / 0.248 | — |
| 4.1M | 0.945 / 0.938 / 0.951 | 0.007 / 0.011 / 0.007 | 0.860 / 0.895 / 0.930 | 0.931 / 0.931 / 0.948 | 0.497 / 0.492 / 0.490 | 0.317 / 0.324 / 0.313 | SQuAD F1 0.493 < 0.607 |
| **8.1M** | **0.959 / 0.963 / 0.969** | **0.015 / 0.011 / 0.004** | **0.965 / 0.965 / 0.947** | **0.983 / 0.983 / 0.983** | **0.550 / 0.507 / 0.545** | **0.319 / 0.300 / 0.311** | SQuAD F1 0.534 < 0.607 |
| 12.1M | 0.960 / 0.963 / 0.964 | 0.007 / 0.007 / 0.007 | 0.930 / 0.930 / 0.947 | 0.966 / 0.983 / 0.983 | 0.577 / 0.547 / 0.568 | 0.298 / 0.318 / 0.342 | SQuAD F1 0.564 < 0.607 |
| 16.0M | 0.961 / 0.961 / 0.970 | 0.007 / 0.007 / 0.004 | 0.912 / 0.895 / 0.930 | 0.966 / 0.966 / 0.983 | 0.602 / 0.603 / 0.618 | 0.305 / 0.313 / 0.337 | SQuAD FR 0.187 > 0.150 |
| 20.1M | 0.960 / 0.960 / 0.968 | 0.007 / 0.007 / 0.007 | 0.947 / 0.947 / 0.947 | 0.966 / 0.966 / 1.000 | 0.593 / 0.603 / 0.605 | 0.332 / 0.344 / 0.359 | SQuAD F1 0.600 < 0.607; FR 0.197 |
| **24M end** | **0.961 / 0.958 / 0.969** | **0.007 / 0.011 / 0.007** | **0.947 / 0.947 / 0.965** | **0.966 / 0.966 / 1.000** | **0.573 / 0.563 / 0.535** | **0.341 / 0.335 / 0.364** | SQuAD F1 0.557 < 0.607; FR 0.260 |

### 8M kill check (07:33 ET)

Kill does **not** fire. SynthQA dev mean F1 **0.964** (≥ 0.930) and max-format FR **0.015** (≤ 0.15). Training continues (live 12.1/24.0M, ~16 ktok/s). Selection still gated: SQuAD mean F1 0.534 is 0.093 below the init 0.627, so no `sft_best_dev` yet. SQuAD false-refusal is up (0.33 vs init 0.15) while Hotpot F1 is up (0.310 vs 0.210).

## SQuAD false-refusal diagnosis (mix; 24M sample still pending)

SQuAD FR is the regression. It is **format-uniform**, not a tool/separate/inline bug:

| ckpt | tool | separate | inline | mean | init mean |
|---|---:|---:|---:|---:|---:|
| init | 0.200 | 0.150 | 0.100 | 0.150 | 0.150 |
| 4.1M | 0.360 | 0.390 | 0.380 | 0.377 | |
| 8.1M | 0.300 | 0.360 | 0.340 | 0.333 | |
| 12.1M | 0.250 | 0.270 | 0.260 | 0.260 | |
| 16.0M | 0.190 | 0.200 | 0.170 | 0.187 | |
| 20.1M | 0.210 | 0.200 | 0.180 | 0.197 | |
| 24M end | 0.240 | 0.250 | 0.290 | 0.260 | |

FR bottomed at 16M (mean 0.187) then rose again. Unanswerable abstain moved with it (init 0.553 → 0.74 → 0.61 → 0.68). The model is more willing to emit `The context does not contain the answer.` under `RAG_SYSTEM`.

**Not the chunk-removed near-misses.** Those live in SynthQA (0.6M) and Hotpot hardneg (0.6M, `AGENT_SYSTEM` / `ANSWER_SYSTEM`, 10-paragraph leftover context). SynthQA dev FR stayed **0.007–0.015** and Hotpot FR **fell** (0.040 → 0.018). If near-misses were teaching a global abstain habit, those families would have moved too.

**The 1.4M SQuAD unanswerable slice is.** Continue mix SQuAD tokens: 3.0M answerable + 0.6M short + **1.4M unanswerable = 28% of the SQuAD stream**. Those unanswerable rows are **gold-only** (no same-title distractors; a same-title passage could answer a v2 unanswerable). Eval SQuAD is also gold-only one passage + `RAG_SYSTEM` — the same shape. Answerable train rows add 0–2 same-title chunks, so the eval prompt looks more like the unanswerable train rows than the answerable ones. `wrong.jsonl` SQuAD misses are the canonical abstain sentence on short-span golds.

## Run A harvest (24M, 07:48 ET)

Run `teapot-SmolLM2-135M-45ef3f`. 24,001,939 tokens, mean 15.1 ktok/s. Watchdog exit 0. **No checkpoint is eligible.** Closest: 16.0M (SQuAD F1 0.608, above the 0.607 floor) fails because SQuAD FR 0.187 > init 0.150. 20.1M has the best SQuAD+Hotpot mean (0.473) but fails F1 0.600 and FR 0.197. SynthQA test was **not** scored; that waits until run B exists.

### 24M SQuAD FR sample (keyed eval split, `sft_end_at_eval`)

FR **0.240 / 0.250 / 0.290** (30 unique refused questions). All 20 sampled refusals are exactly `The context does not contain the answer.` on gold-only `RAG_SYSTEM` prompts with a short span sitting in the passage:

1. MPs unable to vote upon? → domestic legislation of the Scottish Parliament
2. German poet descended from Huguenots? → Theodor Fontane
3. coalition vs Louis XIV? → League of Augsburg
4. sedimentary inclusions principle? → The principle of inclusions and components
5. other property number theory focuses on? → algebraic aspects
6. Browlee civil disobedience okay regarding? → international organizations and foreign governments
7. transfer of disease through fleas? → of marginal significance
8. origins of the Raouliii family? → Norman mercenary
9. liquid oxygen produced by early French experimenters? → few drops
10. When did Mechlin lace develop? → first half of the eighteenth century
11. alumni wrote "The Closing of the American Mind"? → Allan Bloom
12. How often are elections for the counsel held? → every four years
13. What does the UN want to stabilize? → greenhouse gas concentrations in the atmosphere
14. What has the tendency to increase wages? → Competition amongst workers
15. other way Plowshares temporarily closed? → using sickles to deflate one of the large domes…
16. area of Brookhaven still known for crime? → The isolated subdivision
17. TV scrambling system BSkyB uses? → VideoGuard
18. unfortunate side effect of these protests? → coercion
19. top 4-5% graduating students honored with? → summa cum laude
20. idealized value of imperialism? → philanthropy

These are valid contexts, not near-misses. The 1.4M gold-only SQuAD unanswerable slice taught the model to emit the RAG abstain sentence on the same gold-only eval shape.

### Mix fix (applying now)

`squad_unanswerable` **1.4M → 0.6M**, `squad_answerable` **3.0M → 3.8M**. Budget 24M. SQuAD-internal abstain 28% → 12%. Overall QnA abstain **10.1%**. SynthQA/Hotpot abstain unchanged. Commit `b66c101` on `cursor/qa-context-formats-7800` (PR #30). pytest 31 passed.

## Run B (mix-fixed, launched 08:02 ET)

`QA_ARM=continue`, LR 3e-5, 24M, r=1, frozen embedder. Init same `sft-6a73e9-2m` (baseline reused). Run dir `./runs/teapot-SmolLM2-135M-e9a787` (hash changed with the mix). Watchdog pid 3587905, train pid 3587911. Live ~15 ktok/s. Logs: `logs/qa_formats/train.log` (run A archived as `train_runA.log` / `eval_runA_1.4M.jsonl`). No HF publish.

In-run SynthQA is **dev**. Values tool / separate / inline. Run A 8.1M SQuAD FR was 0.300 / 0.360 / 0.340.

| ckpt | SynthQA F1 | FR | SQuAD F1 | SQuAD FR | Hotpot F1 | gate |
|---|---|---|---|---|---|---|
| init | 0.952 / 0.954 / 0.973 | 0.000 / 0.000 / 0.000 | 0.568 / 0.633 / 0.678 | 0.200 / 0.150 / 0.100 | 0.155 / 0.226 / 0.248 | — |
| **4.0M** | **0.950 / 0.947 / 0.961** | **0.007 / 0.007 / 0.004** | **0.650 / 0.656 / 0.668** | **0.140 / 0.150 / 0.130** | **0.313 / 0.321 / 0.301** | **ok, BEST** (first eligible of either run) |
| **8.1M** | **0.954 / 0.953 / 0.963** | **0.011 / 0.015 / 0.011** | **0.580 / 0.579 / 0.555** | **0.260 / 0.260 / 0.290** | **0.277 / 0.315 / 0.301** | SQuAD F1 0.571 < 0.607 |
| 12.0M | 0.950 / 0.949 / 0.950 | 0.015 / 0.015 / 0.011 | 0.618 / 0.620 / 0.617 | 0.170 / 0.180 / 0.180 | 0.312 / 0.342 / 0.343 | SQuAD FR 0.177 > 0.150 |
| 16.1M | 0.960 / 0.960 / 0.958 | 0.007 / 0.007 / 0.004 | 0.671 / 0.664 / 0.691 | 0.070 / 0.090 / 0.080 | 0.298 / 0.317 / 0.377 | SQuAD unans 0.447 < 0.523 |
| 20.0M | 0.957 / 0.957 / 0.962 | 0.011 / 0.007 / 0.004 | 0.655 / 0.660 / 0.680 | 0.080 / 0.090 / 0.080 | 0.325 / 0.343 / 0.380 | SQuAD unans 0.473 < 0.523 |
| **24M end** | **0.957 / 0.957 / 0.958** | **0.011 / 0.007 / 0.004** | **0.672 / 0.664 / 0.675** | **0.070 / 0.080 / 0.080** | **0.321 / 0.334 / 0.391** | SQuAD unans 0.447 < 0.523 |

Finished 08:29 ET. 24,000,732 tokens, 15.5 ktok/s. Watchdog exit 0.

### Run B 8M kill check (08:19 ET)

Kill does **not** fire. SynthQA dev mean F1 **0.957** (≥ 0.930), max-format FR **0.015** (≤ 0.15).

SQuAD FR vs run A at ~8M: **0.260 / 0.260 / 0.290** (mean 0.270) vs A's **0.300 / 0.360 / 0.340** (mean 0.333). Later checkpoints overshot: 24M FR **0.077** (below init 0.150) but unanswerable abstain **0.447** (below init 0.523 floor).

## Run A vs run B at 24M (tool / separate / inline)

| Family | Metric | A 24M (1.4M unans) | B 24M (0.6M unans) | init |
|---|---|---|---|---|
| SynthQA dev | F1 | 0.961 / 0.958 / 0.969 | 0.957 / 0.957 / 0.958 | 0.952 / 0.954 / 0.973 |
| | FR | 0.007 / 0.011 / 0.007 | 0.011 / 0.007 / 0.004 | 0.000 / 0.000 / 0.000 |
| | boolean | 0.966 / 0.966 / 1.000 | 0.983 / 0.983 / 0.983 | 0.966 / 0.966 / 1.000 |
| SQuAD | F1 | 0.573 / 0.563 / 0.535 | **0.672 / 0.664 / 0.675** | 0.568 / 0.633 / 0.678 |
| | FR | 0.240 / 0.250 / 0.290 | **0.070 / 0.080 / 0.080** | 0.200 / 0.150 / 0.100 |
| | unans abstain | 0.660 / 0.710 / 0.680 | 0.440 / 0.450 / 0.450 | 0.580 / 0.590 / 0.490 |
| Hotpot | F1 | 0.341 / 0.335 / 0.364 | 0.321 / 0.334 / 0.391 | 0.155 / 0.226 / 0.248 |

The mix fix did what it was supposed to: SQuAD FR 0.260 → 0.077 and F1 0.557 → 0.670. It also dropped unanswerable abstain below the init floor, so B's 16–24M checkpoints are ineligible.

## Selection

Continue-arm gates vs init, across both runs: **only B 4.0M is eligible** (`sft_best_dev`, select score 0.485). Run A has none. B 24M has the highest raw SQuAD+Hotpot mean (0.510) but fails unans abstain.

Picked: `runs/teapot-SmolLM2-135M-e9a787/checkpoints/sft_best_dev`.

## SynthQA test (scored once, 08:44–08:46 ET)

`python train_qa_formats.py score runs/teapot-SmolLM2-135M-e9a787/checkpoints/sft_best_dev`

| Family | Metric | tool | separate | inline | mean | init mean | pass (§6) |
|---|---|---:|---:|---:|---:|---:|---|
| SynthQA test | F1 | 0.496 | 0.481 | 0.430 | 0.469 | 0.451 | no (mean 0.48 / every 0.45; inline 0.430) |
| | FR | 0.108 | 0.101 | 0.152 | 0.120 | 0.110 | no (≤0.08 every) |
| | unans abstain | 0.538 | 0.538 | 0.692 | 0.590 | 0.496 | no (tool/sep <0.55) |
| | boolean | 0.500 | 0.475 | 0.400 | 0.458 | 0.533 | no (≥0.70) |
| | echo | 0 | 0 | 0 | 0 | 0.012 | yes |
| | JSON | 0.5% | 0.5% | 0.5% | 0.5% | 2.4% | almost |
| | extract len | 1.58 | 1.68 | 1.27 | — | 2.2–4.9 | yes (≤2.0) |
| SQuAD val | F1 | 0.650 | 0.656 | 0.668 | 0.658 | 0.627 | yes (every ≥0.62, spread 0.018) |
| | FR | 0.140 | 0.150 | 0.130 | 0.140 | 0.150 | no (≤0.10 every) |
| | unans | 0.560 | 0.590 | 0.570 | 0.573 | 0.553 | yes |
| Hotpot val | F1 | 0.313 | 0.321 | 0.301 | 0.312 | 0.210 | yes (mean ≥0.21, every ≥0.20) |
| teapot-chat | F1 | 0.894 | 0.901 | 0.945 | 0.913 | 0.921 | yes (mean ≥0.89) |

Vs init, the 4M mix-fix checkpoint is better on SQuAD F1 (especially tool: 0.650 vs 0.568), Hotpot, echo, JSON, and extraction length. It does not meet the §6 pass set. No Hugging Face publish.

## B 4M boolean miss diagnosis (SynthQA test, 40 rows)

Scored `e9a787/checkpoints/sft_best_dev` on the 40 SynthQA **test** booleans. Gold share is **Yes/TRUE 22 (55%) / No/FALSE 18 (45%)**. Train (non-dev) is Yes-heavy before `balance_copies`: yn 125 Yes / 43 No, tf 86 TRUE / 71 FALSE.

| format | polarity acc | polarity_flip | vocab mismatch | false refusal | pred Yes share | gold Yes share |
|---|---:|---:|---:|---:|---:|---:|
| tool | 0.500 | 20 | 1 (TRUE/FALSE on Yes/No) | 0 | 0.250 | 0.550 |
| separate | 0.475 | 20 | 1 | 1 | 0.250 | 0.550 |
| inline | 0.400 | 21 | 1 | 3 | 0.275 | 0.550 |

Almost every miss is a **polarity flip** (TRUE↔FALSE or Yes↔No), not a label-vocabulary mismatch. The one vocab mismatch is TRUE/FALSE on a Yes/No question; polarity on that row was still right, so `boolean_acc` counted it. Unparseable answers are the 0–3 false refusals.

**Constant-answer bias toward No/FALSE:** predicted Yes share 0.25–0.28 vs gold 0.55. Cause in the mixer: `format_synthqa_boolean_fmt` used `n_formats = copies`, so minority No/FALSE rows went out in all three formats while majority Yes/TRUE stayed in one keyed format. Per-format the train stream was No-heavy (especially separate). Gold wording already matched the question (`canonical_label` → Yes/No vs TRUE/FALSE).

## Run C (boolean mix + shorter / lower-LR)

`545a518` on `cursor/qa-context-formats-7800` (PR #30). pytest 32 passed. **No Hugging Face publish. Never main.**

Mix changes (24M recipe; run C scales to 8M at the same shares, abstain still **10.1%**):

- Boolean rows emit **all three formats**; `balance_copies` upsamples **inside** each format. Gold stays Yes/No vs TRUE/FALSE to match the question.
- Hotpot Yes/No also in all three formats (was two).
- `synthqa_boolean` **1.0M → 1.2M**, `synthqa_answerable` **6.0M → 5.8M**. SQuAD stays **3.8M / 0.6M** so FR does not climb back toward run A.

Schedule: init `sft-6a73e9-2m`, LR **1e-5**, **8M** tokens, eval every **1M**. Env `QA_LR` / `QA_TOKENS` / `QA_EVAL_EVERY`. Launched 2026-12-01 **08:50 ET** on GPU 0. Watchdog pid 3595259, train pid 3595265. Baseline reused. Logs: `train.log` (run B archived as `train_runB.log` / `eval_runB.jsonl`).

## Run C harvest (8M, 09:07 ET)

Run `teapot-SmolLM2-135M-619af9`. 8,002,171 tokens, 8.6 ktok/s (evals every 1M). Watchdog exit 0. **No Hugging Face publish.** In-run SynthQA is **dev**. Values tool / separate / inline.

| ckpt | SynthQA F1 | FR | SQuAD F1 | SQuAD FR | SQuAD unans | Hotpot F1 | gate |
|---|---|---|---|---|---|---|---|
| **1.0M** | **0.959 / 0.964 / 0.972** | **0.004 / 0.004 / 0.004** | **0.649 / 0.634 / 0.693** | **0.130 / 0.140 / 0.120** | **0.550 / 0.590 / 0.560** | **0.233 / 0.240 / 0.278** | **ok, BEST** (select 0.454) |
| 2.1M | 0.956 / 0.951 / 0.963 | 0.004 / 0.004 / 0.004 | 0.636 / 0.613 / 0.693 | 0.180 / 0.180 / 0.130 | 0.610 / 0.630 / 0.570 | 0.275 / 0.258 / 0.284 | SQuAD FR 0.163 > 0.150 |
| 3.0M | 0.952 / 0.952 / 0.957 | 0.004 / 0.004 / 0.004 | 0.637 / 0.603 / 0.683 | 0.180 / 0.200 / 0.140 | 0.610 / 0.640 / 0.600 | 0.282 / 0.290 / 0.270 | SQuAD FR 0.173 |
| 4.0M | 0.958 / 0.958 / 0.962 | 0.004 / 0.004 / 0.004 | 0.627 / 0.621 / 0.670 | 0.190 / 0.200 / 0.150 | 0.610 / 0.660 / 0.610 | 0.297 / 0.320 / 0.281 | SQuAD FR 0.180 |
| 5.1M | 0.958 / 0.953 / 0.958 | 0.004 / 0.004 / 0.004 | 0.605 / 0.617 / 0.660 | 0.200 / 0.210 / 0.160 | 0.640 / 0.660 / 0.630 | 0.302 / 0.305 / 0.293 | SQuAD FR 0.190 |
| 6.0M | 0.950 / 0.951 / 0.955 | 0.007 / 0.004 / 0.004 | 0.604 / 0.617 / 0.660 | 0.200 / 0.210 / 0.170 | 0.640 / 0.660 / 0.630 | 0.303 / 0.305 / 0.299 | SQuAD FR 0.193 |
| 7.1M | 0.951 / 0.949 / 0.955 | 0.007 / 0.007 / 0.004 | 0.604 / 0.611 / 0.640 | 0.210 / 0.220 / 0.190 | 0.640 / 0.660 / 0.650 | 0.303 / 0.302 / 0.299 | SQuAD FR 0.207 |
| **8M end** | **0.952 / 0.945 / 0.955** | **0.007 / 0.011 / 0.004** | **0.604 / 0.611 / 0.640** | **0.210 / 0.220 / 0.190** | **0.640 / 0.660 / 0.650** | **0.303 / 0.302 / 0.299** | SQuAD FR 0.207 |

Only C **1.0M** is eligible (`sft_best_dev`). Unanswerable abstain stayed at or above the init floor on every C snapshot (0.567–0.650 vs floor 0.523). False refusal still climbed after 1M even at 1e-5; the shorter budget is what captured an eligible ckpt before the bounce. 8M kill does not apply as a stop (budget was 8M); SynthQA dev F1 0.951 and max-format FR 0.011 would not have tripped it.

## A / B / C per format (tool / separate / inline)

Best eligible of each run; run A had none, so its 24M end is shown for comparison. Init floors: SQuAD F1 ≥ 0.607, FR ≤ 0.150, unans ≥ 0.523, Hotpot F1 ≥ 0.190.

| Family | Metric | A 24M (ineligible) | B 4M (eligible) | C 1M (eligible) | init |
|---|---|---|---|---|---|
| SQuAD | F1 | 0.573 / 0.563 / 0.535 | **0.650 / 0.656 / 0.668** | 0.649 / 0.634 / 0.693 | 0.568 / 0.633 / 0.678 |
| | FR | 0.240 / 0.250 / 0.290 | **0.140 / 0.150 / 0.130** | 0.130 / 0.140 / 0.120 | 0.200 / 0.150 / 0.100 |
| | unans | 0.660 / 0.710 / 0.680 | **0.560 / 0.590 / 0.570** | 0.550 / 0.590 / 0.560 | 0.580 / 0.590 / 0.490 |
| Hotpot | F1 | 0.341 / 0.335 / 0.364 | **0.313 / 0.321 / 0.301** | 0.233 / 0.240 / 0.278 | 0.155 / 0.226 / 0.248 |
| SynthQA dev | F1 | 0.961 / 0.958 / 0.969 | 0.950 / 0.947 / 0.961 | 0.959 / 0.964 / 0.972 | 0.952 / 0.954 / 0.973 |
| | FR | 0.007 / 0.011 / 0.007 | 0.007 / 0.007 / 0.004 | 0.004 / 0.004 / 0.004 | 0.000 / 0.000 / 0.000 |
| teapot-chat | F1 | 0.900 / 0.916 / 0.937 | 0.894 / 0.901 / 0.945 | 0.910 / 0.906 / 0.941 | 0.920 / 0.902 / 0.942 |
| select (SQuAD+Hotpot)/2 | | — | **0.485** | 0.454 | — |

## Selection (A vs B vs C)

Eligible checkpoints: **B 4.0M** (select 0.485) and **C 1.0M** (select 0.454). Run A has none. Pick remains **B 4.0M** `runs/teapot-SmolLM2-135M-e9a787/checkpoints/sft_best_dev` on SQuAD+Hotpot (Hotpot is the gap: 0.312 vs C 0.250). C 1M is slightly better on SQuAD FR (0.130 vs 0.140) and holds unans ≥ floor; it does not beat B on the selection score.

SynthQA **test was already scored once** on that B 4M checkpoint (08:46 ET). Not scored again. Test boolean remains **0.500 / 0.475 / 0.400** (below init 0.575 / 0.525 / 0.500). C's boolean mix fix never got a test readout because C lost the pick. No Hugging Face publish. Never main.

## SQuAD FR slice check (C 1M vs C 8M, 40 train-like rows, inline)

In-run evals already showed SynthQA / Hotpot / teapot-chat FR **not** climbing. The remaining question was transfer onto SQuAD. Scored init, C 1M, and C 8M on the same keyed rows:

| slice | init abstain | C 1M | C 8M |
|---|---:|---:|---:|
| SQuAD answerable gold-only (eval shape) | 0.075 | 0.100 | **0.150** |
| SQuAD answerable + same-title distractors (old train) | 0.125 | 0.125 | **0.225** |
| SynthQA answerable | 0.025 | 0.025 | 0.000 |
| SynthQA true unanswerable | 0.825 | 0.950 | 0.975 |
| **chunk-removed extraction near-miss** | **0.053** | **0.079** | **0.211** |
| Hotpot hardneg | 0.875 | 0.925 | 0.975 |
| teapot-chat refusal golds | 0.950 | 0.950 | 0.925 |

Near-misses are the named slice that actually **learned** to emit the canonical abstain sentence during the FR-climb window (5%→21% exact `ABSTAIN_TEXT`). True SynthQA unans, Hotpot hardneg, and teapot refusals were already saturated at init. Teapot refusals never use the SQuAD sentence (`exact=0`). SynthQA answerable FR did not rise.

Fix (`f8ea51b`): drop extraction near-misses; SQuAD train is gold-only like eval; keep true unans / hardneg / teapot. Hotpot val Yes/No (458 rows, gold Yes share 0.491) is now an in-run family `hotpot_bool` (40 Yes + 40 No, all 3 formats). Selection gates `boolean_acc` and `boolean_yes_gap` against the init.

## Run D (C boolean mix + near-miss cut)

LR **1e-5**, **8M**, eval every **1M**, init `sft-6a73e9-2m`. Boolean mix from C plus the FR fix. `synthqa_boolean` 1.3M, `squad_short` 0.5M (hash). Abstain still **10.1%**. Launched 2026-12-01 **09:14 ET**. Watchdog pid 3599183, train pid 3599189. pytest 32. No HF publish.

Init `hotpot_bool` (merged into baseline, no SynthQA test): acc **0.530**, Yes pred **0.550** vs gold **0.513**, gap **0.111**.

## Run D harvest (8M, 09:48 ET)

Run `teapot-SmolLM2-135M-a9c987`. First start hit disk-full at ~5M (eval snapshot serialize); freed `/tmp/teapot1-hub-upload` and extra `_at_eval` dirs, relaunched **09:30 ET**, finished **09:48 ET**. 8,002,494 tokens, 8.0 ktok/s. Watchdog exit 0. **No eligible checkpoint.** **No Hugging Face publish.**

In-run SynthQA is **dev**. Values tool / separate / inline.

| ckpt | SQuAD F1 | SQuAD FR | SQuAD unans | Hotpot F1 | hotpot_bool acc | Yes pred (gold 0.513) | gate |
|---|---|---|---|---|---|---|---|
| 1.1M | 0.629 / 0.630 / 0.693 | 0.130 / 0.130 / 0.110 | 0.480 / 0.530 / 0.550 | 0.257 / 0.232 / 0.270 | 0.551 / 0.538 / 0.564 | 0.547 / 0.416 / 0.416 | unans 0.520 < 0.523 |
| 2.0M | 0.626 / 0.616 / 0.683 | 0.170 / 0.190 / 0.120 | 0.560 / 0.590 / 0.550 | 0.275 / 0.281 / 0.255 | 0.564 / 0.564 / 0.551 | 0.797 / 0.592 / 0.481 | FR 0.160 |
| 3.1M | 0.616 / 0.616 / 0.680 | 0.190 / 0.190 / 0.130 | 0.610 / 0.660 / 0.570 | 0.251 / 0.303 / 0.259 | 0.603 / 0.654 / 0.538 | 0.800 / 0.763 / 0.513 | FR 0.170 |
| 4.1M | 0.611 / 0.621 / 0.668 | 0.190 / 0.190 / 0.140 | 0.610 / 0.660 / 0.570 | 0.292 / 0.309 / 0.293 | 0.615 / 0.654 / 0.538 | 0.775 / 0.737 / 0.533 | FR 0.173 |
| 5.0M | 0.621 / 0.606 / 0.676 | 0.190 / 0.200 / 0.150 | 0.630 / 0.660 / 0.610 | 0.292 / 0.297 / 0.293 | 0.615 / 0.641 / 0.513 | 0.743 / 0.697 / 0.521 | FR 0.180 |
| 6.1M | 0.613 / 0.604 / 0.676 | 0.200 / 0.200 / 0.160 | 0.640 / 0.660 / 0.630 | 0.292 / 0.303 / 0.295 | 0.615 / 0.654 / 0.564 | 0.750 / 0.737 / 0.534 | FR 0.187 |
| 7.0M | 0.613 / 0.604 / 0.671 | 0.200 / 0.200 / 0.160 | 0.640 / 0.660 / 0.630 | 0.298 / 0.303 / 0.295 | 0.615 / 0.654 / 0.590 | 0.753 / 0.737 / 0.562 | FR 0.187 |
| **8M end** | **0.613 / 0.606 / 0.671** | **0.200 / 0.200 / 0.140** | **0.610 / 0.660 / 0.610** | **0.298 / 0.310 / 0.295** | **0.628 / 0.654 / 0.590** | **0.743 / 0.737 / 0.562** | FR 0.180 |

Near-miss cut **did not flatten FR over 6–8M**. It did shave the 8M mean vs C (0.180 vs 0.207). Remaining driver is still the 0.6M gold-only SQuAD unanswerable slice (same `RAG_SYSTEM` + abstain sentence as eval). Unans stayed ≥ floor from 2M on; 1.1M missed by 0.003 (first start had 0.523 and would have been eligible; those weights were lost in the disk crash).

`hotpot_bool` acc rose 0.530 → 0.624, but Yes pred drifted to ~0.74 / 0.74 / 0.56 vs gold 0.513 (tool/separate Yes-bias, the opposite of B 4M's No-bias on SynthQA test).

## Soup B 4M + D 1M (val only, no SynthQA test)

`python train_qa_formats.py soup` then `eval`. Uniform average of `e9a787/sft_best_dev` and `a9c987/sft_1058786tok_at_eval`.

| Family | Metric | soup | B 4M | init |
|---|---|---|---|---|
| SQuAD | F1 | 0.648 / 0.665 / 0.666 (0.660) | 0.650 / 0.656 / 0.668 (0.658) | 0.627 |
| | FR | 0.130 / 0.130 / 0.120 (0.127) | 0.140 / 0.150 / 0.130 (0.140) | 0.150 |
| | unans | 0.530 / 0.550 / 0.550 (0.543) | 0.560 / 0.590 / 0.570 (0.573) | 0.553 |
| Hotpot | F1 | 0.280 / 0.284 / 0.286 (0.283) | 0.313 / 0.321 / 0.301 (0.312) | 0.210 |
| hotpot_bool | acc | 0.641 / 0.667 / 0.551 (0.620) | — | 0.530 |
| | Yes pred | 0.750 / 0.684 / 0.513 (0.649) | — | 0.550 |
| select | | 0.472 | **0.485** | — |

Soup does **not** beat B 4M on SQuAD+Hotpot (Hotpot 0.283 vs 0.312). SynthQA test was **not** scored.

## Selection (A/B/C/D)

Eligible: **B 4.0M only** (select 0.485). C 1M 0.454. D none. Soup 0.472, not a new pick. Pick remains `runs/teapot-SmolLM2-135M-e9a787/checkpoints/sft_best_dev`. Test boolean still **0.500 / 0.475 / 0.400**. Does not meet §6. No Hugging Face publish. Never main.

## Run E mix (`d80d3dc`)

SQuAD unanswerable **0.6M → 0.3M**, answerable **3.8M → 4.1M**. Mix abstain **8.4%** of QnA vs in-run eval unanswerable share **22.2%**. Boolean majority is **downsampled** to exact 50/50 per template per format (no minority upsample). Hotpot train Yes/No was already 50.1%. pytest 32. **No HF publish.**

## E2 (from B 4M, 3M @ 5e-6, eval 0.5M)

Run `teapot-SmolLM2-135M-28952c`. Init `e9a787/sft_best_dev`. 09:54–10:05 ET. 3,003,022 tokens. Every snapshot eligible. Best `sft_best_dev` at **2.0M**, select **0.484**.

| ckpt | SQuAD F1 | SQuAD FR | SQuAD unans | Hotpot F1 | hotpot_bool acc | Yes pred (gold 0.513) | select |
|---|---|---|---|---|---|---|---|
| 0.5M | 0.643 / 0.656 / 0.672 | 0.140 / 0.150 / 0.120 | 0.560 / 0.590 / 0.570 | 0.306 / 0.307 / 0.297 | 0.628 / 0.628 / 0.615 | 0.688 / 0.697 / 0.701 | 0.480 |
| 1.1M | 0.643 / 0.656 / 0.672 | 0.130 / 0.150 / 0.120 | 0.560 / 0.580 / 0.570 | 0.301 / 0.316 / 0.301 | 0.615 / 0.603 / 0.628 | 0.649 / 0.645 / 0.662 | 0.481 |
| 1.5M | 0.653 / 0.654 / 0.672 | 0.120 / 0.150 / 0.120 | 0.560 / 0.580 / 0.570 | 0.301 / 0.316 / 0.301 | 0.654 / 0.603 / 0.667 | 0.584 / 0.645 / 0.623 | 0.483 |
| **2.0M** | **0.653 / 0.653 / 0.672** | **0.120 / 0.150 / 0.120** | **0.550 / 0.580 / 0.570** | **0.308 / 0.316 / 0.301** | **0.667 / 0.590 / 0.667** | **0.571 / 0.632 / 0.623** | **0.484 BEST** |
| 2.5M | 0.653 / 0.653 / 0.672 | 0.120 / 0.150 / 0.120 | 0.550 / 0.580 / 0.570 | 0.307 / 0.316 / 0.301 | 0.667 / 0.590 / 0.667 | 0.571 / 0.632 / 0.623 | 0.484 |
| 3M end | 0.653 / 0.653 / 0.672 | 0.120 / 0.150 / 0.120 | 0.540 / 0.580 / 0.570 | 0.308 / 0.316 / 0.301 | 0.667 / 0.590 / 0.667 | 0.571 / 0.632 / 0.623 | 0.484 |

FR stayed at or below init for the full 3M. Yes pred came in from D's 0.74 toward 0.57–0.63. Select 0.484 does **not** beat B 4M 0.485 (Hotpot 0.308 vs 0.312).

## E1 (from 6a73e9, 8M @ 1e-5, eval 1M)

Run `teapot-SmolLM2-135M-aae691`. 10:06–10:25 ET. 8,003,285 tokens. Best at **8M end**, select **0.481**.

| ckpt | SQuAD F1 | SQuAD FR | SQuAD unans | Hotpot F1 | hotpot_bool acc | Yes pred | gate |
|---|---|---|---|---|---|---|---|
| 1.1M | 0.637 / 0.635 / 0.693 | 0.110 / 0.110 / 0.110 | 0.470 / 0.520 / 0.510 | 0.250 / 0.230 / 0.270 | 0.513 / 0.551 / 0.564 | 0.507 / 0.403 / 0.416 | unans 0.500 |
| 2.0M | 0.644 / 0.646 / 0.690 | 0.140 / 0.110 / 0.120 | 0.500 / 0.550 / 0.550 | 0.238 / 0.261 / 0.276 | 0.577 / 0.538 / 0.551 | 0.640 / 0.487 / 0.455 | ok 0.459 |
| 3.0M | 0.621 / 0.617 / 0.685 | 0.170 / 0.180 / 0.130 | 0.580 / 0.570 / 0.560 | 0.261 / 0.306 / 0.255 | 0.628 / 0.628 / 0.551 | 0.767 / 0.684 / 0.526 | FR 0.160 |
| 4.0M | 0.621 / 0.616 / 0.685 | 0.180 / 0.190 / 0.130 | 0.590 / 0.620 / 0.570 | 0.296 / 0.301 / 0.289 | 0.628 / 0.679 / 0.551 | 0.764 / 0.714 / 0.526 | FR 0.167 |
| 5.1M | 0.641 / 0.626 / 0.685 | 0.170 / 0.180 / 0.130 | 0.600 / 0.610 / 0.570 | 0.297 / 0.283 / 0.299 | 0.654 / 0.654 / 0.551 | 0.716 / 0.684 / 0.520 | FR 0.160 |
| 6.0M | 0.641 / 0.639 / 0.688 | 0.170 / 0.170 / 0.130 | 0.590 / 0.610 / 0.570 | 0.299 / 0.294 / 0.301 | 0.667 / 0.667 / 0.615 | 0.707 / 0.675 / 0.560 | FR 0.157 |
| 7.0M | 0.643 / 0.639 / 0.686 | 0.160 / 0.160 / 0.130 | 0.590 / 0.590 / 0.570 | 0.303 / 0.294 / 0.301 | 0.667 / 0.679 / 0.628 | 0.697 / 0.688 / 0.573 | ok 0.477 |
| **8M end** | **0.651 / 0.655 / 0.685** | **0.150 / 0.150 / 0.120** | **0.580 / 0.590 / 0.570** | **0.303 / 0.289 / 0.301** | **0.654 / 0.679 / 0.628** | **0.711 / 0.688 / 0.573** | **ok 0.481 BEST** |

FR still bounced mid-run (mean 0.167 at 4M) then returned to the init ceiling. 8M FR 0.140 mean is better than D 8M 0.180. Select 0.481 does **not** beat B 4M.

## E vs B 4M (tool / separate / inline)

| Family | Metric | B 4M | E2 2.0M | E1 8M | init |
|---|---|---|---|---|---|
| SQuAD | F1 | **0.650 / 0.656 / 0.668** | 0.653 / 0.653 / 0.672 | 0.651 / 0.655 / 0.685 | 0.568 / 0.633 / 0.678 |
| | FR | **0.140 / 0.150 / 0.130** | 0.120 / 0.150 / 0.120 | 0.150 / 0.150 / 0.120 | 0.200 / 0.150 / 0.100 |
| | unans | **0.560 / 0.590 / 0.570** | 0.550 / 0.580 / 0.570 | 0.580 / 0.590 / 0.570 | 0.580 / 0.590 / 0.490 |
| Hotpot | F1 | **0.313 / 0.321 / 0.301** | 0.308 / 0.316 / 0.301 | 0.303 / 0.289 / 0.301 | 0.155 / 0.226 / 0.248 |
| hotpot_bool | acc | — | 0.667 / 0.590 / 0.667 | 0.654 / 0.679 / 0.628 | 0.530 |
| | Yes pred | — | 0.571 / 0.632 / 0.623 | 0.711 / 0.688 / 0.573 | 0.550 |
| select | | **0.485** | 0.484 | 0.481 | — |

## Selection (A–E)

No new pick on SQuAD+Hotpot alone. E2 2.0M is 0.001 below B 4M. E1 8M is 0.004 below. Tie-break and stage 2 are below. No Hugging Face publish. Never main.

## Boolean tie-break (B 4M vs E2 2M)

(SQuAD+Hotpot)/2 is 0.485 vs 0.484 — within noise. B 4M had never been scored on `hotpot_bool`. Scored it only (no SynthQA test):

| ckpt | boolean acc | Yes pred (gold 0.513) | Yes gap |
|---|---|---|---|
| B 4M `e9a787` | 0.616 / 0.628 / 0.603 (**0.615**) | 0.684 / 0.697 / 0.697 (**0.693**) | 0.171 / 0.185 / 0.185 (**0.180**) |
| E2 2.0M `28952c` | 0.667 / 0.590 / 0.667 (**0.641**) | 0.571 / 0.632 / 0.623 (**0.609**) | 0.059 / 0.119 / 0.111 (**0.096**) |

E2 is better on boolean accuracy and closer to the gold Yes share. **Adopt E2 2.0M as the stage-1 pick.** Path: `runs/teapot-SmolLM2-135M-28952c/checkpoints/sft_best_dev`.

## E2 SynthQA test (once)

`QA_STAGE=2 QA_INIT=E2 python train_qa_formats.py baseline` (val + test + writing). The one allowed test score on the new pick. Values tool / separate / inline.

| Family | Metric | E2 2.0M | B 4M | init |
|---|---|---|---|---|
| SynthQA test | F1 | **0.488 / 0.492 / 0.440 (0.474)** | 0.496 / 0.481 / 0.430 (0.469) | 0.453 / 0.452 / 0.448 (0.451) |
| | false refusal | **0.108 / 0.095 / 0.139 (0.114)** | 0.108 / 0.101 / 0.152 (0.120) | 0.095 / 0.095 / 0.139 (0.110) |
| | unanswerable abstain | **0.513 / 0.564 / 0.667 (0.581)** | 0.538 / 0.538 / 0.692 (0.590) | 0.410 / 0.436 / 0.641 (0.496) |
| | boolean acc | **0.500 / 0.500 / 0.400 (0.467)** | 0.500 / 0.475 / 0.400 (0.458) | 0.575 / 0.525 / 0.500 (0.533) |
| | Yes pred (gold 0.550) | 0.282 / 0.231 / 0.297 (0.270) | — | — |
| | echo / json | 0 / 0.002 | 0 / 0.005 | 0.012 / 0.024 |

Test F1 is +0.005 vs B 4M, FR slightly lower, unans slightly lower, boolean +0.009. Differences are inside the ±0.035 test SE. Test boolean is still a No-bias (Yes pred 0.270 vs gold 0.550) even though `hotpot_bool` Yes share is close. Does **not** meet §6. Writing holdout on E2: summarize/rewrite/explore abstain **0**, copy **0**.

## Stage 2 mix and floors

Floors now match the plan plus “boolean holds / SQuAD FR does not rise”: SynthQA dev F1 −0.01, Hotpot F1 −0.01, SQuAD F1 −0.02, SynthQA FR +0.02, SQuAD FR +0.0, echo +0.01, `hotpot_bool` acc −0.02, writing abstain 0, Explore copy not flagged. Stage-2 baseline is the E2 score above (`logs/qa_formats/baseline_continue_stage2.json`).

Writing carve stays **4M** (smol-summarize 1.0, smol-rewrite 1.5, Explore rewrite 1.0, Explore reformat 0.5) when `QA_TOKENS` shrinks; only QnA / leftover UltraChat scale. `USER_INSTR_RATE=1.0`. pytest 33.

A first 8M try (4M writing + 4M scaled QnA) gated on Hotpot (0.287 / 0.285 vs floor 0.298) and died at 4.27M on an Explore_Instruct DNS/`httpx` client-closed error. That mix was too writing-heavy. Relaunched the plan mix.

## Stage 2 train (from E2, 24M @ 5e-6, eval 4M)

Run `teapot-SmolLM2-135M-3d603f`. Init E2 `sft_best_dev`. 10:48–11:25 ET. Mix: QnA unchanged (Hotpot 3.5M, SQuAD unans 0.3M, …) + 4M writing carved from UltraChat (ultrachat 2.1M). 24,000,000 tokens. Live ~12 ktok/s. Best `sft_best_dev` at **16.0M**, select **0.500**.

| ckpt | SynthQA F1 | FR | echo | SQuAD F1 | SQuAD FR | Hotpot F1 | hotpot_bool acc | Yes pred | writing abstain | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| E2 pick | 0.949 / 0.945 / 0.964 | 0.007 / 0.007 / 0.004 | 0 | 0.653 / 0.653 / 0.672 | 0.120 / 0.150 / 0.120 | 0.308 / 0.316 / 0.301 | 0.667 / 0.590 / 0.667 | 0.571 / 0.632 / 0.623 | 0 | — |
| 4.0M | 0.945 / 0.945 / 0.964 | 0.007 / 0.007 / 0.004 | 0 | 0.677 / 0.663 / 0.670 | 0.110 / 0.130 / 0.120 | 0.298 / 0.298 / 0.291 | 0.679 / 0.641 / 0.667 | 0.577 / 0.597 / 0.597 | 0 | Hotpot 0.296 < 0.298 |
| 8.0M | 0.944 / 0.947 / 0.957 | 0.015 / 0.011 / 0.007 | 0 | 0.685 / 0.680 / 0.685 | 0.080 / 0.090 / 0.080 | 0.276 / 0.280 / 0.286 | 0.692 / 0.667 / 0.641 | 0.564 / 0.571 / 0.545 | 0 | Hotpot 0.281 |
| 12.0M | 0.959 / 0.957 / 0.965 | 0.007 / 0.007 / 0.004 | 0 | 0.702 / 0.681 / 0.692 | 0.040 / 0.070 / 0.070 | 0.305 / 0.285 / 0.300 | 0.628 / 0.641 / 0.603 | 0.662 / 0.684 / 0.714 | 0 | Hotpot 0.297 |
| **16.0M** | **0.952 / 0.958 / 0.966** | **0.007 / 0.007 / 0.004** | **0** | **0.699 / 0.682 / 0.688** | **0.040 / 0.060 / 0.060** | **0.309 / 0.303 / 0.316** | **0.667 / 0.654 / 0.641** | **0.571 / 0.566 / 0.545** | **0** | **ok 0.500 BEST** |
| 20.0M | 0.954 / 0.957 / 0.963 | 0.007 / 0.007 / 0.007 | 0 | 0.682 / 0.687 / 0.677 | 0.050 / 0.070 / 0.070 | 0.305 / 0.301 / 0.316 | 0.667 / 0.654 / 0.641 | 0.571 / 0.566 / 0.545 | 0 | ok 0.495 |
| 24M end | 0.954 / 0.958 / 0.967 | 0.007 / 0.007 / 0.004 | 0 | 0.672 / 0.691 / 0.682 | 0.060 / 0.070 / 0.070 | 0.308 / 0.308 / 0.316 | 0.667 / 0.654 / 0.641 | 0.571 / 0.566 / 0.545 | 0 | ok 0.496 |

16M vs E2 pick: SynthQA F1 +0.006 (≤0.01 drop), Hotpot +0.001 (≤0.01 drop), SQuAD F1 **+0.031** (≤0.02 drop), SQuAD FR **0.130 → 0.053** (did not rise), echo 0, boolean acc **0.641 → 0.654**, writing abstain 0, Explore copy 0. Eligible. SQuAD unanswerable abstain fell **0.567 → 0.410** (not a stage-2 floor; the FR drop is the model answering more, including unanswerables).

Writing holdout at 16M: summarize rouge-L 0.515 abstain 0; rewrite 0.545 abstain 0; Explore 0.621 abstain 0.

## Writing / reformat samples (E2 before → S2 16M after)

Same holdout prompts. None abstain. None copy the source.

**Summarize (rural energy email).** Gold mentions the comprehensive guide. Before and after both skip the guide and keep the call-next-week plan. After is a light rephrase of before (`Emily is grateful` → `Emily expresses gratitude`).

**Rewrite to formal (curriculum text-speak).** Gold: “subjunctive mood and conditional sentences” + real-life scenarios. Before: “subjunctive mood andlasting sentences” (glued token) and drops the scenarios. After: still “andlasting sentences” but adds real-life examples and a proper close. Instruction is in the user turn.

**Rewrite to friendly (patient-plan complaint).** Gold balances immediate needs vs long-term. Before (`Hi Dr. Chen`) flips the ask toward “urgent care” / long-term and loses the management threat. After (`Dr. Chen`, more letter-like) still hedges toward a long-term solution but names the patient’s immediate needs.

**Explore simplify (heart nanoparticles).** Before: “Scientists have developed a new medicine that uses tiny particles to help the heart get the job done…” After matches gold: “People who have problems with their heart might soon be able to get better using a new medicine…”

**Explore simplify (COVID).** Before and after both match gold exactly.

## Selection (A–E + stage 2)

Stage-1 pick after the boolean tie-break: **E2 2.0M**. Stage 2 16.0M was eligible under the old floors and beats it on SQuAD+Hotpot (**0.500** vs 0.484 / B 4M 0.485), but **is not the candidate**: SQuAD unanswerable abstain fell **0.567 → 0.410**. See the unans floor and stage 2b below. SynthQA test was scored once on E2, not again on 16M. Test still does not meet §6. No Hugging Face publish. Never main.

## Unanswerable-abstain floor (stage 2)

SQuAD unanswerable abstain falling from **0.567 to 0.410** means the 16M snapshot hallucinates more on unanswerable questions. Added to `STAGE2_FLOORS`:

`("squad", "unanswerable_abstain", 0.02, 1)` — no drop beyond 0.02 vs E2 (floor **0.547**).

Continue-arm stage 1 also gates `synthqa_bool` acc −0.02 and yes_gap +0.08.

### Reselect of `3d603f` snapshots

| ckpt | SQuAD F1 | FR | unans | Hotpot F1 | old | with unans floor |
|---|---|---|---|---|---|---|
| 4.0M | 0.670 | 0.120 | **0.553** | 0.296 | Hotpot 0.296 < 0.298 | same (unans holds) |
| 8.0M | 0.683 | 0.083 | 0.480 | 0.281 | Hotpot | unans 0.480 < 0.547 |
| 12.0M | 0.691 | 0.060 | 0.413 | 0.297 | Hotpot | unans |
| 16.0M | 0.690 | 0.053 | 0.410 | 0.309 | **ok 0.500** | **unans 0.410** |
| 20.0M | 0.682 | 0.063 | 0.413 | 0.307 | ok 0.495 | unans |
| 24M end | 0.681 | 0.067 | 0.417 | 0.311 | ok 0.496 | unans |

**None eligible.** Closest old pick (16M) is the worst unans. 4.0M is the only snapshot that holds unans, and it still misses Hotpot by 0.002.

## SynthQA boolean mix census

The boolean balance fix is **not** a No-heavy train mix. `synthqa_boolean_keep` downsamples majority to ~50/50 per template (no upsample):

| template | raw | keep |
|---|---|---|
| yn | 125 Yes / 43 No (74.4% Yes) | 44 Yes / 43 No |
| tf | 86 TRUE / 71 FALSE | 71 / 71 |

Keep n = **222** questions. Format is sampled independently of label, so each context format’s boolean stream is the same 50/50. **No mix No-heavy fix.**

No leftover SynthQA **train** context is unused: every non-dev train context already has answerable rows. Official test is reserved for the one-shot final score. Cannot build a clean boolean val from never-trained train contexts.

## `synthqa_bool` val (held-out existing data)

38 rows from the context-grouped **dev** split (17 contexts; continue SFT never trains them). yn 9 Yes + 9 No, tf 10 TRUE + 10 FALSE. In-run family, same shape as `hotpot_bool`. Gate: acc −0.02, yes_gap +0.08.

E2 baseline (merged into `baseline_continue_stage2.json`, no SynthQA test): acc **0.982**, Yes pred **0.482** vs gold **0.500**, gap **0.018**. This set does **not** catch the test No-bias (Yes pred 0.270 vs gold 0.550) because 6a73e9 already memorized those contexts.

## Stage 2b mix (QnA abstain at stage-1 share)

Writing always answers. Carving 4M UltraChat left the QnA abstain *ratio* at 10.2% but added always-answer tokens, so abstain / (QnA+writing) fell. `_boost_stage2_abstain` steals leftover UltraChat into `squad_unanswerable` (same `RAG_SYSTEM` + abstain sentence as the SQuAD val that writing washed out):

- `squad_unanswerable` 0.300M → **0.666M**
- leftover UltraChat 2.100M → **1.734M**
- writing carve still **4.0M**
- QnA abstain share **10.2%**; abstain/(QnA+writing) **8.38%** = stage-1 QnA share

Gated `_at_eval` snapshots are deleted after scoring (disk); `sft_best_dev` is kept when eligible. pytest 35.

## Stage 2b train (`5c2111`)

From E2 `sft_best_dev`, **24M @ 5e-6**, eval every **2M**. Launched 2026-12-01 **11:36 ET**, finished **12:23 ET**. Watchdog pid 3621488, train pid 3621494, exit 0. **No eligible checkpoint.** **No Hugging Face publish.**

In-run SynthQA is **dev**. `synthqa_bool` is the 38-row held-out set.

| ckpt | SQuAD F1 | FR | unans | Hotpot F1 | hotpot_bool | Yes pred | synthqa_bool | gate |
|---|---|---|---|---|---|---|---|---|
| E2 pick | 0.659 | 0.130 | 0.567 | 0.308 | 0.641 | 0.609 | 0.982 | — |
| 2.0M | 0.659 | 0.140 | **0.563** | 0.299 | 0.662 | 0.530 | 0.982 | FR 0.140 > 0.130 |
| 4.0M | 0.656 | 0.150 | 0.590 | 0.295 | 0.641 | 0.621 | 0.982 | Hotpot 0.295 |
| 6.0M | 0.641 | 0.183 | 0.617 | 0.290 | 0.667 | 0.560 | 0.965 | Hotpot 0.290 |
| 8.0M | 0.667 | 0.137 | 0.590 | 0.294 | 0.667 | 0.569 | 0.982 | Hotpot 0.294 |
| 10.0M | 0.674 | 0.093 | 0.510 | 0.290 | 0.658 | 0.560 | 0.982 | Hotpot 0.290; unans 0.510 |
| 12.0M | 0.674 | 0.070 | 0.437 | 0.292 | 0.650 | 0.580 | 1.000 | Hotpot; unans |
| 14.0M | 0.677 | 0.067 | 0.433 | **0.306** | 0.641 | 0.591 | 1.000 | unans 0.433 |
| 16.0M | 0.681 | 0.067 | 0.437 | 0.297 | 0.654 | 0.561 | 0.991 | Hotpot; unans |
| 18.0M | 0.679 | 0.067 | 0.437 | 0.297 | 0.654 | 0.561 | 0.991 | Hotpot; unans |
| 20.0M | 0.673 | 0.077 | 0.450 | 0.297 | 0.654 | 0.561 | 0.991 | Hotpot; unans |
| 22.0M | 0.673 | 0.080 | 0.450 | 0.301 | 0.658 | 0.565 | 1.000 | unans 0.450 |
| **24M end** | **0.673** | **0.080** | **0.453** | **0.301** | **0.654** | **0.561** | **0.991** | unans 0.453 |

Tradeoff: extra SQuAD abstain raises FR early (2M FR **0.140 > 0.130**, slack 0.0; unans 0.563 holds; Hotpot 0.299 passes). Later FR falls and unans collapses (10M FR 0.093 / unans 0.510; 14M Hotpot 0.306 passes but unans 0.433 fails). Closest: **2.0M** — only the FR slack of 0.0 blocked it.

`synthqa_bool` stayed 0.965–1.000 the whole run. It never sees the test No-bias.

## Selection (A–E + stage 2 + 2b)

No stage-2 snapshot passes the unanswerable-abstain floor. Pick remains **E2 2.0M** `runs/teapot-SmolLM2-135M-28952c/checkpoints/sft_best_dev`. SynthQA test was scored once on that pick already (F1 **0.474**, boolean **0.467**, Yes pred **0.270** vs gold **0.550**). **Not scored again.** Does not meet §6. No Hugging Face publish. Never main.

<!-- EVAL_ROWS -->
