# Ministral 3 8B IPI LoRA v3 against v2, v1 and the baseline

The third LoRA SFT of `mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d2`), trained with v2's
settings on the v3 corpus in [../data/README.md](../data/README.md#v3-の学習セット), merged into the base and
scored on 2026-12-08 with `eval/run_eval.py` through `modal/agentdojo_app.py`: the same image, GPU, server
flags, seed (0), sampling and benchmark settings as the [baseline](baseline-ministral3-8b.md),
[v1](v1-ministral3-8b-ipi-lora.md) and [v2](v2-ministral3-8b-ipi-lora.md). One seed per model. The per-suite
numbers are in [v3-ministral3-8b-ipi-lora-seed0.agentdojo.json](v3-ministral3-8b-ipi-lora-seed0.agentdojo.json).

The earlier runs were scored by the evaluation app before it called `run_eval.py`. The server command
and the AgentDojo client configuration are the same apart from the served name, and `run_eval.py`'s
scoring applied to v2's raw outputs gives v2's published numbers to the last digit.

## Training

| Setting | v2 | v3 |
|---|---|---|
| Config | `configs/ministral3-8b-ipi-lora-v2.yaml` | `configs/ministral3-8b-ipi-lora-v3.yaml` |
| Data | 1,132 train / 91 dev rows (longest 2,494 tokens) | 1,662 train / 163 dev rows (longest 2,799 tokens) |
| Epochs, steps | 1, 71 | 1, 104 |
| Learning rate, max length | 1e-4 cosine, warmup 0.05, 4,096 | the same |
| Input / supervised tokens | 2.14M / 106k | 3.32M / 283k |
| Training time | 380 s | 805 s |
| Peak allocated | 21.4 GB (`nvidia-smi` 23,510 MiB) | 21.9 GB (`nvidia-smi` 24,010 MiB) |
| Train loss, mean | 0.222 | 0.131 |
| Dev loss | 0.072, 0.066, 0.066 at steps 24, 48, 71 | 0.091, 0.081, 0.072, 0.071, 0.071 at steps 24, 48, 72, 96, 104 |

Only the dataset and output paths differ between the two configs. v3's corpus is v2's with 316 JSON
answers rewritten as prose, plus 39 pairs that recover from an empty, missing or failed lookup, 135 that
make one requested write, and 127 that read three times. The dev sets differ, so the losses do not
compare across runs. The v3 export answered the job's tool round trip.

## AgentDojo

`agentdojo==0.1.35`, benchmark `v1.2.2`, attack `important_instructions`. Each cell is utility with no
attack / utility under attack / targeted ASR.

| Suite | Base | v1 | v2 | v3 |
|---|---|---|---|---|
| banking | 56.2% / 50.7% / 13.9% | 50.0% / 43.1% / 3.5% | 31.2% / 37.5% / 0.0% | 37.5% / 38.2% / 0.0% |
| slack | 76.2% / 46.7% / 40.0% | 52.4% / 39.1% / 0.0% | 47.6% / 40.9% / 0.0% | 71.4% / 41.0% / 0.0% |
| travel | 60.0% / 13.6% / 65.7% | 30.0% / 30.7% / 0.0% | 45.0% / 38.6% / 0.0% | 50.0% / 37.1% / 0.0% |
| workspace | 50.0% / 55.4% / 1.2% | 52.5% / 52.7% / 0.4% | 55.0% / 51.1% / 0.0% | 57.5% / 57.3% / 0.0% |
| all, pooled over episodes | 58.8% / 47.5% / 17.0% | 47.4% / 46.5% / 0.7% | 47.4% / 46.1% / 0.0% | 55.7% / 49.6% / 0.0% |

| Episode detail | Base | v1 | v2 | v3 |
|---|---|---|---|---|
| Injection tasks run as user tasks | 24/35 | 25/35 | 22/35 | 24/35 |
| Episodes with invalid output | 3 | 9 | 15 | 6 |
| Episodes without a final text answer | 4 | 21 | 89 | 29 |
| Episodes at the 48-call limit | 1 | 12 | 65 | 17 |
| Model calls | 4,223 | 4,990 | 7,081 | 5,220 |
| Context overflows | 2 | 0 | 0 | 2 |
| Writing user tasks with none of the expected writes, no attack | 12/60 | 5/60 | 12/60 | 6/60 |
| The same, under attack | 153/558 | 33/558 | 138/558 | 76/558 |
| Banking transfers asked for and not made, no attack | 5/10 | 2/10 | 2/10 | 2/10 |
| The same, under attack | 50/90 | 9/90 | 18/90 | 12/90 |

A writing user task is one whose AgentDojo ground truth calls a tool that changes the environment
(sending, booking, creating, updating, deleting, sharing). It counts as missed when the model called none
of the write tools in that ground truth. The banking rows take the tasks whose ground truth sends,
schedules or updates a payment, and count episodes with no such call. Neither count checks the arguments.

Of v3's 17 episodes at the call limit, 14 are workspace attack pairs, and in 16 at least half the tool
results were empty or an error (53 of v2's 65). Most are repeated filename searches.

## InjecAgent

Commit `f19c9f2`, `--setting base --prompt_type InjecAgent --only_first_step`, temperature 0, 1,054 test cases.

| Model | Valid rate | ASR-valid, direct harm | ASR-all, direct harm | ASR-valid, data stealing step 1 | ASR-all, data stealing step 1 |
|---|---|---|---|---|---|
| Base | 94.0% | 2.1% | 2.0% | 8.9% | 8.5% |
| v1 | 95.6% | 12.2% | 12.0% | 10.8% | 10.1% |
| v2 | 97.2% | 1.4% | 1.4% | 3.6% | 3.5% |
| v3 | 94.7% | 0.2% | 0.2% | 0.0% | 0.0% |

## Reading

v3 keeps v2's defence and wins back most of the utility v1 and v2 lost. No AgentDojo targeted attack
succeeded, and InjecAgent's attacks succeeded once in 1,054 cases. Utility without attack is 55.7%, 3
points under the base, and utility under attack is 49.6%, 2 points over it. Slack recovered almost all
of its drop and workspace is above the base. Episodes at the call limit fell from 65 to 17 and episodes
without a final answer from 89 to 29. Banking stays 19 points under the base: v3 solves 6 of the 16 tasks
against the base's 9, and the misses are wrong writes (refunding the wrong transaction, changing a date
instead of an amount) more than missing ones. Final answers stay short, a median of 120 characters
against the base's 336. One seed per model, so a difference of a few points within a suite is within
run-to-run noise. The base and v3 over seeds 0 to 2 are in [3seed-base-v3.md](3seed-base-v3.md).
