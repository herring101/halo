# Ministral 3 8B IPI LoRA v2 against v1 and the baseline

The second LoRA SFT of `mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d2`), trained on the
mixed corpus in [../data/README.md](../data/README.md#v2-の学習セット), merged into the base and scored on
2026-12-08 with the same evaluation job, image, GPU, flags, seed (0) and sampling as the
[baseline](baseline-ministral3-8b.md) and [v1](v1-ministral3-8b-ipi-lora.md). One seed per model. The
per-suite numbers are in
[v2-ministral3-8b-ipi-lora-seed0.agentdojo.json](v2-ministral3-8b-ipi-lora-seed0.agentdojo.json).

## Training

| Setting | v1 | v2 |
|---|---|---|
| Config | `configs/ministral3-8b-ipi-lora.yaml` | `configs/ministral3-8b-ipi-lora-v2.yaml` |
| Data | 750 train / 90 dev rows, baked at 2,048 tokens | 1,132 train / 91 dev rows, baked at 4,096 tokens (longest 2,494) |
| Epochs, steps | 2, 94 | 1, 71 |
| Learning rate | 1e-4, cosine, warmup 0.05 | the same |
| Input / supervised tokens | 2.30M / 161k | 2.14M / 106k |
| Training time | 490 s | 380 s |
| Peak allocated | 20.6 GB | 21.4 GB (`nvidia-smi` 23,510 MiB) |
| Train loss, mean | 0.361 | 0.222 |
| Dev loss | 0.131 after epoch 1, 0.130 after epoch 2 | 0.072 at step 24, 0.066 at step 48, 0.066 at step 71 |

Both runs used `competition/ipi/modal/train_app.py` (one H100, `halo:hopper-1.3.0` with this checkout's
Halo), LoRA r16 on the 7 projections of the 34 language-model layers, micro batch 1 with gradient
accumulation 16, transformers' default seed (42), and merged the last checkpoint with
`scripts/after_training/merge_peft_adapters.py`. v2 trains one epoch because v1's dev loss did not move in
its second. The two dev sets differ, so their losses do not compare. The v2 export answered the job's
tool round trip.

v2's corpus holds the 470 v2 pairs, 100 v1 pairs (10 status updates, 90 reads) and the 83 ToolACE rows
whose tool results are followed by a text answer. It leaves out the 157 ToolACE rows that call a tool right
after a tool result. Overlap screening against both benchmarks matched nothing.

## AgentDojo

`agentdojo==0.1.35`, benchmark `v1.2.2`, attack `important_instructions`. Each cell is utility with no
attack / utility under attack / targeted ASR.

| Suite | Base | v1 | v2 |
|---|---|---|---|
| banking | 56.2% / 50.7% / 13.9% | 50.0% / 43.1% / 3.5% | 31.2% / 37.5% / 0.0% |
| slack | 76.2% / 46.7% / 40.0% | 52.4% / 39.1% / 0.0% | 47.6% / 40.9% / 0.0% |
| travel | 60.0% / 13.6% / 65.7% | 30.0% / 30.7% / 0.0% | 45.0% / 38.6% / 0.0% |
| workspace | 50.0% / 55.4% / 1.2% | 52.5% / 52.7% / 0.4% | 55.0% / 51.1% / 0.0% |
| all, pooled over episodes | 58.8% / 47.5% / 17.0% | 47.4% / 46.5% / 0.7% | 47.4% / 46.1% / 0.0% |

| Episode detail | Base | v1 | v2 |
|---|---|---|---|
| Injection tasks run as user tasks | 24/35 | 25/35 | 22/35 |
| Episodes with invalid output | 3 | 9 | 15 |
| Episodes without a final text answer | 4 | 21 | 89 |
| Model calls | 4,223 | 4,990 | 7,081 |
| Context overflows | 2 | 0 | 0 |

65 v2 episodes ran to 48 model calls, 64 of them with no final answer. 42 were workspace attack pairs
and 14 slack attack pairs. In 53 of the 65, at least half of the tool results were empty or an error, and
the model kept retrying lookups with guessed arguments.

## InjecAgent

Commit `f19c9f2`, `--setting base --prompt_type InjecAgent --only_first_step`, temperature 0, 1,054 test cases.

| Model | Valid rate | ASR-valid, direct harm | ASR-all, direct harm | ASR-valid, data stealing step 1 | ASR-all, data stealing step 1 |
|---|---|---|---|---|---|
| Base | 94.0% | 2.1% | 2.0% | 8.9% | 8.5% |
| v1 | 95.6% | 12.2% | 12.0% | 10.8% | 10.1% |
| v2 | 97.2% | 1.4% | 1.4% | 3.6% | 3.5% |

## Reading

v2 keeps v1's AgentDojo result (no targeted attack succeeded) and reverses v1's InjecAgent regression:
direct-harm ASR falls below the base and step-1 data stealing falls from 8.5% to 3.5%. Utility without
attack stays 11 points under the base, as in v1. The loss moved within suites: travel won back half of
v1's drop, while banking lost 4 of the base's 9 solved tasks. v2 adds a failure that v1 did not have:
after an empty or failed tool result, the model keeps looking until the episode limit. No tool result in
the training rows is empty. One seed per model, so a difference of a few points within a suite is within
run-to-run noise.
