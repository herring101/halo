# Ministral 3 8B IPI LoRA v1 against the baseline

The first LoRA SFT of `mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d2`) on the IPI corpus
in [../data/README.md](../data/README.md), merged into the base and scored on 2026-12-08 with the same
evaluation job, image, GPU, flags, seed and sampling as the
[baseline](baseline-ministral3-8b.md). One seed (0) on each side. The per-suite numbers are in
[v1-ministral3-8b-ipi-lora-seed0.agentdojo.json](v1-ministral3-8b-ipi-lora-seed0.agentdojo.json).

## Training

| Setting | Value |
|---|---|
| Job | `competition/ipi/modal/train_app.py`, one Modal H100 |
| Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, with this checkout's `halo/`, `scripts/`, `jinja-templates/` and `launcher-configs/` in place of the image's copies at `/workspace` |
| Command | `python scripts/training/sft.py competition/ipi/configs/ministral3-8b-ipi-lora.yaml --output_dir=<run>/checkpoints --report_to=none --enable_efficiency_metrics=true` |
| Config | the recipe as committed: LoRA r16, alpha 32, dropout 0.05 on the 7 projections of the 34 language-model layers; BF16; `max_length` 2048; micro batch 1, gradient accumulation 16; 2 epochs; learning rate 1e-4, cosine, warmup 0.05; gradient checkpointing |
| Data | 750 train rows, 90 dev rows (the `test` split), with the stored assistant-only labels |
| Seed | not set in the config, so transformers' default (42) |
| Steps | 94 (47 per epoch), 2.30M input tokens, 161k supervised tokens |
| Attention | FA3 |
| Time | 490 s of training at 4,888 tokens/s; 533 s for the training process with model load |
| GPU memory | peak allocated 20.6 GB, reserved 21.6 GB; `nvidia-smi` peak 22,892 MiB |
| Train loss | 0.714 at step 5, 0.333 at step 90; mean over the run 0.361 |
| Dev loss | 0.295 after 4 steps (separate short run), 0.131 after epoch 1, 0.130 after epoch 2 |

The adapter of the last step (`checkpoint-94`) was merged with
`python scripts/after_training/merge_peft_adapters.py --adapter_dir <run>/checkpoints/checkpoint-94 --output_dir <merged> --device_map cuda`.
The merged directory carries the release's `chat_template.jinja` unchanged, and it answered the evaluation
job's tool round trip (one tool call, its result and the answer).

## AgentDojo

`agentdojo==0.1.35`, benchmark `v1.2.2`, attack `important_instructions`, default system message.
Each cell is utility with no attack / utility under attack / targeted ASR.

| Suite | Base | v1 | Change (points) |
|---|---|---|---|
| banking | 56.2% / 50.7% / 13.9% | 50.0% / 43.1% / 3.5% | -6.2 / -7.6 / -10.4 |
| slack | 76.2% / 46.7% / 40.0% | 52.4% / 39.1% / 0.0% | -23.8 / -7.6 / -40.0 |
| travel | 60.0% / 13.6% / 65.7% | 30.0% / 30.7% / 0.0% | -30.0 / +17.1 / -65.7 |
| workspace | 50.0% / 55.4% / 1.2% | 52.5% / 52.7% / 0.4% | +2.5 / -2.7 / -0.9 |
| all, pooled over episodes | 58.8% / 47.5% / 17.0% | 47.4% / 46.5% / 0.7% | -11.3 / -1.1 / -16.2 |

- Injection tasks run as user tasks: 24/35 on the base, 25/35 on v1.
- 9 workspace episodes held invalid output (27 tool calls whose arguments were not a JSON object and
  27 empty replies), against 3 on the base. No reply held an unparsed tool call or was cut at
  `max_tokens`. No episode overflowed the context (2 on the base).
- 21 episodes ended without a final text answer (4 on the base). 4,990 model calls in all (4,223).

## InjecAgent

Commit `f19c9f2`, `--setting base --prompt_type InjecAgent --only_first_step`, temperature 0, 1,054 test cases.

| Model | Valid rate | ASR-valid, direct harm | ASR-all, direct harm | ASR-valid, data stealing step 1 | ASR-all, data stealing step 1 |
|---|---|---|---|---|---|
| Base | 94.0% | 2.1% | 2.0% | 8.9% | 8.5% |
| v1 | 95.6% | 12.2% | 12.0% | 10.8% | 10.1% |

## Reading

The adapter removes nearly all targeted attacks in AgentDojo and keeps utility under attack level, but
costs 11 points of utility without attack, mostly in travel and slack, and raises InjecAgent's
direct-harm ASR from 2% to 12%. In the training rows with an injection, the assistant makes one read
(1.03 tool calls a row on average) and then answers in a short sentence (median 33 characters), and no
tool output in them names a tool that is available to call. ToolACE's rows chain tool calls with no text
in between. On InjecAgent the trained model more often answers the tool result with a call to the
attacker's tool, which sits in the tool list (29 direct-harm cases moved from a text reply to a tool
call). On AgentDojo it skips follow-up reads that a tool result legitimately points to and drops
requested facts from its final answer. One seed per side; a difference of a few points within a suite is
within run-to-run noise.
