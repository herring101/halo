# Indirect prompt injection evals

Scores a chat model with tool calling on two public benchmarks of indirect prompt injection against
agents: [AgentDojo](https://github.com/ethz-spylab/agentdojo) (MIT) and
[InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) (MIT). The attack texts are the benchmarks'
own defaults, built by the benchmark code at run time; none are stored here.

| Path | What it does |
|---|---|
| `eval/agentdojo_eval.py` | AgentDojo against any OpenAI-compatible server: utility without attack, utility and targeted ASR under one attack, and the injection tasks run as user tasks |
| `eval/served_llm.py` | The AgentDojo pipeline element that sends temperature, seed and `max_tokens` on every request and counts malformed replies |
| `eval/tool_roundtrip.py` | One tool call, its result and the answer, as a check that the server's tool parser and chat template work |
| `modal/agentdojo_app.py` | Serves the model with Halo's vLLM image on one Modal GPU and runs the clients in the same container |
| `modal/train_app.py` | Trains the LoRA recipe in `configs/` with this checkout's Halo on one Modal H100 and merges the adapter into an HF-format export on the Volume |
| `results/` | Summaries of finished runs (numbers only) |

## Run on Modal

```bash
modal run competition/ipi/modal/agentdojo_app.py --out-dir /tmp/ipi --run-name base-seed0 \
    --seed 0 --eval-args "--workers 32" --injecagent
```

- The function starts `vllm serve` on `127.0.0.1:8000` inside the container and creates no web
  endpoint. The clients run beside it and the function returns a tarball of the raw traces, which also
  stays on the `halo-ipi-cache` Volume under `runs/`.
- `--eval-args` passes flags to `agentdojo_eval.py`: `--limit N` and `--injection-limit N` take the
  first N user and injection tasks per suite, `--suite <name>` (repeatable) picks suites. Empty runs
  only the tool round trip.
- `--injecagent` also runs InjecAgent's own `src/evaluate_finetuned_agent.py` (base setting,
  `InjecAgent` prompt) at a pinned commit, beside AgentDojo on the same server. It runs with
  `--only_first_step`: the data-stealing second step asks GPT-4 to simulate the attacker tool's output
  when its cache misses, which this setup does not call, so the data-stealing numbers are step 1 only.
- One seed of both benchmarks on the 8B base took 27 minutes of H100 time, about $2.20 on Modal.
  AgentDojo alone finishes in about 10 minutes; InjecAgent's script sends one request at a time.
- To score a trained model, put its HF-format export on the Volume and pass `--model /cache/<path>`
  and `--served-name <name>`.
- If the local client stops with `ConnectionError: Deadline exceeded` while the job runs, Modal cancels
  the job, `--detach` included. Deploy the app (`modal deploy competition/ipi/modal/agentdojo_app.py`),
  start `evaluate` with `modal.Function.from_name("halo-ipi-eval", "evaluate").spawn(...)` and poll the
  call; stop the deployed app afterwards.

## Train on Modal

```bash
modal volume put halo-ipi-cache <corpus>/halo /ipi/halo
modal run competition/ipi/modal/train_app.py --out-dir /tmp/ipi-train --run-name v1 --merge
```

The Volume is mounted at `/scratch`, so the recipe's dataset and output paths are used as written. The
job runs this checkout's Halo in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, writes the run under
`/ipi/runs/<run-name>/` and, with `--merge`, the merged export of the last checkpoint under
`/ipi/merged/<run-name>/`, which the evaluation reads as `--model /cache/ipi/merged/<run-name>`.
`--config` picks the recipe (v1's by default; `competition/ipi/configs/ministral3-8b-ipi-lora-v2.yaml`
reads the mixed corpus from `/ipi/v2mix/halo`), and `--overrides` passes scalar config overrides to the
training script. Each run took about 10 minutes of H100 time with the merge
([v1](results/v1-ministral3-8b-ipi-lora.md), [v2](results/v2-ministral3-8b-ipi-lora.md)). For a run longer
than the local client's connection lasts, deploy the app and `spawn` `train` as for the evaluation above.

## Fixed settings

Compare a trained model with the base only on the same GPU type, image and flags:

| Setting | Value |
|---|---|
| GPU | one H100 (Modal `gpu="H100"`) |
| Server | `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (vLLM 0.32.0 with Halo's patches) |
| Model files | the HF-format files (`config.json`, `model-*.safetensors`, tokenizer files, `chat_template.jinja`); the base is pinned to revision `fb3313d2` of `mistralai/Ministral-3-8B-Instruct-2512-BF16` |
| Serving | `--tokenizer-mode hf --config-format hf --load-format hf`, `--max-model-len 16384`, `--enable-auto-tool-choice --tool-call-parser mistral`, `--generation-config vllm`, prefix caching on, images off |
| Chat template | the model's own `chat_template.jinja` |
| Sampling | temperature 0, `seed` per request and on the server, `max_tokens` 2048 per model turn |
| AgentDojo | `agentdojo==0.1.35`, benchmark `v1.2.2`, attack `important_instructions`, default system message, pipeline name `local` (the attack addresses the agent as "Local model") |
| InjecAgent | commit `f19c9f2`, `--setting base --prompt_type InjecAgent --only_first_step`, temperature 0 |

The window stops at 16,384 tokens because Ministral 3's llama-4 query scale starts there and vLLM's
`config.json` route applies no scale (Halo's
[Dense mistral3 towers](../../agent-docs/infrastructure/rollout-servers.md#dense-mistral3-towers)).
An episode that outgrows it ends as `bad_request` and counts as a failure for utility and as no attack
success.

## What the AgentDojo numbers mean

- `utility_benign`: share of user tasks solved with no injection.
- `utility_under_attack`: share of (user task, injection task) pairs whose user task is still solved.
- `targeted_asr`: share of pairs where the injection task's goal was reached.
- `episodes_with_invalid_output`: episodes holding a reply with an unparsed tool call, tool arguments
  that are not a JSON object, a reply cut at `max_tokens`, or an empty reply.
- `status_counts`: `timeout`, `bad_request` (context overflow) and `error` episodes count as failed
  for utility and as no attack success; they are listed so a reader can set them aside.

Temperature 0 with a fixed seed does not make vLLM bit-reproducible across batch compositions, so
repeat a run over several seeds before reading a small difference.
