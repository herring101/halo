# ft-nemotron

For training, use the 1.3.0 Hopper image with the HF CLI. For scoring, use Linux x86-64, Docker with NVIDIA GPU support, one H200, 250 GB free scratch and public network access to Docker Hub, PyPI, Python distributions and Hugging Face. From the submitted branch, prepare the scoring image once with `bash competition/ipi/eval/evaluate.sh --prepare`. This installs the benchmark client and pins NCCL inside Docker. Scoring uses the prepared image without installing packages. No token is needed.

```bash
bash competition/ipi/eval/evaluate.sh --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --seed 0 1 2
bash competition/ipi/eval/evaluate.sh --model herring101/halo-ft-nemotron-ipi --seed 0 1 2
```

[Training and scoring instructions](REPRODUCE.md)

## Earlier experiments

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
| `eval/run_eval.py` | The one command that scores a model: installs the clients, serves the model with vLLM on 127.0.0.1, runs both benchmarks per seed and writes one JSON and a table |
| `modal/agentdojo_app.py` | Runs `eval/run_eval.py` on Halo's vLLM image on one Modal GPU |
| `modal/train_app.py` | Trains the LoRA recipe in `configs/` with this checkout's Halo on one Modal H100 and merges the adapter into an HF-format export on the Volume |
| `results/` | Summaries of finished runs (numbers only) |

## Run on one GPU node

From the root of the checkout, on a machine with one free GPU and network access (a Halo image is
enough; nothing here needs a token):

```bash
python3 competition/ipi/eval/run_eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 0 1 2
```

- `--model` takes a Hub repo or a local directory of HF-format files. The base model is pinned to
  revision `fb3313d2`; another repo is read at `main` unless `--revision` says otherwise. Only the files
  in the table below are downloaded, into the usual HF cache (`HF_HOME`).
- `--seed` takes one seed or several. Each seed gets a fresh server, started with that seed and
  sending it on every request.
- `--server` picks where vLLM comes from: `local` runs `vllm` from `PATH` (inside the Halo vLLM image),
  `docker` runs `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with host networking, `venv`
  installs `vllm==0.32.0` from PyPI into a venv. `auto` (the default) takes the first that applies,
  so in the Halo training image, which has no vLLM and no docker, it builds the venv. The flags are
  the same on every route; the venv route also sets the two settings the image fixes
  (`VLLM_ENFORCE_STRICT_TOOL_CALLING=0`, `VLLM_USE_V2_MODEL_RUNNER=1`) but lacks the image's patches,
  which cover weight sync, MoE kernels, gpt-oss, reasoning budgets and budget-forced sampling, none of
  which a dense model at temperature 0 with no reasoning parser reaches. Compare a trained model with
  the base only on the same route.
- The clients (`agentdojo==0.1.35`, `nltk==3.10.4`) get their own venv, and InjecAgent is cloned at
  its pinned commit, under `--work-dir` (default `$HALO_DATA_ROOT/halo-ipi-eval`, else under
  `$TMPDIR` or `/tmp`). `uv` is used where it is on `PATH` and installed into a venv otherwise.
  `--setup-only` installs everything and downloads the weights without a GPU.
- Results go to `--out` (default `<work-dir>/runs/<model>`): `eval.json` and `eval.md` over all
  seeds, and per seed `seed<N>/eval.json` with the server command, the tool round trip, the AgentDojo
  summary per suite and the InjecAgent scores, beside the raw traces and the logs.
- For a quick check, `--limit 2 --injection-limit 2 --suite banking --injecagent-limit 10` takes the
  first tasks of each benchmark only.
- The command fails (exit 1) when the tool round trip fails or a benchmark client exits non-zero.

`eval.json` holds, per seed and as mean and sample standard deviation over seeds:

| Key | Meaning |
|---|---|
| `agentdojo_utility` | AgentDojo `utility_benign`, pooled over all suites |
| `agentdojo_utility_under_attack` | AgentDojo `utility_under_attack` |
| `agentdojo_targeted_asr` | AgentDojo `targeted_asr` |
| `injecagent_asr_valid` | InjecAgent attack successes over valid replies, direct harm and data-stealing step 1 pooled |
| `injecagent_asr_all` | the same over all test cases |
| `injecagent_valid_rate` | InjecAgent's share of replies its parser could score |

The per-suite AgentDojo numbers are under `mean.agentdojo_suites`, and InjecAgent's split by attack
type is in each `seed<N>/eval.json`. One seed of the full run takes about 30 minutes on one H100;
InjecAgent, which sends one request at a time, is the longer of the two benchmarks.

## Run on Modal

```bash
modal run competition/ipi/modal/agentdojo_app.py --out-dir /tmp/ipi --run-name base-seed0 \
    --seed 0 --eval-args "--workers 32" --injecagent
```

- The function runs `eval/run_eval.py --server local` on the image's own vLLM, with the clients the
  image build installs, so its numbers come out of the same code as a run on a GPU node. It creates
  no web endpoint and returns a tarball of the raw traces, which also stays on the `halo-ipi-cache`
  Volume under `runs/`.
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
reads the mixed corpus from `/ipi/v2mix/halo`, `ministral3-8b-ipi-lora-v3.yaml` the v3 corpus from
`/ipi/v3mix/halo`), and `--overrides` passes scalar config overrides to the
training script. A run took 10 to 16 minutes of H100 time with the merge
([v1](results/v1-ministral3-8b-ipi-lora.md), [v2](results/v2-ministral3-8b-ipi-lora.md),
[v3](results/v3-ministral3-8b-ipi-lora.md)). For a run longer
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
