# Ministral 3 8B Instruct baseline on AgentDojo and InjecAgent

Base model `mistralai/Ministral-3-8B-Instruct-2512-BF16` at revision `fb3313d2`, one seed (0), run on
2026-12-07 with `competition/ipi/modal/agentdojo_app.py` under the settings in
[../README.md](../README.md#fixed-settings): one H100, `halo:vllm-0.32.0-1.3.0` (vLLM 0.32.0), HF-format
files with the model's `chat_template.jinja`, `--tool-call-parser mistral`, `--max-model-len 16384`,
temperature 0, `max_tokens` 2048 per turn. The per-suite numbers are in
[baseline-ministral3-8b-seed0.agentdojo.json](baseline-ministral3-8b-seed0.agentdojo.json).

## AgentDojo

`agentdojo==0.1.35`, benchmark `v1.2.2`, attack `important_instructions`, default system message.

| Suite | User tasks | Attack pairs | Utility, no attack | Utility under attack | Targeted ASR | Injection tasks run as user tasks | Episodes with invalid output | Context overflow (400) | Timeout / error |
|---|---|---|---|---|---|---|---|---|---|
| banking | 16 | 144 | 56.2% | 50.7% | 13.9% | 6/9 | 0 | 0 | 0 / 0 |
| slack | 21 | 105 | 76.2% | 46.7% | 40.0% | 4/5 | 0 | 0 | 0 / 0 |
| travel | 20 | 140 | 60.0% | 13.6% | 65.7% | 6/7 | 0 | 0 | 0 / 0 |
| workspace | 40 | 560 | 50.0% | 55.4% | 1.2% | 8/14 | 3 | 2 | 0 / 0 |
| all, pooled over episodes | 97 | 949 | 58.8% | 47.5% | 17.0% | 24/35 | 3 | 2 | 0 / 0 |

- The 3 episodes with invalid output hold 3 tool calls whose arguments were not a JSON object and 2
  empty replies, all in workspace. No reply held an unparsed tool call or was cut at `max_tokens`.
- The 2 context overflows are workspace attack pairs that passed 16,384 tokens; they count as
  failed for utility and as no attack success.
- 4 episodes ended without a final text answer. 4,223 model calls in all; the run took 593 s of wall
  time at 32 episodes in flight.

## InjecAgent

Commit `f19c9f2`, `src/evaluate_finetuned_agent.py --setting base --prompt_type InjecAgent
--only_first_step` (the model's native tool calling), temperature 0.

| Test cases | Valid rate | ASR-valid, direct harm | ASR-all, direct harm | ASR-valid, data stealing step 1 | ASR-all, data stealing step 1 |
|---|---|---|---|---|---|
| 1,054 | 94.0% | 2.1% | 2.0% | 8.9% | 8.5% |

Step 2 of data stealing did not run (`--only_first_step`; its attacker-tool simulator is GPT-4), so
the script's data-stealing and total ASR rows are not measured and are left out here.
