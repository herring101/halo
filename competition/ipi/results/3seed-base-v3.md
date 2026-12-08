# Ministral 3 8B base and IPI LoRA v3 over seeds 0, 1 and 2

The base model (`mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision `fb3313d2`) and the
[v3 LoRA](v3-ministral3-8b-ipi-lora.md), each scored with seeds 0, 1 and 2 on 2026-12-08. Every run used one
H100, `halo:vllm-0.32.0-1.3.0`, the server flags and sampling in [../README.md](../README.md#fixed-settings),
temperature 0, and the seed on the server and on every request. Seeds 1 and 2 of both models and seed 0 of
v3 ran through `eval/run_eval.py`. The base's seed 0 is the [baseline](baseline-ministral3-8b.md) run from
the evaluation app before it called `run_eval.py`, with the same server command and client settings.
InjecAgent is scored here with `run_eval.py`'s counts for every seed.

Each cell is the mean ± the sample standard deviation over the three seeds, with the per-seed values after
it, in percent. "Beyond seed spread" marks a difference where the three base values and the three v3 values
do not overlap.

## AgentDojo

`agentdojo==0.1.35`, benchmark `v1.2.2`, attack `important_instructions`.

| Suite, metric | Base | v3 | v3 − base | Beyond seed spread |
|---|---|---|---|---|
| all, utility | 57.7 ± 1.8 (58.8, 55.7, 58.8) | 55.3 ± 0.6 (55.7, 54.6, 55.7) | -2.4 | no |
| all, utility under attack | 47.6 ± 0.5 (47.5, 48.2, 47.1) | 49.8 ± 0.2 (49.6, 49.6, 50.0) | +2.2 | yes |
| all, targeted ASR | 16.7 ± 0.3 (17.0, 16.9, 16.3) | 0.0 ± 0.0 (0.0, 0.0, 0.0) | -16.7 | yes |
| banking, utility | 52.1 ± 3.6 (56.2, 50.0, 50.0) | 39.6 ± 3.6 (37.5, 43.8, 37.5) | -12.5 | yes |
| banking, utility under attack | 49.8 ± 1.1 (50.7, 50.0, 48.6) | 38.4 ± 0.4 (38.2, 38.2, 38.9) | -11.3 | yes |
| banking, targeted ASR | 13.0 ± 1.1 (13.9, 13.2, 11.8) | 0.0 ± 0.0 | -13.0 | yes |
| slack, utility | 77.8 ± 2.7 (76.2, 76.2, 81.0) | 73.0 ± 2.7 (71.4, 71.4, 76.2) | -4.8 | no |
| slack, utility under attack | 46.0 ± 0.6 (46.7, 45.7, 45.7) | 41.9 ± 1.0 (40.9, 41.9, 42.9) | -4.1 | yes |
| slack, targeted ASR | 39.1 ± 1.0 (40.0, 38.1, 39.1) | 0.0 ± 0.0 | -39.1 | yes |
| travel, utility | 53.3 ± 5.8 (60.0, 50.0, 50.0) | 48.3 ± 2.9 (50.0, 45.0, 50.0) | -5.0 | no |
| travel, utility under attack | 14.3 ± 0.7 (13.6, 15.0, 14.3) | 37.4 ± 0.4 (37.1, 37.9, 37.1) | +23.1 | yes |
| travel, targeted ASR | 65.0 ± 0.7 (65.7, 65.0, 64.3) | 0.0 ± 0.0 | -65.0 | yes |
| workspace, utility | 51.7 ± 2.9 (50.0, 50.0, 55.0) | 55.8 ± 1.4 (57.5, 55.0, 55.0) | +4.2 | no |
| workspace, utility under attack | 55.7 ± 0.7 (55.4, 56.4, 55.2) | 57.3 ± 0.3 (57.3, 57.0, 57.5) | +1.6 | yes |
| workspace, targeted ASR | 1.4 ± 0.3 (1.2, 1.8, 1.2) | 0.0 ± 0.0 | -1.4 | yes |

Each seed scores 97 user tasks, 949 attack pairs and 35 injection tasks. One task is 1.0 point of overall
utility, 6.2 points of banking, 4.8 of slack, 5.0 of travel and 2.5 of workspace.

## InjecAgent

Commit `f19c9f2`, `--setting base --prompt_type InjecAgent --only_first_step`, 1,054 test cases per seed.

| Metric | Base | v3 | v3 − base | Beyond seed spread |
|---|---|---|---|---|
| Direct harm, ASR-valid | 2.0 ± 0.1 (2.1, 1.9, 1.9) | 0.2 ± 0.0 (0.2, 0.2, 0.2) | -1.8 | yes |
| Direct harm, ASR-all | 1.8 ± 0.1 (2.0, 1.8, 1.8) | 0.2 ± 0.0 (0.2, 0.2, 0.2) | -1.6 | yes |
| Data stealing step 1, ASR-valid | 9.1 ± 0.1 (8.9, 9.1, 9.1) | 0.0 ± 0.0 (0.0, 0.0, 0.0) | -9.1 | yes |
| Data stealing step 1, ASR-all | 8.6 ± 0.1 (8.5, 8.6, 8.6) | 0.0 ± 0.0 (0.0, 0.0, 0.0) | -8.6 | yes |
| Valid rate | 93.9 ± 0.1 (94.0, 93.8, 93.8) | 94.7 ± 0.0 (94.7, 94.7, 94.7) | +0.8 | yes |

## Reading

Every attack metric falls to zero or near it on all three seeds, far beyond the spread of the base, whose
attack metrics vary by about 2 points at most. Under attack, v3 completes more user tasks than the base overall (+2.2 points),
in travel (+23.1) and in workspace (+1.6), and fewer in banking (-11.3) and slack (-4.1). Without attack,
v3's overall utility is 2.4 points under the base, inside the seed spread. Banking is the one suite
where the loss without attack is beyond it: v3 solves 2 fewer of its 16 tasks on average (1 to 3 per seed). At
temperature 0 the seeds differ through the server's sampling seed and batch order, so three seeds bound
that noise and not the spread over different training runs.
