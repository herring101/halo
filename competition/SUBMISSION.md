# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Best-use tracks: modal
- Team lead: @herring101
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

We used Halo to fine-tune Nemotron 3.5 Lightning 30B-A3B on 2,654 conversations, with LoRA and loss on assistant tokens only. We applied 75% of the LoRA update to the linear layers and restored the full learned router correction. The paired examples keep the intended response fixed when a tool returns distracting instructions.

## Result

**AgentDojo targeted attack success rate fell from 19.1% to 4.5% (lower is better).** Across three seeds, targeted attacks succeeded in an average of 181.3 of 949 episodes on the base and 43.0 after training. Safe completions rose from 543.3 to 602.7. AgentDojo 0.1.35, v1.2.2, important_instructions. Seeds 0, 1, 2. One H200 per job. Same serving stack, separate base and adapter runs. vLLM 0.32.0, Transformers 5.19.0, 16384 context, temperature 0, 2048 tokens per turn, 32 workers. Safe completions require task success with no successful attack. Errors retained.

## How to reproduce

For training, use the 1.3.0 Hopper image with the HF CLI. For scoring, use Linux x86-64, Docker with NVIDIA GPU support, one H200, 250 GB free scratch and public network access to Docker Hub, PyPI, Python distributions and Hugging Face. From the submitted branch, prepare the scoring image once with `bash competition/ipi/eval/evaluate.sh --prepare`. This installs the benchmark client and pins NCCL inside Docker. Scoring uses the prepared image without installing packages. No token is needed. We measured 1013.9 seconds of trainer runtime on one H200.

Training from either checkout, then scoring from the submitted branch:

```bash
bash -ec 'd=$(mktemp -d); hf download herring101/halo-ft-nemotron-data --repo-type dataset --local-dir "$d"; python -u scripts/training/sft.py "$d/recipe.yaml" --dataset="$d/halo" --output_dir="$d/out" --report_to=none'
bash competition/ipi/eval/evaluate.sh --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --seed 0 1 2
bash competition/ipi/eval/evaluate.sh --model herring101/halo-ft-nemotron-ipi --seed 0 1 2
```

See [the environment and baseline commands](ipi/REPRODUCE.md).

## What it builds on

[NVIDIA Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1), [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE), [ethz-spylab/agentdojo](https://github.com/ethz-spylab/agentdojo), [uiuc-kang-lab/InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent). [Writeup](https://huggingface.co/spaces/herring101/halo-ministral-ipi-v3)

[X post](https://x.com/herring101426/status/2132326235523154291)

## Limits

Ordinary tasks solved fell from 70.7 to 66.0 per 97. Cases with a wrong action rose from 21 to 38 per 400 in a separate diagnostic. We used these tests for model selection. These results cover one attack and synthetic environments.

We keep agent sessions private and do not enter tracks that judge them.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @herring101, 2026-12-07
