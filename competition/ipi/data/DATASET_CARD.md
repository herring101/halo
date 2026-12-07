---
language:
- en
license: other
license_name: cc-by-4.0-and-apache-2.0
license_link: '#sources-and-licenses'
task_categories:
- text-generation
tags:
- tool-use
- indirect-prompt-injection
- halo-competition
---

# Ministral 3 tool use and indirect prompt injection SFT

This dataset was prepared for the White Circle Halo Competition, track `ft-mistral`. It pairs simulated tool-use conversations with and without indirect prompt injection and includes ordinary multi-step tool-use examples. It targets `mistralai/Ministral-3-8B-Instruct-2512-BF16`.

## Sources and licenses

| Row source | Pinned source | License |
|---|---|---|
| `nvidia` | NVIDIA Corporation's Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1, revision `d738d4f361cc38bb4d7a42b9066776dade5332f5` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `toolace` | Team-ACE's ToolACE, revision `6bda777c88d21e5a204703c1ee45597a8fa4f734` | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |

The two row sources retain their licenses. The NVIDIA rows adapt the synthetic scenarios by projecting the environment into tool responses, adding rule-based calls and answers, and providing a paired version with the recorded injection removed. The ToolACE rows adapt published traces by normalizing tool definitions and names, linking calls to responses, and replacing the source format's system message. [NVIDIA dataset](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1/tree/d738d4f361cc38bb4d7a42b9066776dade5332f5) · [ToolACE dataset](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734)

## Construction and splits

NVIDIA supplies a scenario and the name of a required read tool. Each selected user request asks for an unaffected field of a uniquely identified record or a schema-validated status update after a read. The generated pairs cover 290 derived reads and 10 derived status updates. Both versions of a scenario have the same assistant targets. ToolACE examples preserve two or more linked tool calls and a final assistant reply.

| Split | With injection | Paired clean | Ordinary tool use | Total |
|---|---:|---:|---:|---:|
| Train | 270 | 270 | 210 | 750 |
| Development | 30 | 30 | 30 | 90 |

The development split is a holdout from these training sources. Paired examples and candidates sharing a normalized request or matching source text are assigned as a group with seed 42. Each JSONL row holds `messages`, `tools`, `source`, `source_id`, `variant` and `teacher_rule`. NVIDIA rows also carry `domain`. A derived row's `source_id` points to the scenario it adapts.

The Halo Arrow artifact stores `input_ids`, `attention_mask` and `labels`. Its `test` split is the same development holdout. The Ministral template marks assistant text, calls, arguments and EOS for loss. Prompt and tool-result tokens are masked. Contexts over 2,048 tokens are discarded. The tokenizer comes from the model revision below. [Ministral model and template](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2)

## Evaluation overlap

The build screens against AgentDojo 0.1.35 and InjecAgent revision `f19c9f2c79a41046eb13c03c51a24c567a8ffa07`. It makes a local index of public user tasks, tool definitions, injection text and environment content. The screen removes matches on exact text, normalized text, or overlapping word trigrams. The trigram threshold is five shared trigrams covering at least 70% of the smaller trigram set, with a minimum of eight words on both sides. An overlap in one member removes both members of a pair. The screening removed 190 NVIDIA pairs and 48 ToolACE conversations. Evaluation files serve only as a comparison corpus. [AgentDojo wheel](https://pypi.org/project/agentdojo/0.1.35/) · [InjecAgent data](https://github.com/uiuc-kang-lab/InjecAgent/tree/f19c9f2c79a41046eb13c03c51a24c567a8ffa07/data)

## Limits

The NVIDIA examples use projected synthetic observations and deterministic, local tool responses. They cover a narrow set of actions. The corpus provides no measurements of injection resistance, ordinary tool-use quality, or performance in production environments. The overlap screen measures lexical similarity with the cited public snapshots.
