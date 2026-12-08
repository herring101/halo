"""Verify Ministral chat boundaries and write assistant labels for Halo."""

import json
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, List, Value
from sources import MODEL

MAX_LENGTH = 2048
CLOSER = "[/INST]"
MARKERS = {
    "system": ("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"),
    "user": ("[INST]", CLOSER),
    "tool": ("[TOOL_RESULTS]", "[/TOOL_RESULTS]"),
    "catalog": ("[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"),
    "call": ("[TOOL_CALLS]", "[ARGS]"),
}


class ReservedTokenError(ValueError):
    """Row content contains a token reserved by the chat template."""


class MinistralBake:
    def __init__(self, tokenizer, max_length: int = MAX_LENGTH):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.boundaries = {}
        for role, markers in MARKERS.items():
            tokens = [tokenizer.encode(marker, add_special_tokens=False) for marker in markers]
            if any(len(ids) != 1 for ids in tokens):
                raise ValueError(f"Non-atomic tokenizer boundary for {role}")
            self.boundaries[role] = tuple(ids[0] for ids in tokens)
        self.eos = tokenizer.eos_token_id
        self.bos = tokenizer.bos_token_id
        self.reserved = {token for token, entry in tokenizer.added_tokens_decoder.items() if entry.special}

    def encode(self, row: dict) -> dict:
        messages = row["messages"]
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tools=row["tools"],
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        ids = rendered["input_ids"]
        roles = Counter(message["role"] for message in messages)
        counts = {**roles, "catalog": 1, "call": sum(len(msg.get("tool_calls", [])) for msg in messages)}
        controls = Counter({self.bos: 1, self.eos: roles["assistant"]})
        for role, markers in self.boundaries.items():
            controls.update(dict.fromkeys(markers, counts[role]))
        controls = +controls
        observed = Counter(token for token in ids if token in self.reserved or token in controls)
        if observed != controls:
            raise ReservedTokenError("Unexpected chat control token in content")

        # Independently walk the rendered control tokens to check native generation spans.
        context = {token for role, markers in self.boundaries.items() if role != "call" for token in markers}
        prompt_closers = {self.boundaries[role][1] for role in ("user", "tool")}
        active = False
        verified_mask = []
        for token in ids:
            if token in context:
                active = token in prompt_closers
                verified_mask.append(0)
            else:
                verified_mask.append(int(active))
                if token == self.eos:
                    active = False
        mask = rendered["assistant_masks"]
        if mask != verified_mask or not any(mask) or ids[-1] != self.eos:
            raise ValueError("Ministral generation mask disagrees with assistant turn boundaries")
        return {
            "input_ids": ids,
            "attention_mask": rendered["attention_mask"],
            "labels": [token if train else -100 for token, train in zip(ids, mask, strict=True)],
        }

    def save_halo(self, path: Path, splits: dict[str, list[dict]]) -> None:
        features = Features({name: List(Value("int32")) for name in ("input_ids", "attention_mask", "labels")})
        DatasetDict(
            {split: Dataset.from_list(rows, features=features) for split, rows in splits.items()}
        ).save_to_disk(path)
        metadata = {
            "version": "1.0",
            "preprocessed": True,
            "model_name": MODEL,
            "tokenizer_vocab_size": len(self.tokenizer),
            "rendered_chat_template": self.tokenizer.chat_template,
            "eos_token_ids": [self.eos],
            "final_turn_closer_ids": dict.fromkeys(
                ("answer", "answer_with_tools", "call", "call_with_tools"), self.eos
            ),
            "max_length": self.max_length,
            "packed": False,
            "train_on_completions_only": True,
            "is_vlm": False,
            "has_pixel_values": False,
            "num_shards": 1,
            "total_train_examples": len(splits["train"]),
            "total_test_examples": len(splits["test"]),
            "config": {
                "mode": "chat",
                "conversation_field": "messages",
                "tools_field": "tools",
                "images_field": None,
                "assistant_message_template": CLOSER,
                "train_on_completions_only": True,
                "system_prompt": None,
                "model_supports_system_role": True,
                "reasoning_effort_field": None,
                "interleaved_thinking": False,
                "pad_token": None,
                "eos_token": None,
                "bos_token": None,
                "chat_template": None,
            },
        }
        with (path / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
