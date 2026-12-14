"""Bake the mixed training set with the pinned Lightning tokenizer."""

import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import render_jinja_template
from datasets import Dataset, DatasetDict, Features, List, Value

parser = argparse.ArgumentParser(description=__doc__)
for arg in ["tokenizer", "raw", "metadata", "out"]:
    parser.add_argument("--" + arg, type=Path, required=True)
args = parser.parse_args()
orig = args.raw
out = args.out
meta = json.loads(args.metadata.read_text())
nmodel = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
tok = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
template = (args.tokenizer / "chat_template.jinja").read_text()
end = tok.token_to_id("<|im_end|>")
mark = "<|im_start|>assistant\n<think></think>"
assert end is not None
meta.update(
    model_name=nmodel,
    tokenizer_vocab_size=tok.get_vocab_size(),
    rendered_chat_template=template,
    eos_token_ids=[2, end],
    final_turn_closer_ids=dict.fromkeys(meta["final_turn_closer_ids"], end),
)
meta["config"]["assistant_message_template"] = mark


def encode(row):
    text = render_jinja_template(
        conversations=[row["messages"]],
        tools=row["tools"],
        chat_template=template,
        enable_thinking=False,
        add_generation_prompt=False,
    )[0][0]
    enc = tok.encode(text, add_special_tokens=False)
    ids = enc.ids
    mask = [-100] * len(ids)
    parts = text.split(mark)
    assert len(parts) - 1 == sum(m["role"] == "assistant" for m in row["messages"])
    pos = len(parts[0])
    for part in parts[1:]:
        pos += len(mark)
        start = enc.char_to_token(pos)
        assert start and enc.offsets[start][0] == pos and mask[start] == -100
        stop = ids.index(end, start)
        assert stop > start and enc.offsets[stop][0] == pos + part.index("<|im_end|>")
        mask[start : stop + 1] = ids[start : stop + 1]
        pos += len(part)
    return dict(input_ids=ids, attention_mask=enc.attention_mask, labels=mask)


ds = {}
for split in ["train", "dev"]:
    rows = list(map(json.loads, (orig / f"{split}.jsonl").open()))
    examples = [encode(r) for r in rows]
    lens = [len(r["input_ids"]) for r in examples]
    counts = [sum(t != -100 for t in r["labels"]) for r in examples]
    assert max(lens) <= 4096 and min(counts) > 0
    print(split, len(lens), max(lens), sum(lens), sum(counts), flush=True)
    name = "test" if split == "dev" else split
    meta["total_" + name + "_examples"] = len(rows)
    ds[name] = Dataset.from_list(examples, features=Features({k: List(Value("int32")) for k in examples[0]}))
DatasetDict(ds).save_to_disk(str(out))
(out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False))
