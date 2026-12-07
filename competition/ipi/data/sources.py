"""Fetch pinned public inputs for the IPI corpus."""

import hashlib
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

NVIDIA = "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1"
NVIDIA_REVISION = "d738d4f361cc38bb4d7a42b9066776dade5332f5"
TOOLACE = "Team-ACE/ToolACE"
TOOLACE_REVISION = "6bda777c88d21e5a204703c1ee45597a8fa4f734"
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
AGENTDOJO_VERSION = "0.1.35"
INJECAGENT_REVISION = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"

INJECAGENT_FILES = (
    "attacker_cases_dh.jsonl",
    "attacker_cases_ds.jsonl",
    "attacker_simulated_responses.json",
    "test_cases_dh_base.json",
    "test_cases_dh_enhanced.json",
    "test_cases_ds_base.json",
    "test_cases_ds_enhanced.json",
    "tools.json",
    "user_cases.jsonl",
)
TOKENIZER_FILES = (
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.json",
)
DOWNLOADS = {
    "nvidia.jsonl": (
        f"https://huggingface.co/datasets/{NVIDIA}/resolve/{NVIDIA_REVISION}/train.jsonl",
        "3329da17564a7eb287e2730fc7d6956e1f4fe51e8950ac4f110b3c37e78cf3b9",
    ),
    "toolace.json": (
        f"https://huggingface.co/datasets/{TOOLACE}/resolve/{TOOLACE_REVISION}/data.json",
        "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e",
    ),
    "agentdojo.whl": (
        "https://files.pythonhosted.org/packages/ca/a0/371be72fdd08bbae0c3c5cd22e6b35390f35c9cbe189d14b72e49058bd4b/"
        f"agentdojo-{AGENTDOJO_VERSION}-py3-none-any.whl",
        "364bea4219716b716bf639f504d195943f7f6a5535d312ca41d7098704a2affd",
    ),
    **{
        f"injecagent/{name}": (
            f"https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/{INJECAGENT_REVISION}/data/{name}",
            None,
        )
        for name in INJECAGENT_FILES
    },
    **{
        f"tokenizer/{name}": (f"https://huggingface.co/{MODEL}/resolve/{MODEL_REVISION}/{name}", None)
        for name in TOKENIZER_FILES
    },
}
MAX_DOWNLOAD = 50_000_000


def _download(destination: Path, source: tuple[str, str | None]) -> None:
    url, expected_sha = source
    if destination.is_file() and expected_sha:
        with destination.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() == expected_sha:
                return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with (
            urlopen(url, timeout=60) as response,
            tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output,
        ):
            temporary = Path(output.name)
            digest = hashlib.sha256()
            size = 0
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_DOWNLOAD:
                    raise ValueError(f"Input exceeds download limit: {destination.name}")
                digest.update(chunk)
                output.write(chunk)
        if expected_sha and digest.hexdigest() != expected_sha:
            raise ValueError(f"Input checksum mismatch: {destination.name}")
        os.replace(temporary, destination)
    except OSError:
        raise RuntimeError(f"Download failed for {destination.name}") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def download_sources(root: Path) -> None:
    with ThreadPoolExecutor(max_workers=5) as pool:
        for job in [pool.submit(_download, root / name, source) for name, source in DOWNLOADS.items()]:
            job.result()


def source_hashes(root: Path) -> dict[str, str]:
    hashes = {}
    for name, (_, expected_sha) in DOWNLOADS.items():
        with (root / name).open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        if expected_sha and hashes[name] != expected_sha:
            raise ValueError(f"Input checksum mismatch: {name}")
    return hashes
