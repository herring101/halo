"""Train the Ministral 3 IPI LoRA with Halo on one Modal H100 and merge it into an HF-format export.

The job runs this checkout's Halo (the competition branch) inside the public Hopper image: the image's
editable install points at /workspace, so the checkout's `halo/` and `scripts/` replace the image's 1.3.0
copies there. The `halo-ipi-cache` Volume is mounted at /scratch, so the recipe's `/scratch/ipi/halo`
dataset path is used as written; upload the corpus's `halo/` folder to `/ipi/halo` on the Volume first.

    modal volume put halo-ipi-cache <corpus>/halo /ipi/halo
    modal run competition/ipi/modal/train_app.py --run-name v1 --merge
"""

import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "halo-ipi-train"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
GPU = "H100"
# Inside the container this module sits at /root, so the checkout path is resolved on the caller's side only.
REPO = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/workspace")
DEFAULT_CONFIG = "competition/ipi/configs/ministral3-8b-ipi-lora.yaml"
SCRATCH = Path("/scratch")
# The base files the evaluation serves; the merged export takes its chat template from here.
BASE_FILES = (
    SCRATCH / "models" / "mistralai--Ministral-3-8B-Instruct-2512-BF16@fb3313d27dd71163eb24636a1845883489b542f2"
)
HALO_SOURCE_DIRS = ("halo", "scripts", "jinja-templates", "launcher-configs")
IGNORE = ["**/__pycache__", "**/*.pyc"]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-ipi-cache", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("rm -rf " + " ".join(f"/workspace/{name}" for name in HALO_SOURCE_DIRS))
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(SCRATCH / "hf"),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_DATASETS_CACHE": "/tmp/hf-datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/tmp/halo",
        }
    )
)
for name in HALO_SOURCE_DIRS:
    image = image.add_local_dir(REPO / name, f"/workspace/{name}", ignore=IGNORE)
image = image.add_local_dir(REPO / "competition" / "ipi" / "configs", "/workspace/competition/ipi/configs")


def _run_logged(cmd: list[str], log_path: Path, timeout_s: float) -> dict:
    t0 = time.monotonic()
    with log_path.open("w") as log:
        try:
            returncode = subprocess.run(
                cmd, cwd="/workspace", stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s, check=False
            ).returncode
        except subprocess.TimeoutExpired:
            returncode = "timeout"
    return {
        "cmd": cmd,
        "returncode": returncode,
        "seconds": round(time.monotonic() - t0, 1),
        "log_tail": log_path.read_text()[-4000:],
    }


def _latest_checkpoint(output_dir: Path) -> Path | None:
    steps = sorted(output_dir.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
    return steps[-1] if steps else None


def _merge(adapter_dir: Path, merged_dir: Path, run_dir: Path) -> dict:
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    cmd = [
        "python", "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir", str(adapter_dir), "--output_dir", str(merged_dir), "--device_map", "cuda",
    ]  # fmt: skip
    result = _run_logged(cmd, run_dir / "merge.log", timeout_s=30 * 60)
    if result["returncode"] != 0:
        return result
    # The evaluation serves every model with the release's own chat template.
    base_template = (BASE_FILES / "chat_template.jinja").read_text()
    merged_template = merged_dir / "chat_template.jinja"
    result["chat_template_matched_base"] = merged_template.exists() and merged_template.read_text() == base_template
    merged_template.write_text(base_template)
    result["files"] = sorted(path.name for path in merged_dir.iterdir())
    return result


@app.function(image=image, gpu=GPU, volumes={str(SCRATCH): volume}, timeout=100 * 60)
def train(run_name: str, overrides: list[str], merge: bool, config: str = DEFAULT_CONFIG) -> dict:
    run_dir = SCRATCH / "ipi" / "runs" / run_name
    output_dir = run_dir / "checkpoints"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    gpu_log = (run_dir / "gpu_memory_mib.csv").open("w")
    sampler = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "1000"], stdout=gpu_log
    )
    cmd = [
        "python", "scripts/training/sft.py", config,
        f"--output_dir={output_dir}", "--report_to=none", "--enable_efficiency_metrics=true", *overrides,
    ]  # fmt: skip
    try:
        result: dict = {"image": HALO_IMAGE, "gpu": GPU, "train": _run_logged(cmd, run_dir / "train.log", 85 * 60)}
    finally:
        sampler.terminate()
        sampler.wait()
        gpu_log.close()
    samples = [int(line) for line in (run_dir / "gpu_memory_mib.csv").read_text().split() if line.isdigit()]
    result["nvidia_smi_peak_mib"] = max(samples, default=None)
    checkpoint = _latest_checkpoint(output_dir)
    if checkpoint is not None:
        result["checkpoint"] = str(checkpoint)
        state = checkpoint / "trainer_state.json"
        if state.exists():
            result["log_history"] = json.loads(state.read_text())["log_history"]
    if merge and result["train"]["returncode"] == 0 and checkpoint is not None:
        result["merge"] = _merge(checkpoint, SCRATCH / "ipi" / "merged" / run_name, run_dir)
    (run_dir / "result.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


@app.local_entrypoint()
def main(
    out_dir: str, run_name: str = "smoke", overrides: str = "", merge: bool = False, config: str = DEFAULT_CONFIG
) -> None:
    result = train.remote(run_name, shlex.split(overrides), merge, config)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run_name}.train.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "log_history"}, indent=1))  # noqa: T201
    if result["train"]["returncode"] != 0 or result.get("merge", {}).get("returncode", 0) != 0:
        raise SystemExit(1)
