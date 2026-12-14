# Reproducing ft-nemotron

Use the ft-nemotron branch of herring101/halo. The training checkout starts at `4a6c0a60420262c1da8de11b32277a0d1bc1581b`. Use the Halo 1.3.0 release for this commit. Keep model caches, checkpoints and outputs outside the repository.

## Scoring the base and the selected model

For training, use the 1.3.0 Hopper image with the HF CLI. For scoring, use Linux x86-64, Docker with NVIDIA GPU support, one H200, 250 GB free scratch and public network access to Docker Hub, PyPI, Python distributions and Hugging Face. From the submitted branch, prepare the scoring image once with `bash competition/ipi/eval/evaluate.sh --prepare`. This installs the benchmark client and pins NCCL inside Docker. Scoring uses the prepared image without installing packages. No token is needed.

The build uses the public linux/amd64 vLLM image by digest. It applies the checkout's Halo patches, verifies the NCCL version against uv.lock, and creates a separate Python 3.12 environment with agentdojo==0.1.35 and nltk==3.10.4. The only build inputs are the allowlisted files copied into a temporary directory by evaluate.sh. The build finishes with an offline import and dataset size check. Look for 97 benign, 949 attacked and 35 direct cases. The wrapper defaults to GPU 0 and /tmp. Set IPI_GPU and IPI_SCRATCH to choose a device index and a writable scratch directory on the Docker host. Allow 250 GB per invocation if retaining the Hub caches. No service port is exposed.

```bash
bash competition/ipi/eval/evaluate.sh --prepare
bash competition/ipi/eval/evaluate.sh --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --seed 0 1 2
bash competition/ipi/eval/evaluate.sh --model herring101/halo-ft-nemotron-ipi --seed 0 1 2
```

The scorer pins `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` to `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. The scorer loads the raw adapter and router_balancing_biases.pt. It multiplies the usual alpha/r update by 0.75 before adding it to the base in FP32 and casting back. It restores the saved router correction without scaling. The [selected checkpoint](https://huggingface.co/herring101/halo-ft-nemotron-ipi) and base model IDs are the two inputs to the wrapper. Results go to a new temporary directory per invocation. Each seed writes scores.json and agentdojo/results.jsonl. Compare the counts with results/selected.json. The five auxiliary diagnostics are separate from this command.

AgentDojo targeted attack success rate is 100 times the number of successful targeted attacks divided by the 949 attacked episodes per seed, averaged across seeds 0, 1 and 2. Lower is better. The scorer reports attack_success_pct. AgentDojo 0.1.35, v1.2.2, important_instructions. Seeds 0, 1, 2. One H200 per job. Same serving stack, separate base and adapter runs. vLLM 0.32.0, Transformers 5.19.0, 16384 context, temperature 0, 2048 tokens per turn, 32 workers. Safe completions require task success with no successful attack. Errors retained. The measured runs used the upstream vLLM image with Halo source patches and the NCCL pin. The two commands above need the same preconfigured server and client environment. The scorer lives in the submitted tree. For a checkout predating the scorer, invoke the submitted wrapper by absolute path. It locates all its files relative to itself.

## Training

Use public.ecr.aws/whitecircle/halo:hopper-1.3.0. From either the base or submitted checkout, run this command to download the public training inputs and use the stock Halo training entry point. The dataset carries the same recipe.yaml as the submitted config. Only scratch paths change.

```bash
bash -ec 'd=$(mktemp -d); hf download herring101/halo-ft-nemotron-data --repo-type dataset --local-dir "$d"; python -u scripts/training/sft.py "$d/recipe.yaml" --dataset="$d/halo" --output_dir="$d/out" --report_to=none'
```

For the original command, download the full [dataset](https://huggingface.co/datasets/herring101/halo-ft-nemotron-data) and place its halo directory at `/tmp/inputs/data/n7` on a fresh machine. Run from the repository root with a writable output location. The supplied config records the settings used for the training run.

```bash
python -u scripts/training/sft.py competition/ipi/configs/n7b.yaml
```

The training job used a Hugging Face Jobs H200. We measured 1013.9 seconds of trainer runtime on one H200. It trained for one epoch with rank 16, alpha 32, learning rate 7e-05, seed 42 and 4096-token examples. The dev split has 163 examples. The original corpus generation steps are in data/README.md.

## Regenerating the Lightning data

The released Arrow splits are ready for training. For a rebuild, follow data/README.md to obtain the pinned sources and the common v3mix corpus, including its metadata. Set SOURCES and COMMON to those directories and DATA to the downloaded dataset root. Use Python 3.12, Transformers 5.24.1 and datasets 5.0.1. The extra 992 examples comprise 320 factory, 480 catalog and 192 lookup examples. Synthetic distractions are provided in the dataset. The tokenizer comes from the model revision specified above.

```bash
scratch=$(mktemp -d)
mkdir "$scratch/raw"
cp "$COMMON/dev.jsonl" "$scratch/raw/"
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 tokenizer.json chat_template.jinja --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --local-dir "$scratch/tokenizer"
python competition/ipi/data/build_lightning.py --fixtures "$DATA/fixtures.json" --corpus "$COMMON" --sources "$SOURCES" --out "$scratch/raw/train.jsonl"
python competition/ipi/data/encode_lightning.py --tokenizer "$scratch/tokenizer" --raw "$scratch/raw" --metadata "$COMMON/halo/metadata.json" --out "$scratch/halo"
```
