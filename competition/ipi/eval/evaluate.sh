#!/usr/bin/env bash
# Build once, then run a single public model per invocation.
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
top=$(cd "$code/../../.." && pwd)
tag=halo-ipi-eval:1.3.0
if [[ ${1:-} == --prepare ]]; then
    ctx=$(mktemp -d)
    trap 'rm -rf -- "$ctx"' EXIT
    mkdir "$ctx/patches"
    cp "$top"/{LICENSE,APACHE-2.0.txt,uv.lock} "$top"/docker/{engine_source_patch,nccl_pin}.py \
       "$top/docker/vllm/patches/patch_vllm_source.py" "$code/run_eval.py" "$ctx/"
    cp "$top"/docker/vllm/patches/{sitecustomize,vllm_*_patch}.py "$ctx/patches/"
    cp "$code/Dockerfile.eval" "$ctx/Dockerfile"
    docker build --platform linux/amd64 -t "$tag" "$ctx"
    docker run --rm --pull=never --network none --platform linux/amd64 \
        --mount "type=bind,src=$code,dst=/code,readonly" \
        --entrypoint python3 "$tag" /code/check_environment.py
    exit
fi
if [[ ${1:-} != --model || -z ${2:-} ]]; then
    echo "Usage: bash $0 --prepare | --model BASE_OR_ADAPTER [--seed 0 1 2]" >&2
    exit 2
fi
scratch=${IPI_SCRATCH:-/tmp}
result=$(mktemp -d "$scratch/halo-eval.XXXXXXXX")
echo "Host results: $result"
docker run --rm --pull=never --platform linux/amd64 --gpus "device=${IPI_GPU:-0}" --shm-size=16g \
  --mount "type=bind,src=$code,dst=/code,readonly" \
  --mount "type=bind,src=$result,dst=/results" \
  -e HF_HOME=/results/hub -e TMPDIR=/results \
  "$tag" "$@" --out /results/scores
