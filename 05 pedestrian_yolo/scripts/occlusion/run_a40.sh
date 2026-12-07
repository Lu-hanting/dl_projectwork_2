#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
    printf 'Usage: bash scripts/occlusion/run_a40.sh IMAGE_ROOT ANNOTATION_ROOT RUN_ROOT PRETRAINED_PT\n' >&2
    exit 2
fi

images=$(realpath "$1")
annotations=$(realpath "$2")
mkdir -p "$3"
run_root=$(realpath "$3")
pretrained=$(realpath "$4")
converted="$run_root/converted"
runs="$run_root/runs"
python_executable=${PYTHON:-python}

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$python_executable" -m scripts.occlusion.annotations --images "$images" \
    --train-annotations "$annotations/anno_train.mat" --val-annotations "$annotations/anno_val.mat" \
    --out "$converted"

training_args=(--data "$converted/citypersons.yaml" --model "$pretrained" --project "$runs"
    --device 0 --batch 16 --epochs 100 --imgsz 640 --workers 8 --seed 0 --amp)
"$python_executable" -m scripts.occlusion.train "${training_args[@]}" --name citypersons-occlusion-a40 \
    --visible-weight 0.2 --repgt-weight 0.1 --repbox-weight 0.1
"$python_executable" -m scripts.occlusion.train "${training_args[@]}" --name citypersons-b1-a40

"$python_executable" -m scripts.occlusion.evaluate --gt "$converted/gt_val.json" --images "$images" \
    --baseline "$runs/citypersons-b1-a40/weights/best.pt" \
    --improved "$runs/citypersons-occlusion-a40/weights/best.pt" \
    --out "$run_root/results/heavy-comparison.json" --device 0 --batch 4
