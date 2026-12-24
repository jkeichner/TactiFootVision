#!/usr/bin/env bash
# Smoke test on Colab: recreate the omarchy paths around the dataset data/team_review_sample, then run the extraction.
set -euo pipefail
cd "$(dirname "$0")"
data=$(cd ../../../data/team_review_sample && pwd)
repo=/home/kuba/projects/tactifoot_vision
sam2=$repo/external/segment-anything-2-real-time
raw=/mnt/storage/tactifoot_research/detector_data/raw
mkdir -p $repo/data/soccernet/tracking $repo/data/SoccerNetGS $repo/external $raw \
  /home/kuba/tactifoot_bytetrack_bench/track_0.3 /home/kuba/tactifoot_team_review_r1 "$TF_OUT/features"
ln -sfn "$data/tracking" $repo/data/soccernet/tracking/extracted
ln -sfn "$data/gsr" $repo/data/SoccerNetGS/valid
ln -sfn "$data/v3" $raw/soccernet_v3
ln -sfn "$data/tracked" /home/kuba/tactifoot_bytetrack_bench/track_0.3/new
ln -sfn "$TF_OUT/features" /home/kuba/tactifoot_team_review_r1/features

[ -d $sam2 ] || git clone -q https://github.com/Gy920/segment-anything-2-real-time.git $sam2
git -C $sam2 checkout -q e3623cda3f748df999f76db663f08da7a884a820
weights=$sam2/checkpoints/sam2.1_hiera_small.pt
curl -sSL --retry 5 --retry-all-errors -o $weights \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
echo "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38  $weights" | sha256sum -c

command -v uv >/dev/null || pip install -q uv
export HF_HUB_OFFLINE=0 UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=10
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run --script sheet.py train v3
uv run --script features.py train valid v3 detected --limit 1
