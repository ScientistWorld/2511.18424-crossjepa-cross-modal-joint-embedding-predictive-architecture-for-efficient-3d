#!/bin/bash
# Download all data and models needed for this environment (idempotent).
#
# Run on a node with internet access before submitting compute jobs; compute
# nodes have no internet.
#
#   * DINOv2 ViT-B/14 weights + official model code (frozen image teacher), ~0.35 GB
#   * ModelNet40 PointNet HDF5 (2048 points/shape), ~0.42 GB archive: only the
#     official TRAIN split is kept under data/downloads/. The official test
#     split is the hidden test; it is never stored under data/.
#
# Generated later by the method job (not downloaded): the frozen-teacher
# target-embedding cache data/downloads/modelnet40_train_dinov2_r224.{npy,json}.

set -euo pipefail

cd "$(dirname "$0")/.."

download() {
  local url="$1"
  local dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [ -s "$dest" ]; then
    echo "exists: $dest"
    return 0
  fi
  curl -L --fail -C - --retry 3 --retry-delay 5 -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

# Frozen image teacher: DINOv2 ViT-B/14 and the official model code needed to
# instantiate it without internet on compute nodes.
download \
  "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth" \
  "data/downloads/dinov2_vitb14_pretrain.pth"

download \
  "https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip" \
  "data/downloads/dinov2-main.zip"

if [ ! -e "data/downloads/dinov2-main/hubconf.py" ]; then
  unzip -q -o "data/downloads/dinov2-main.zip" -d "data/downloads"
fi

# ModelNet40 (PointNet HDF5, 2048 points). Canonical upstream:
#   https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
# (times out from this cluster); the Hugging Face mirror below is identical in
# layout. Only the train split is extracted; the archive is then deleted so the
# official test split does not sit under data/.
MN40=data/downloads/modelnet40_ply_hdf5_2048
if [ ! -s "$MN40/ply_data_train4.h5" ] || [ ! -s "$MN40/shape_names.txt" ]; then
  tmpzip=data/downloads/.modelnet40_ply_hdf5_2048.zip
  download \
    "https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip" \
    "$tmpzip"
  unzip -q -o "$tmpzip" \
    'modelnet40_ply_hdf5_2048/ply_data_train*' \
    'modelnet40_ply_hdf5_2048/train_files.txt' \
    'modelnet40_ply_hdf5_2048/shape_names.txt' \
    -d data/downloads
  rm -f "$tmpzip"
fi
echo "downloads complete"
