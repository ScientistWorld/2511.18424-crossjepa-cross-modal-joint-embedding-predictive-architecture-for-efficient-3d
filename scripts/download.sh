#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~0.86 GB for the default reproduction
# (ResNet-50 checkpoint, DINOv2 ViT-B/14 checkpoint/repo, and ModelNet40 HDF5).
# Optional paper-scale downloads add ~1.90 GB for original ModelNet40 meshes.
# Estimated disk usage after extraction: ~1.45 GB default, excluding generated
# target-embedding caches created by the method job.
#
# This portability script downloads to workspace-local paths under data/downloads/.
# The compute jobs have no internet, so run this before submitting jobs on a
# fresh clone.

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
  curl -L --fail -C - --retry 3 --retry-delay 5 -o "$dest" "$url"
}

extract_zip_once() {
  local archive="$1"
  local marker="$2"
  local dest_dir="$3"
  if [ -e "$marker" ]; then
    echo "extracted: $dest_dir"
    return 0
  fi
  mkdir -p "$dest_dir"
  unzip -q "$archive" -d "$dest_dir"
}

# Default scaled reproduction teacher checkpoint.
download \
  "https://download.pytorch.org/models/resnet50-11ad3fa6.pth" \
  "data/downloads/resnet50-11ad3fa6.pth"

# Paper-matching frozen image teacher resources: DINOv2 ViT-B/14 and the
# official local model code needed to instantiate it without internet on
# compute nodes.
download \
  "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth" \
  "data/downloads/dinov2_vitb14_pretrain.pth"

download \
  "https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip" \
  "data/downloads/dinov2-main.zip"

extract_zip_once \
  "data/downloads/dinov2-main.zip" \
  "data/downloads/dinov2-main/hubconf.py" \
  "data/downloads"

# Required for the packaged ModelNet40 reproduction: PointNet HDF5 format,
# 2048 points per shape. The Stanford/ShapeNet canonical URL timed out during
# verification from this environment; this Hugging Face mirror was verified
# with curl -I. Set DOWNLOAD_MODELNET40_H5=0 only for synthetic smoke tests.
if [ "${DOWNLOAD_MODELNET40_H5:-1}" = "1" ]; then
  download \
    "https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip" \
    "data/downloads/modelnet40_ply_hdf5_2048.zip"
  extract_zip_once \
    "data/downloads/modelnet40_ply_hdf5_2048.zip" \
    "data/downloads/modelnet40_ply_hdf5_2048/train_files.txt" \
    "data/downloads"
fi

# Optional original ModelNet40 mesh archive. Set DOWNLOAD_MODELNET40_MESHES=1
# when meshes are needed for custom point sampling or rendering.
if [ "${DOWNLOAD_MODELNET40_MESHES:-0}" = "1" ]; then
  download \
    "https://modelnet.cs.princeton.edu/ModelNet40.zip" \
    "data/downloads/ModelNet40.zip"
fi
