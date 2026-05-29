#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~0.73 GB for default point-cloud data +
# DINOv2 ViT-B/14 checkpoint. The optional original ModelNet40 mesh archive is
# ~1.90 GB compressed.
# Estimated disk usage after extraction: ~1.1 GB for the HDF5 point-cloud data.
#
# During reproduction, prefer downloading to shared directories
# (shared/datasets/, shared/models/) so other papers can reuse them.
# You do not need to run this script during reproduction — it exists
# for future portability. Write it to download to workspace-local
# paths (data/, checkpoints/) instead of the shared directories
# so a future user with just the workspace can run this script and get everything they need.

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

# ModelNet40 point clouds in PointNet HDF5 format, 2048 points per shape.
# The Stanford/ShapeNet canonical URL timed out during verification from this
# environment; this Hugging Face mirror was verified with curl -I.
download \
  "https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip" \
  "data/downloads/modelnet40_ply_hdf5_2048.zip"
extract_zip_once \
  "data/downloads/modelnet40_ply_hdf5_2048.zip" \
  "data/downloads/modelnet40_ply_hdf5_2048/train_files.txt" \
  "data/downloads"

# Frozen image teacher used by CrossJEPA: DINOv2 ViT-B/14 pretrained weights.
download \
  "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth" \
  "checkpoints/dinov2/dinov2_vitb14_pretrain.pth"

# Optional original ModelNet40 mesh archive. Set DOWNLOAD_MODELNET40_MESHES=1
# when meshes are needed for custom point sampling or rendering.
if [ "${DOWNLOAD_MODELNET40_MESHES:-0}" = "1" ]; then
  download \
    "https://modelnet.cs.princeton.edu/ModelNet40.zip" \
    "data/downloads/ModelNet40.zip"
fi
