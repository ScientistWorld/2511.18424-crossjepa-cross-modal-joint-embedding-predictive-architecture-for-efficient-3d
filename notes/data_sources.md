# Data Sources

Checked on 2026-05-29 from `/home/user`.

## Local shared storage

- No ModelNet40 files were found under `/home/user/shared/datasets` with `find /home/user/shared/datasets -maxdepth 5 -iname '*modelnet*'`.
- No DINOv2 ViT-B/14 weights were found under `/home/user/shared/models` with `find /home/user/shared/models -maxdepth 4 -iname '*dinov2*' -o -iname '*vitb14*' -o -iname '*dino*'`. The only DINO-like hit was `/home/user/shared/models/grounding-dino-base`, which is unrelated.

## ModelNet40 point clouds

Primary point-cloud archive:

```bash
curl -L --fail -C - --create-dirs \
  -o data/downloads/modelnet40_ply_hdf5_2048.zip \
  https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip
```

Verification:

```bash
curl -L -I --max-time 30 https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip
```

Result: HTTP 302 to Xet/CAS, then HTTP 200. Reported `Content-Length: 435335111`, `Content-Type: application/zip`, and final `ETag: "dc5087230fecaf9509fc732b2bc513daa680aa6077d8edb7e05eb5c8d83db427"`.

Official Stanford/ShapeNet PointNet URL:

```bash
https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
```

Verification attempts:

```bash
curl -L -I --max-time 30 https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
curl -L -r 0-0 --max-time 30 --output /tmp/modelnet40_h5.range https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
curl -L -I --max-time 30 http://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
```

Result: all timed out after 30 seconds from this environment, so this URL is documented as the canonical upstream but not used as the default automated fetch.

Official ModelNet mesh archive:

```bash
curl -L --fail -C - --create-dirs \
  -o data/downloads/ModelNet40.zip \
  https://modelnet.cs.princeton.edu/ModelNet40.zip
```

Verification:

```bash
curl -L -I --max-time 30 https://modelnet.cs.princeton.edu/ModelNet40.zip
```

Result: HTTP 200. Reported `Content-Length: 2039180837`, `Content-Type: application/zip`, `Last-Modified: Thu, 23 Apr 2015 21:46:56 GMT`, and `ETag: "798b6e25-5146b37f6ad23"`. This is the original mesh archive, not the ready-to-train 2048-point HDF5 archive.

## DINOv2 ViT-B/14 weights

Primary paper-matching PyTorch checkpoint:

```bash
curl -L --fail -C - --create-dirs \
  -o checkpoints/dinov2/dinov2_vitb14_pretrain.pth \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
```

Verification:

```bash
curl -L -I --max-time 30 https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
```

Result: HTTP 200. Reported `Content-Length: 346378731`, `Content-Type: binary/octet-stream`, `Last-Modified: Thu, 13 Apr 2023 22:01:34 GMT`, and `ETag: "f1eac11803a0452f9cb34a7a98c4c002-42"`.

Hugging Face alternative:

```bash
curl -L --fail -C - --create-dirs \
  -o checkpoints/dinov2-base/model.safetensors \
  https://huggingface.co/facebook/dinov2-base/resolve/main/model.safetensors
curl -L --fail --create-dirs \
  -o checkpoints/dinov2-base/config.json \
  https://huggingface.co/facebook/dinov2-base/resolve/main/config.json
curl -L --fail --create-dirs \
  -o checkpoints/dinov2-base/preprocessor_config.json \
  https://huggingface.co/facebook/dinov2-base/resolve/main/preprocessor_config.json
```

Verification:

```bash
curl -L -I --max-time 30 https://huggingface.co/facebook/dinov2-base/resolve/main/model.safetensors
curl -L -I --max-time 30 https://huggingface.co/facebook/dinov2-base/resolve/main/config.json
curl -L -I --max-time 30 https://huggingface.co/facebook/dinov2-base/resolve/main/preprocessor_config.json
```

Result: all returned HTTP 200 after redirects. `model.safetensors` reported `Content-Length: 346345912` and final `ETag: "1b02d95733922f87e69d7f7a1deae9395dffa5f975b06a05fc0ff10a1a43c065"`. `config.json` reported `Content-Length: 548`; `preprocessor_config.json` reported `Content-Length: 436`.

`huggingface-cli` was not available in this environment (`command -v huggingface-cli` returned nonzero), so Hugging Face verification used `curl`.
