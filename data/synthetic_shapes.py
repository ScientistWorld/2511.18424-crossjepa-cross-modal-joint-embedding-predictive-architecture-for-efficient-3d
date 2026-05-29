"""Procedural point-cloud data used when full ShapeNet/Objaverse is unavailable.

The paper trains on rendered CAD objects. This module provides a small,
deterministic CAD-like substitute with multiple shape families, fixed train/test
splits, 3D point samples, and orthographic multi-view renders. It is deliberately
method-agnostic: methods may use the points and rendered views however they
choose, while evaluation only consumes saved feature artifacts.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


SHAPE_CLASSES = (
    "sphere",
    "cube",
    "cylinder",
    "cone",
    "torus",
    "ellipsoid",
    "double_sphere",
    "capsule",
)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _normalize(points: np.ndarray) -> np.ndarray:
    points = points - points.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(points, axis=1).max()
    return (points / max(scale, 1e-6)).astype("float32")


def _sample_shape(label: int, n: int, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(n)
    v = rng.random(n)
    if label == 0:  # sphere
        theta = 2 * math.pi * u
        phi = np.arccos(2 * v - 1)
        pts = np.c_[np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    elif label == 1:  # cube surface
        pts = rng.uniform(-1, 1, size=(n, 3))
        face = rng.integers(0, 3, size=n)
        sign = rng.choice([-1.0, 1.0], size=n)
        pts[np.arange(n), face] = sign
    elif label == 2:  # cylinder
        theta = 2 * math.pi * u
        z = rng.uniform(-1, 1, size=n)
        pts = np.c_[np.cos(theta), np.sin(theta), z]
    elif label == 3:  # cone
        theta = 2 * math.pi * u
        z = rng.uniform(-1, 1, size=n)
        r = (1 - z) / 2
        pts = np.c_[r * np.cos(theta), r * np.sin(theta), z]
    elif label == 4:  # torus
        theta = 2 * math.pi * u
        phi = 2 * math.pi * v
        major, minor = 0.75, 0.28
        pts = np.c_[
            (major + minor * np.cos(phi)) * np.cos(theta),
            (major + minor * np.cos(phi)) * np.sin(theta),
            minor * np.sin(phi),
        ]
    elif label == 5:  # ellipsoid
        theta = 2 * math.pi * u
        phi = np.arccos(2 * v - 1)
        pts = np.c_[1.2 * np.sin(phi) * np.cos(theta), 0.7 * np.sin(phi) * np.sin(theta), 0.45 * np.cos(phi)]
    elif label == 6:  # two joined spheres
        side = rng.choice([-0.45, 0.45], size=n)
        theta = 2 * math.pi * u
        phi = np.arccos(2 * v - 1)
        pts = np.c_[0.65 * np.sin(phi) * np.cos(theta) + side, 0.65 * np.sin(phi) * np.sin(theta), 0.65 * np.cos(phi)]
    else:  # capsule-like cylinder with rounded ends
        theta = 2 * math.pi * u
        z = rng.uniform(-0.8, 0.8, size=n)
        pts = np.c_[0.55 * np.cos(theta), 0.55 * np.sin(theta), z]
        cap = rng.random(n) < 0.35
        phi = np.arccos(rng.random(cap.sum()))
        pts[cap, 0] = 0.55 * np.sin(phi) * np.cos(theta[cap])
        pts[cap, 1] = 0.55 * np.sin(phi) * np.sin(theta[cap])
        pts[cap, 2] = np.sign(rng.normal(size=cap.sum())) * (0.8 + 0.55 * np.cos(phi))

    stretch = rng.uniform(0.85, 1.15, size=3)
    pts = pts * stretch
    angle = rng.uniform(0, 2 * math.pi)
    rot = np.array(
        [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    pts = pts @ rot.T
    pts += rng.normal(scale=0.015, size=pts.shape)
    return _normalize(pts)


def create_dataset(path: str | Path, train_per_class: int = 80, test_per_class: int = 30, n_points: int = 1024, seed: int = 13) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points, labels, splits = [], [], []
    for label in range(len(SHAPE_CLASSES)):
        for i in range(train_per_class + test_per_class):
            split = "train" if i < train_per_class else "test"
            points.append(_sample_shape(label, n_points, _rng(seed + label * 10000 + i)))
            labels.append(label)
            splits.append(split)
    np.savez_compressed(
        path,
        points=np.stack(points).astype("float32"),
        labels=np.asarray(labels, dtype="int64"),
        splits=np.asarray(splits),
        class_names=np.asarray(SHAPE_CLASSES),
    )


def load_or_create(path: str | Path, **kwargs) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        create_dataset(path, **kwargs)
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def view_grid() -> list[tuple[float, float]]:
    yaws = [-60, -36, -12, 12, 36, 60]
    pitches = [-60, -36, -12, 12, 36, 60]
    return [(float(yaw), float(pitch)) for yaw in yaws for pitch in pitches]


def rotate_points(points: np.ndarray, yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    return points @ (rx @ ry).T


def render_points(points: np.ndarray, yaw_deg: float, pitch_deg: float, image_size: int = 96) -> np.ndarray:
    """Render a simple RGB orthographic view with density/depth cues."""
    pts = rotate_points(points, yaw_deg, pitch_deg)
    xy = np.clip((pts[:, :2] + 1.05) / 2.1, 0, 0.999)
    ij = (xy * image_size).astype("int64")
    z = (pts[:, 2] - pts[:, 2].min()) / max(float(np.ptp(pts[:, 2])), 1e-6)
    img = np.zeros((image_size, image_size, 3), dtype="float32")
    for (x, y), depth in zip(ij, z):
        img[image_size - 1 - y, x, 0] = max(img[image_size - 1 - y, x, 0], 1.0)
        img[image_size - 1 - y, x, 1] = max(img[image_size - 1 - y, x, 1], depth)
        img[image_size - 1 - y, x, 2] += 0.08
    img[:, :, 2] = np.clip(img[:, :, 2], 0, 1)
    return img
