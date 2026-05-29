# Problem Definition

## Research Question

How can a method learn transferable 3D point-cloud representations when labeled 3D data is limited, while keeping pretraining accurate, fast, and small enough for resource-constrained use? The benchmark asks whether a learned point encoder can perform well on standard synthetic and real-world 3D object recognition tasks after self-supervised or cross-modal pretraining.

## Why It Matters

Strong 3D representations are needed for robotics, autonomous systems, mixed reality, and other applications where collecting large labeled 3D datasets is expensive. A good solution should improve downstream recognition without relying on excessive model size or long pretraining schedules.

## Success Criteria

A successful solution should produce high linear-evaluation accuracy on ModelNet40 and ScanObjectNN, transfer from synthetic to real-world scanned objects, and do so under explicit efficiency constraints such as low trainable parameter count, modest per-sample compute, and short pretraining time on a standard single GPU.
