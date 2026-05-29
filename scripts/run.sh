#!/bin/bash
# Core reproduction run: input-independent baseline, then the scaled
# paper-matching CrossJEPA DINOv2/ModelNet40 configuration.

set -e

cd /home/user

bash scripts/baseline.sh
bash scripts/method.sh
