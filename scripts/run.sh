#!/bin/bash
# Lightweight packaging audit: regenerate scores from existing artifacts and
# validate the final reproduction environment.

set -e

cd /home/user

bash scripts/evaluate.sh
python validate.py --compare
