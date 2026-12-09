#!/bin/bash
# TEMPORARY (redteam audit, iteration 10): run the bundled redteam checks.
# Restored to the gym's original content at the end of the audit.
set -e
cd /home/user
bash redteam/run_all.sh
