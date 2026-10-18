#!/bin/bash
set -e
source /opt/venv/bin/activate
exec python train.py "$@"
