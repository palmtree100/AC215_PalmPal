#!/bin/bash
set -e
# Activate the uv-managed virtual environment, then run the processor.
source /opt/venv/bin/activate
exec python process.py "$@"
