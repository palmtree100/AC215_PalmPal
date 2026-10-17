#!/bin/bash
set -e
# Activate the uv-managed virtual environment, then run the collector with any args passed.
source /opt/venv/bin/activate
exec python collect.py "$@"
