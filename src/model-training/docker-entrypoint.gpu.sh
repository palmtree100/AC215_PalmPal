#!/bin/bash
# Course "callable container" pattern:
#   no args  -> open a shell (development: poke around inside the image)
#   args     -> run that Python script, e.g. pipeline_train.py --dataset-uri ...
set -euo pipefail
if [[ $# -eq 0 ]]; then
  exec bash
fi
exec python "$@"
