#!/bin/bash
# @file    data-server.sh
#          The internal data server (deploy/data-server.py): serves work/serve/ to the workers. Bind it to a
#          private address only; nothing here should be reachable from outside the network.
#          Usage: deploy/data-server.sh 10.0.0.5 [8000]
# @author  Dan Desjardins
# @date    2026-12-04
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 deploy/data-server.py "${1:?private address to bind}" "${2:-8000}"
