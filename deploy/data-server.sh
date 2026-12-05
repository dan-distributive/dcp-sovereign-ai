#!/bin/bash
# @file    data-server.sh
#          The internal data server: serves work/serve/ (model pieces, training shards, tokenized notes) to the
#          workers. Bind it to a private address only; nothing here should be reachable from outside the network.
#          Usage: deploy/data-server.sh 10.0.0.5 [8000]
# @author  Dan Desjardins
# @date    2026-12-04
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m http.server "${2:-8000}" --bind "${1:?private address to bind}" --directory work/serve
