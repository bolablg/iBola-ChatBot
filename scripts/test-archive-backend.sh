#!/usr/bin/env bash
# Native local R2/SQLite controls, with no hosted bindings or deployment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../deploy/r2-archive"
export WRANGLER_SEND_METRICS=false

if [ -L node_modules ]; then
  echo "Refusing to replace linked node_modules; use a clean checkout."
  exit 1
fi
npm ci --no-audit --no-fund
npm run typecheck
npm test
npm audit --audit-level=moderate --registry=https://registry.npmjs.org
