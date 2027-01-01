#!/usr/bin/env bash
set -euo pipefail
git ls-files -z | .venv/bin/python scripts/check_policy.py
