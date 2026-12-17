#!/usr/bin/env bash
set -euo pipefail

export FLEET="${FLEET:-$HOME/ds1214/fleet.conf}"
exec "$HOME/ds1214/pico/ds41f-4xgx10-switchless/engine/server/service.sh" stop "$@"
