#!/usr/bin/env bash
# Trains every architecture and keeps the best checkpoint of each in pretrained/<type>/.
set -euo pipefail

cd "$(dirname "$0")/.."
cargo build --release

run() {
  echo "=== training $1 (steps: $2) ==="
  ./target/release/makemorers --type "$1" --max-steps "$2" --work-dir "pretrained/$1" | tail -60
}

run bigram      4000
run mlp         8000
run bow         6000
run rnn         6000
run gru         6000
run transformer 8000
