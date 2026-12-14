#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

ROOT_DIR="$(CDPATH= cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREVEC_PACK="${PREVEC_PACK:-${ROOT_DIR}/prevec_pack}"

usage() {
  cat <<EOF
Usage:
  $0 --gguf <model-bf16.gguf> --out <output.pvx> [--split 8+4|6+6]
  $0 --verify <model.pvx> --gguf <model-bf16.gguf>
EOF
}

VERIFY_PVX=""
GGUF=""
OUT_PVX=""
SPLIT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --verify|--gguf|--out|--split)
      if [[ -z "${2:-}" || "$2" == --* ]]; then
        echo "Missing value for $1" >&2
        usage >&2
        exit 1
      fi
      case "$1" in
        --verify) VERIFY_PVX="$2" ;;
        --gguf)   GGUF="$2" ;;
        --out)    OUT_PVX="$2" ;;
        --split)  SPLIT="$2" ;;
      esac
      shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    *)          echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ -n "${VERIFY_PVX}" ]]; then
  if [[ -z "${GGUF}" || -n "${OUT_PVX}" || -n "${SPLIT}" ]]; then
    usage >&2
    exit 1
  fi
elif [[ -z "${OUT_PVX}" || -z "${GGUF}" ]]; then
  usage >&2
  exit 1
fi

if [[ ! -x "${PREVEC_PACK}" ]]; then
  echo "Error: ${PREVEC_PACK} not found. Build it with: make prevec_pack" >&2
  exit 1
fi

if [[ -n "${VERIFY_PVX}" ]]; then
  exec "${PREVEC_PACK}" --verify "${GGUF}" "${VERIFY_PVX}"
fi

exec "${PREVEC_PACK}" --split "${SPLIT:-8+4}" "${GGUF}" "${OUT_PVX}"
