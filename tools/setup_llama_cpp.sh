#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

COMMIT="e43fe3ba5c48839c749b328a44ea35cd85ce93df"
ROOT_DIR="$(CDPATH= cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${ROOT_DIR}/third_party/llama.cpp"
PATCH="${ROOT_DIR}/patches/llama.cpp-e43fe3b.patch"

# GIT_DIR and the like, or an incomplete .git here, would make git work on another repository and overwrite its files
unset GIT_DIR GIT_COMMON_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY
llama_git() { git -C "${LLAMA_DIR}" --git-dir=.git --work-tree=. "$@"; }

if ! llama_git rev-parse --git-dir > /dev/null 2>&1; then
  git init -q "${LLAMA_DIR}"
fi

# also true after a download that failed half way
if ! llama_git rev-parse -q --verify HEAD > /dev/null; then
  llama_git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git "${COMMIT}"
  llama_git checkout -q FETCH_HEAD
fi

if [[ "$(llama_git rev-parse HEAD)" != "${COMMIT}" ]]; then
  echo "Error: ${LLAMA_DIR} is not at ${COMMIT}" >&2
  exit 1
fi

if ! llama_git apply --reverse --check "${PATCH}" 2> /dev/null && ! llama_git apply "${PATCH}"; then
  echo "Error: ${PATCH} does not fit ${LLAMA_DIR}, which has other changes. Save them if they are yours, remove ${LLAMA_DIR} and run this again." >&2
  exit 1
fi

# the prebuilt UI is a download without a fixed version
cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "${LLAMA_DIR}/build" -j "$(sysctl -n hw.ncpu)" --target llama-cli llama-server llama-bench
