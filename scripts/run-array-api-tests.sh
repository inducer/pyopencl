#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
REPO_DIR=$(cd -- "${SCRIPT_DIR}/.." &> /dev/null && pwd)

# 1. Determine test directory (defaults to /tmp/array-api-tests or $TMPDIR)
DEFAULT_TMP="/tmp"
if [[ -d "/tmp/pyopencl-array-api-tests" ]]; then
    DEFAULT_TMP="/tmp/pyopencl-array-api-tests"
fi
TESTS_DIR="${ARRAY_API_TESTS_DIR:-${TMPDIR:-$DEFAULT_TMP}/array-api-tests}"

# 2. Clone or ensure submodules are present without redownloading unnecessarily
# If array-api/spec already exists, the repository and submodules are complete
if [[ ! -d "${TESTS_DIR}/array-api/spec" ]]; then
    if [[ ! -d "${TESTS_DIR}/.git" ]]; then
        echo "Cloning array-api-tests into ${TESTS_DIR}..."
        git clone --depth 1 --recurse-submodules --shallow-submodules \
            https://github.com/data-apis/array-api-tests.git "${TESTS_DIR}"
    else
        echo "Updating submodules in ${TESTS_DIR}..."
        git -C "${TESTS_DIR}" submodule update --init --recursive --depth 1
    fi
fi

# 3. Configure environment variables
export ARRAY_API_TESTS_MODULE="pyopencl.array_api"
export ARRAY_API_TESTS_VERSION="2025.12"

if [[ -z "${PYOPENCL_TEST:-}" ]]; then
    export PYOPENCL_TEST="portable:cpu"
fi

# 4. Use the caller's active Python interpreter
PYTHON="${PYTHON:-python3}"

# Only set PYTHONPATH if pyopencl is not already importable in the active environment
if ! "${PYTHON}" -c "import pyopencl" 2>/dev/null; then
    export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
fi

# 5. Run tests with caller's pytest
XFAILS_FILE="${REPO_DIR}/scripts/array-api-tests.xfails.txt"
PYTEST_ARGS=(--sw -v -s --disable-extension linalg fft)

cd "${TESTS_DIR}"
echo "Running Array API tests from ${TESTS_DIR}..."

if [[ -f "${XFAILS_FILE}" ]]; then
    cp "${XFAILS_FILE}" "${TESTS_DIR}/pyopencl-array-api.xfails.txt"
    PYTEST_ARGS+=(--xfails-file "${TESTS_DIR}/pyopencl-array-api.xfails.txt")
fi

exec "${PYTHON}" -m pytest "${PYTEST_ARGS[@]}" "$@"
