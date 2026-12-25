#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VERUS_CRATE_DIR="${REPO_ROOT}/rust/triad_verus"
VERUS_CRATE_SRC="${VERUS_CRATE_DIR}/src"
VERUS_LIB="${VERUS_CRATE_SRC}/lib.rs"
PARITY_SRC="${VERUS_CRATE_DIR}/parity_check.rs"
GOLDEN_VECTORS="${REPO_ROOT}/results/triad_golden_vectors.json"

# Locate Verus binary (VERUS_BIN, PATH, or default local install path).
if [ -n "${VERUS_BIN:-}" ] && [ -x "${VERUS_BIN}" ]; then
    VERUS_BIN="${VERUS_BIN}"
elif command -v verus >/dev/null 2>&1; then
    VERUS_BIN="$(command -v verus)"
elif [ -x "${HOME}/.local/verus/verus-x86-linux/verus" ]; then
    VERUS_BIN="${HOME}/.local/verus/verus-x86-linux/verus"
else
    echo "ERROR: verus binary not found on PATH or at ${HOME}/.local/verus/verus-x86-linux/verus" >&2
    exit 1
fi
VERUS_DIR="$(cd "$(dirname "${VERUS_BIN}")" && pwd)"

echo "==> Verus binary: ${VERUS_BIN}"
"${VERUS_BIN}" --version

# 1. Verify zero soundness bypass or unsafe tokens inside rust/triad_verus/.
echo "==> Checking rust/triad_verus/ for forbidden proof bypass or unsafe tokens..."
if grep -rnE '(\badmit\s*\(|\bassume\s*\(|external_body|unsafe\s*\{)' "${VERUS_CRATE_SRC}" "${PARITY_SRC}"; then
    echo "ERROR: Forbidden proof bypass or unsafe token detected in ${VERUS_CRATE_DIR}" >&2
    exit 1
fi

for rs_file in "${VERUS_CRATE_SRC}"/*.rs "${PARITY_SRC}"; do
    if ! grep -Fq '#![forbid(unsafe_code)]' "${rs_file}"; then
        echo "ERROR: Missing #![forbid(unsafe_code)] in ${rs_file}" >&2
        exit 1
    fi
done

if [ ! -f "${GOLDEN_VECTORS}" ]; then
    echo "ERROR: Missing golden vector file ${GOLDEN_VECTORS}" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

# 2. Verify AND compile libtriad_verus.rlib from the exact verified exec functions.
echo "==> Running Verus unbounded verification + compilation on rust/triad_verus/src/lib.rs..."
TOTAL_START_NS="$(date +%s%N)"
set +e
VERUS_OUT="$("${VERUS_BIN}" --compile --crate-type=lib --crate-name triad_verus "${VERUS_LIB}" --out-dir "${TMP_DIR}" 2>&1)"
STATUS=$?
set -e
VERIFY_END_NS="$(date +%s%N)"
VERIFY_MS=$(( (VERIFY_END_NS - TOTAL_START_NS) / 1000000 ))

echo "${VERUS_OUT}"

if [ "${STATUS}" -ne 0 ]; then
    echo "ERROR: Verus exited with non-zero status ${STATUS}" >&2
    exit "${STATUS}"
fi

if ! printf '%s\n' "${VERUS_OUT}" | grep -Eq 'verification results:: [0-9]+ verified, 0 errors'; then
    echo "ERROR: Expected 'verification results:: <N> verified, 0 errors' in Verus output" >&2
    exit 1
fi

RLIB_PATH="${TMP_DIR}/libtriad_verus.rlib"
if [ ! -f "${RLIB_PATH}" ]; then
    echo "ERROR: Expected compiled artifact ${RLIB_PATH} not found" >&2
    exit 1
fi

# 3. Compile and execute zero-dependency golden-vector parity runner against libtriad_verus.rlib.
VERUS_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-}"
if [ -z "${VERUS_TOOLCHAIN}" ] && [ -f "${VERUS_DIR}/version.json" ]; then
    VERUS_TOOLCHAIN="$(sed -n 's/.*"toolchain"[[:space:]]*:[[:space:]]*"\([^" ]*\).*/\1/p' "${VERUS_DIR}/version.json" | head -n 1)"
fi

echo "==> Compiling triad_verus parity harness against libtriad_verus.rlib (toolchain: ${VERUS_TOOLCHAIN:-default})..."
PARITY_START_NS="$(date +%s%N)"
if [ -n "${VERUS_TOOLCHAIN}" ]; then
    RUSTUP_TOOLCHAIN="${VERUS_TOOLCHAIN}" rustc \
        --edition=2021 -D warnings \
        "${PARITY_SRC}" \
        --extern "triad_verus=${RLIB_PATH}" \
        -L "dependency=${VERUS_DIR}" \
        -L "${TMP_DIR}" \
        -o "${TMP_DIR}/parity_check"
else
    rustc \
        --edition=2021 -D warnings \
        "${PARITY_SRC}" \
        --extern "triad_verus=${RLIB_PATH}" \
        -L "dependency=${VERUS_DIR}" \
        -L "${TMP_DIR}" \
        -o "${TMP_DIR}/parity_check"
fi

echo "==> Executing compiled triad_verus parity harness against ${GOLDEN_VECTORS}..."
"${TMP_DIR}/parity_check" "${GOLDEN_VECTORS}"
PARITY_END_NS="$(date +%s%N)"
PARITY_MS=$(( (PARITY_END_NS - PARITY_START_NS) / 1000000 ))
TOTAL_MS=$(( (PARITY_END_NS - TOTAL_START_NS) / 1000000 ))

VERIFIED_SUMMARY="$(printf '%s\n' "${VERUS_OUT}" | grep -Eo '[0-9]+ verified, 0 errors' | tail -n 1)"
echo "[PASS] triad_verus (Verus unbounded proofs + compiled parity): ${VERIFIED_SUMMARY}; verify+compile=${VERIFY_MS} ms, parity=${PARITY_MS} ms, total=${TOTAL_MS} ms"
