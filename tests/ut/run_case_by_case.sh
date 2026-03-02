#!/usr/bin/env bash
set -u -o pipefail

usage() {
  cat <<'EOF'
Usage:
  tests/ut/run_case_by_case.sh [options] [target] [-- pytest_run_args]

Description:
  1) Use pytest collect mode to get all test nodeid under target
  2) Run each case separately: pytest <nodeid>

Options:
  -t, --target PATH     Collect target (default: tests/ut)
  -k EXPR               Pytest -k filter (used only for collecting nodeid)
  -m EXPR               Pytest -m marker filter (used only for collecting nodeid)
  --list-only           Only print all single-case commands, do not execute
  --stop-on-fail        Stop immediately when one case fails
  -h, --help            Show this help

Examples:
  tests/ut/run_case_by_case.sh
  tests/ut/run_case_by_case.sh -t tests/ut/test_broadcast.py
  tests/ut/run_case_by_case.sh -k broadcast -- -s -q
  tests/ut/run_case_by_case.sh --list-only tests/ut/test_broadcast.py
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MERGED_PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"

TARGET="tests/ut"
K_EXPR=""
M_EXPR=""
LIST_ONLY=0
STOP_ON_FAIL=0
TARGET_SET=0
declare -a RUN_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--target)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; usage; exit 2; }
      TARGET="$2"
      TARGET_SET=1
      shift 2
      ;;
    -k)
      [[ $# -ge 2 ]] || { echo "Missing value for -k" >&2; usage; exit 2; }
      K_EXPR="$2"
      shift 2
      ;;
    -m)
      [[ $# -ge 2 ]] || { echo "Missing value for -m" >&2; usage; exit 2; }
      M_EXPR="$2"
      shift 2
      ;;
    --list-only)
      LIST_ONLY=1
      shift
      ;;
    --stop-on-fail)
      STOP_ON_FAIL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      RUN_ARGS+=("$@")
      break
      ;;
    -*)
      RUN_ARGS+=("$1")
      shift
      ;;
    *)
      if [[ "${TARGET_SET}" -eq 0 ]]; then
        TARGET="$1"
        TARGET_SET=1
      else
        RUN_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

COLLECT_OUT="$(mktemp)"
trap 'rm -f "${COLLECT_OUT}"' EXIT

COLLECT_CMD=(pytest --collect-only -q "${TARGET}")
if [[ -n "${K_EXPR}" ]]; then
  COLLECT_CMD+=(-k "${K_EXPR}")
fi
if [[ -n "${M_EXPR}" ]]; then
  COLLECT_CMD+=(-m "${M_EXPR}")
fi

(
  cd "${REPO_ROOT}" || exit 1
  PYTHONPATH="${MERGED_PYTHONPATH}" "${COLLECT_CMD[@]}" >"${COLLECT_OUT}" 2>&1
)
COLLECT_STATUS=$?

mapfile -t NODEIDS < <(
  awk '
    /^\s*$/ {next}
    /^=+/ {next}
    /^collected / {next}
    /^warnings summary/ {next}
    /^short test summary info/ {next}
    /^ERROR / {next}
    /^FAILED / {next}
    /^INTERNALERROR/ {next}
    /^Traceback / {next}
    /^[[:space:]]/ {next}
    {
      line=$0
      sub(/\r$/, "", line)
      if (index(line, "::") > 0 && !seen[line]++) {
        print line
      }
    }
  ' "${COLLECT_OUT}"
)

if [[ ${#NODEIDS[@]} -eq 0 ]]; then
  echo "No test nodeid collected from target: ${TARGET}" >&2
  cat "${COLLECT_OUT}" >&2
  exit 1
fi

if [[ ${COLLECT_STATUS} -ne 0 ]]; then
  echo "Warning: collect step returned non-zero (${COLLECT_STATUS}), but nodeid were found." >&2
  echo "Please check collect output below if needed:" >&2
  cat "${COLLECT_OUT}" >&2
fi

TARGET_BASE="${TARGET}"
if [[ ! -d "${REPO_ROOT}/${TARGET_BASE}" ]]; then
  TARGET_BASE="$(dirname "${TARGET}")"
fi
TARGET_BASE="${TARGET_BASE#./}"
if [[ "${TARGET_BASE}" == "." ]]; then
  TARGET_BASE=""
fi

declare -a NORMALIZED_NODEIDS=()
for raw_nodeid in "${NODEIDS[@]}"; do
  node_path="${raw_nodeid%%::*}"
  node_suffix="${raw_nodeid#${node_path}}"
  normalized_nodeid="${raw_nodeid}"

  # Collected nodeid can be relative to tests/ut pytest root, e.g. test_x.py::case[param].
  # Prefix target base to ensure it's runnable from repo root.
  if [[ "${node_path}" != /* && "${node_path}" != */* && -n "${TARGET_BASE}" ]]; then
    normalized_nodeid="${TARGET_BASE}/${node_path}${node_suffix}"
  elif [[ "${node_path}" != /* && -n "${TARGET_BASE}" && -f "${REPO_ROOT}/${TARGET_BASE}/${node_path}" ]]; then
    normalized_nodeid="${TARGET_BASE}/${node_path}${node_suffix}"
  fi

  NORMALIZED_NODEIDS+=("${normalized_nodeid}")
done
NODEIDS=("${NORMALIZED_NODEIDS[@]}")

TOTAL=${#NODEIDS[@]}
echo "Collected ${TOTAL} test case(s) from ${TARGET}"

if [[ "${LIST_ONLY}" -eq 1 ]]; then
  for nodeid in "${NODEIDS[@]}"; do
    printf 'pytest %q' "${nodeid}"
    if [[ ${#RUN_ARGS[@]} -gt 0 ]]; then
      for arg in "${RUN_ARGS[@]}"; do
        printf ' %q' "${arg}"
      done
    fi
    printf '\n'
  done
  exit 0
fi

PASSED=0
FAILED=0
declare -a FAILED_NODEIDS=()

for i in "${!NODEIDS[@]}"; do
  nodeid="${NODEIDS[$i]}"
  index=$((i + 1))

  printf '\n[%d/%d] pytest %q' "${index}" "${TOTAL}" "${nodeid}"
  if [[ ${#RUN_ARGS[@]} -gt 0 ]]; then
    for arg in "${RUN_ARGS[@]}"; do
      printf ' %q' "${arg}"
    done
  fi
  printf '\n'

  if (
    cd "${REPO_ROOT}" || exit 1
    PYTHONPATH="${MERGED_PYTHONPATH}" pytest "${nodeid}" "${RUN_ARGS[@]}"
  ); then
    PASSED=$((PASSED + 1))
  else
    FAILED=$((FAILED + 1))
    FAILED_NODEIDS+=("${nodeid}")
    if [[ "${STOP_ON_FAIL}" -eq 1 ]]; then
      break
    fi
  fi
done

echo
echo "Finished. passed=${PASSED}, failed=${FAILED}, total=${TOTAL}"

if [[ "${FAILED}" -gt 0 ]]; then
  echo "Failed case(s):"
  for nodeid in "${FAILED_NODEIDS[@]}"; do
    printf '  - %s\n' "${nodeid}"
  done
  exit 1
fi

exit 0
