#!/bin/bash

CUR_SCRIPT_PATH=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)

# ----------------------------
# Arg parse (only supports --key=value)
#   --ascend_path=/path/to/ascend-toolkit
#   --simulator_name=910B1
# ----------------------------
ASCEND_PATH_ARG=""
SIMULATOR_NAME=""

while [ $# -gt 0 ]; do
  case "$1" in
    --ascend_path=*)
      ASCEND_PATH_ARG="${1#*=}"
      shift
      ;;
    --simulator_name=*)
      SIMULATOR_NAME="${1#*=}"
      shift
      ;;
    -h|--help)
      echo "Usage:"
      echo "  source env.sh --ascend_path=/path/to/ascend-toolkit"
      echo "  source env.sh --ascend_path=/path/to/ascend-toolkit --simulator_name=910B1"
      return 0 2>/dev/null || exit 0
      ;;
    *)
      echo "WARNING: Unknown argument ignored: $1"
      shift
      ;;
  esac
done


# ----------------------------
# Locate pybind11 headers or init submodule
# ----------------------------
if [[ -z "${PYBIND11_INCLUDE_DIR}" ]]; then
  PYBIND11_INCLUDE_DIR=$(python -c "import pybind11; print(pybind11.get_include())" 2>/dev/null)
fi

if [[ -z "${PYBIND11_INCLUDE_DIR}" ]]; then
  if command -v git >/dev/null 2>&1 && [ -d "${CUR_SCRIPT_PATH}/.git" ]; then
    if [ ! -d "${CUR_SCRIPT_PATH}/third_party/pybind11" ]; then
      git submodule update --init --recursive
    fi
  fi
  if [ -d "${CUR_SCRIPT_PATH}/third_party/pybind11/include" ]; then
    PYBIND11_INCLUDE_DIR="${CUR_SCRIPT_PATH}/third_party/pybind11/include"
  fi
fi

if [[ -n "${PYBIND11_INCLUDE_DIR}" ]]; then
  export PYBIND11_INCLUDE_DIR
else
  echo "WARNING: pybind11 headers not found. Install pybind11 or init submodules."
fi

# ----------------------------
# Set Python includes if not already set
# ----------------------------
if [[ -z "${PYTHON_INCLUDES}" ]]; then
  PYTHON_INCLUDES=$(python3-config --includes 2>/dev/null)
  if [[ -z "${PYTHON_INCLUDES}" ]]; then
    PYTHON_INCLUDES=$(python -c "import sysconfig; print('-I'+sysconfig.get_paths()['include'])" 2>/dev/null)
  fi
  if [[ -z "${PYTHON_INCLUDES}" ]]; then
    echo "WARNING: Failed to get Python includes. Please ensure Python dev headers are installed."
  else
    export PYTHON_INCLUDES
  fi
fi

# ----------------------------
# Set Ascend environment variables
# Priority:
# 1) --ascend_path
# 2) ASCEND_TOOLKIT_HOME / ASCEND_CUSTOM_PATH
# 3) /usr/local/Ascend/ascend-toolkit
# ----------------------------
if [[ -z "${ASCEND_TOOLKIT_HOME}" ]]; then
  if [[ -z "${ASCEND_CUSTOM_PATH}" ]]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit" ]; then
      source /usr/local/Ascend/ascend-toolkit/set_env.sh
    fi
  else
    source "${ASCEND_CUSTOM_PATH}/ascend-toolkit/set_env.sh"
  fi
fi

# ----------------------------
# Set additional environment variables
# ----------------------------
if [ -n "${ASCEND_TOOLKIT_HOME}" ]; then
  export ASCEND_PATH="${ASCEND_TOOLKIT_HOME}"
elif [ -n "${ASCEND_PATH_ARG}" ]; then
    export ASCEND_PATH="${ASCEND_PATH_ARG}"
fi

export PYTHONPATH="${CUR_SCRIPT_PATH}:${CUR_SCRIPT_PATH}/python:${PYTHONPATH}"

# ----------------------------
# Simulator mode (explicit flag)
# ----------------------------
if [ -n "${SIMULATOR_NAME}" ]; then
  echo "Enabling simulator mode..."
  export DVM_SOC_NAME="Ascend${SIMULATOR_NAME}"
  export DEVICE_ID=0
  echo "DVM_SOC_NAME: ${DVM_SOC_NAME}"
  echo "Note: For ESL Model mode:"
  echo "      export LD_LIBRARY_PATH=/path/to/your/esl_lib:\$LD_LIBRARY_PATH"
  echo "Note: For regular simulation mode:"
  echo "      export LD_LIBRARY_PATH=\${ASCEND_PATH}/tools/simulator/\${DVM_SOC_NAME}/lib:\$LD_LIBRARY_PATH"
fi

# ----------------------------
# CANN version detect (check ccec exists first)
# ----------------------------
if command -v ccec >/dev/null 2>&1; then
  CCEC_BUILD_DATE=$(ccec --version | head -n 1)
  if [[ ${CCEC_BUILD_DATE:0:10} > "2025-12-00" ]]; then
    export CANN_VER_85=1
    echo "CANN version is 8.5+"
  fi
else
  echo "NOTE: ccec not found, skip CANN version detection"
fi

# ----------------------------
# Optional: Print environment summary
# ----------------------------
echo "Environment summary:"
echo "---------------------------------"
echo "ASCEND_PATH: ${ASCEND_PATH:-Not set}"
echo "SIMULATOR_NAME: ${SIMULATOR_NAME:-Disabled}"
echo "PYBIND11_INCLUDE_DIR: ${PYBIND11_INCLUDE_DIR:-Not set}"
echo "PYTHON_INCLUDES: ${PYTHON_INCLUDES:-Not set}"
echo "PYTHONPATH: ${PYTHONPATH}"
echo "---------------------------------"
