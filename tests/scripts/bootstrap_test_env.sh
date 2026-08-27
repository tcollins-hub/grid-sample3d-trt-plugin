#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "Please activate the TransMorph conda environment first."
    exit 1
fi

if [[ "${CONDA_PREFIX}" != "/home/tcollins/miniforge3/envs/TransMorph" ]]; then
    echo "This project expects the TransMorph environment at /home/tcollins/miniforge3/envs/TransMorph."
    exit 1
fi

echo "TransMorph environment is active: ${CONDA_PREFIX}"