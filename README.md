## Grid Sample 3D TensorRT Plugin

This repository provides a custom TensorRT 11 plugin for 3D `grid_sample`, backed by a CUDA kernel. The test suite is split by responsibility:

- unit tests in `tests/unit/cpp/`
- TensorRT integration tests in `tests/integration/trt/` and `tests/integration/python/`
- deployment tests in `tests/deployment/cpp/` and `tests/deployment/python/`

## Requirements

- CUDA 12 or CUDA 13
- TensorRT 11
- the `TransMorph` conda environment for Python-based tests

## Configure and build

From the repo root:

```shell
conda activate TransMorph
cmake -S . -B build-trt \
	-DTENSORRT_INCLUDE_DIR=/home/tcollins/libs/TensorRT-11.1.0.106/include \
	-DTENSORRT_LIB_DIR=/home/tcollins/miniforge3/envs/TransMorph/lib/python3.11/site-packages/tensorrt_libs
cmake --build build-trt -j$(nproc)
```

## Run tests

Unit tests do not require TensorRT:

```shell
conda activate TransMorph
cmake -S . -B build-unit -DBUILD_PLUGIN=OFF -DBUILD_INTEGRATION_TESTS=OFF -DBUILD_DEPLOYMENT_TESTS=OFF
cmake --build build-unit -j$(nproc)
ctest --test-dir build-unit --output-on-failure -R '^unit\.grid_sample3d\.'
```

TensorRT integration and deployment checks:

```shell
conda activate TransMorph
ctest --test-dir build-trt --output-on-failure -R '^integration\.(trt|python)\.grid_sample3d_plugin$|^deployment\.(cpp|python)\.load_plugin$'
```

## Python consumer path

The Python tests load the built shared library from `build-trt/libgrid_sample_3d_plugin.so` and verify the plugin against `torch.nn.functional.grid_sample` for the supported matrix.

## Notes

- The build defaults to the current machine's CUDA architecture when `CMAKE_CUDA_ARCHITECTURES` is unset.
- TensorRT library lookup falls back to versioned `libnvinfer.so.*` and `libnvinfer_plugin.so.*` files because the pip wheels do not ship unversioned symlinks.