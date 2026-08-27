# Grid Sample 3D Test Implementation Spec

## Purpose

This repository implements a custom TensorRT plugin for 3D `grid_sample`, backed by a CUDA kernel.

The test suite must be organized by responsibility, not by language, and it must stay forward-compatible with a future ONNX Runtime CUDA backend.

## Scope

The implementation should be validated in three separate layers:

1. Unit tests for the CUDA/C++ sampling logic only.
2. Integration tests for the TensorRT plugin interface and engine execution only.
3. Deployment tests for packaging, loading, and runtime-environment behavior only.

Python may be used in any layer, but every test must have one clear responsibility and one clear failure mode.

## Supported Runtime Matrix

The current test and deployment scope is intentionally bounded:

- TensorRT 11 only for the current plan.
- CUDA 12 or CUDA 13 only for the current plan.
- Older TensorRT/CUDA combinations are out of scope.
- Future TensorRT or CUDA releases will require revisiting this section.
- Test coverage should only target the supported version pairs that are intended to ship.

## Layer Boundaries

- Unit layer must not import or instantiate TensorRT.
- Integration layer may use TensorRT and PyTorch, but should not duplicate low-level kernel math checks except where needed for plugin execution parity.
- Deployment layer should validate artifact loading and environment wiring, not numerical correctness.
- The unit matrix must remain backend-neutral so a future ONNX Runtime CUDA adapter can reuse the same kernel cases.

## Required Directory Layout

- `tests/unit/cpp/` for C++/CUDA unit tests.
- `tests/unit/cpp/fixtures/` for tiny deterministic kernel goldens.
- `tests/integration/trt/` for TensorRT plugin contract and engine tests.
- `tests/integration/python/` for Python orchestration and parity tests.
- `tests/deployment/cpp/` for native C++ load/link validation.
- `tests/deployment/python/` for PyTorch-in-conda validation.
- `tests/fixtures/` for shared deterministic tensor/grid fixtures.
- `tests/helpers/` for shared utilities used by tests.
- `tests/scripts/` for env bootstrap or activation helpers.

## Implementation Targets

- Replace or wrap the current `test/test.cpp` as unit-only tests under `tests/unit/cpp/`.
- Move the current `test/test_grid_sample3d_plugin.py` into `tests/integration/python/` and make it a TensorRT parity/integration test rather than a single smoke script.
- Add a separate integration target for plugin lifecycle, serialization, and engine execution.
- Add deployment tests for both the native C++ consumer path and the PyTorch-in-conda consumer path.

## Unit Test Scope

The unit layer should validate the following directly against `grid_sample_3d_cuda` and helper math:

- `Bilinear` interpolation.
- `Nearest` interpolation.
- `Zeros`, `Border`, and `Reflection` padding.
- `align_corners = false` and `align_corners = true`.
- Single-channel and multi-channel inputs.
- Batch size 1 and batch size > 1.
- Singleton depth, height, and width cases.
- Non-cubic tensor shapes.
- Exact edge coordinates and coordinates slightly outside `[-1, 1]`.
- Nearest-mode rounding thresholds.

The unit layer must include at least one regression case that would fail if multi-channel nearest indexing is broken.

## Integration Test Scope

The TensorRT integration layer should validate:

- plugin field parsing from `interpolation_mode`, `padding_mode`, and `align_corners`.
- `supportsFormatCombination`.
- `getOutputDimensions`.
- `getOutputDataType`.
- `clone`.
- `serialize` and `deserializePlugin`.
- explicit-batch engine build and execution.
- float32 and float16 execution paths where supported.

The Python integration layer should:

- build or load a TensorRT engine.
- execute the plugin end-to-end.
- compare outputs against `torch.nn.functional.grid_sample` for the supported matrix.
- keep assertions at the plugin boundary, not the raw kernel boundary.

## Deployment Test Scope

The deployment layer should validate two concrete runtime use cases:

- a C++ application that links or loads the built shared library directly.
- a PyTorch application that uses the plugin from a conda-managed Python environment.

The deployment layer should also validate:

- the built shared library can be loaded.
- runtime dependencies resolve in the intended environment.
- optional environment bootstrap or activation works when needed.
- packaging-oriented checks are separated from correctness checks.

## Mandatory Test Matrix

The final suite must cover:

- single-channel and multi-channel tensors.
- batch size 1 and batch size > 1.
- singleton dimensions for D, H, and W.
- non-cubic tensor shapes.
- `Bilinear` and `Nearest`.
- `Zeros`, `Border`, and `Reflection`.
- `align_corners` true and false.
- exact boundaries, just-outside-boundary coordinates, and rounding-edge coordinates.
- float32 always, float16 where the environment supports it.

## Concrete Regression Cases

1. Multi-channel nearest regression: construct a tensor where each channel has a distinct expected value and confirm all channels are sampled correctly.
2. Border/reflection regression: sample at exact boundary and one-step-outside coordinates for each padding mode and compare against analytical expected values.
3. Degenerate-dimension regression: use a size-1 axis and verify the output is stable and not out-of-bounds.
4. Serialization regression: serialize a plugin, deserialize it, and confirm the configuration matches exactly.
5. Engine regression: build and execute an explicit-batch network using the plugin and confirm parity with the expected reference.

## Suggested File Map

- `tests/unit/cpp/test_grid_sample3d_kernel.cpp` — direct CUDA/C++ kernel assertions.
- `tests/unit/cpp/test_grid_sample3d_boundary.cpp` — boundary and reflection cases.
- `tests/integration/trt/test_grid_sample3d_plugin.cpp` — plugin contract and serialization tests.
- `tests/integration/python/test_grid_sample3d_plugin.py` — Python parity and engine orchestration.
- `tests/deployment/cpp/test_load_plugin.cpp` — shared-library load and dependency checks for the native consumer path.
- `tests/deployment/python/test_load_plugin.py` — shared-library load and dependency checks for the PyTorch-in-conda path.
- `tests/scripts/bootstrap_test_env.sh` or `.py` — optional environment bootstrap.
- `tests/helpers/` — shared fixture and utility code.
- `test/CMakeLists.txt` — should be replaced or reworked to expose the new layers cleanly.
- `CMakeLists.txt` — should gate unit, integration, and deployment targets independently.
- `README.md` — should document how to run each layer and both deployment cases.

## Build and Run Model

- Unit tests must run with CUDA available and without TensorRT headers or libraries.
- Integration tests require TensorRT 11 and GPU access on supported CUDA 12 or CUDA 13 environments.
- Deployment tests are optional or separately gated.
- Each layer must have a distinct CTest target or equivalent runner.
- The README must document how to run each layer separately.

## Step-by-Step Implementation Order

1. Create the new test directory structure and decide which current test code moves into each layer.
2. Refactor the current C++ harness into a pure unit-test target.
3. Split plugin-specific TensorRT checks into their own integration target.
4. Add deterministic analytical unit cases for boundaries, reflection, and nearest rounding.
5. Expand Python into a parameterized parity suite against PyTorch.
6. Add deployment tests for both the native C++ and PyTorch-in-conda runtime cases.
7. Wire the layers into CMake/CTest and update the README.
8. Add the regression cases listed above and confirm each one fails if the related bug is reintroduced.

## Acceptance Criteria

- A reader can infer the test responsibility from the folder path.
- Kernel math tests can run without TensorRT.
- TensorRT tests only fail for TensorRT/plugin issues, not kernel-only math bugs.
- Deployment tests are isolated from correctness tests.
- The suite includes a nearest multi-channel regression.
- The suite includes boundary/reflection regression coverage.
- The suite includes serialization/deserialization coverage.
- The suite includes explicit engine execution coverage.
- Both deployment use cases are explicitly covered.
- The suite stays usable when a future ONNX Runtime CUDA backend is added.

## Verification Checklist

1. Run the unit layer in a CUDA-capable environment without TensorRT.
2. Run the TensorRT integration layer in a GPU-enabled environment with the required TensorRT 11 and CUDA 12/13 runtime libraries.
3. Run the deployment layer in a fresh or isolated environment and confirm both the C++ and PyTorch consumer checks behave as expected.
4. Confirm the known regression cases fail on the current implementation if the bugs are still present.
5. Confirm the README matches the actual folder and target layout.

## Design Decisions

- Prefer deterministic, small, high-signal cases over broad randomized fuzzing.
- Keep kernel correctness and plugin contract testing separate.
- Keep deployment and environment bootstrap separate from correctness validation.
- Use Python only where it improves parity or orchestration; do not require it for kernel unit tests.