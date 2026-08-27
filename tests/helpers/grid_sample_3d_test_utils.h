#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "grid_sample_3d.h"

inline void check_cuda(cudaError_t status, const char* expression, const char* file, int line) {
    if (status != cudaSuccess) {
        std::ostringstream stream;
        stream << file << ':' << line << " CUDA call failed: " << expression << " -> " << cudaGetErrorString(status);
        throw std::runtime_error(stream.str());
    }
}

#define CHECK_CUDA(expression) check_cuda((expression), #expression, __FILE__, __LINE__)

template <typename scalar_t>
struct CudaTypeTraits;

template <>
struct CudaTypeTraits<float> {
    static float from_host(float value) { return value; }
    static float to_host(float value) { return value; }
};

template <>
struct CudaTypeTraits<__half> {
    static __half from_host(float value) { return __float2half(value); }
    static float to_host(__half value) { return __half2float(value); }
};

template <typename scalar_t>
inline scalar_t make_scalar(float value) {
    return CudaTypeTraits<scalar_t>::from_host(value);
}

template <typename scalar_t>
inline float to_float(scalar_t value) {
    return CudaTypeTraits<scalar_t>::to_host(value);
}

template <typename scalar_t>
inline void expect_near(const std::vector<scalar_t>& actual, const std::vector<float>& expected, float tolerance, const std::string& label) {
    assert(actual.size() == expected.size());
    for (std::size_t index = 0; index < actual.size(); ++index) {
        float diff = std::fabs(to_float(actual[index]) - expected[index]);
        if (diff > tolerance) {
            std::ostringstream stream;
            stream << label << " mismatch at index " << index << ": got " << to_float(actual[index]) << " expected " << expected[index] << " diff " << diff;
            throw std::runtime_error(stream.str());
        }
    }
}

inline float reflect_coordinates(float coordinate, int twice_low, int twice_high) {
    if (twice_low == twice_high) {
        return 0.0f;
    }
    float minimum = static_cast<float>(twice_low) / 2.0f;
    float span = static_cast<float>(twice_high - twice_low) / 2.0f;
    coordinate = std::fabs(coordinate - minimum);
    float extra = std::fmod(coordinate, span);
    int flips = static_cast<int>(std::floor(coordinate / span));
    if ((flips % 2) == 0) {
        return extra + minimum;
    }
    return span - extra + minimum;
}

inline float compute_index_cpu(float coord, std::size_t size, GridSample3DPaddingMode padding_mode, bool align_corners) {
    float coordinate;
    if (align_corners) {
        coordinate = ((coord + 1.0f) / 2.0f) * static_cast<float>(size - 1);
    } else {
        coordinate = (((coord + 1.0f) * static_cast<float>(size)) - 1.0f) / 2.0f;
    }

    if (padding_mode == GridSample3DPaddingMode::Border) {
        coordinate = std::min(static_cast<float>(size - 1), std::max(coordinate, 0.0f));
    } else if (padding_mode == GridSample3DPaddingMode::Reflection) {
        if (align_corners) {
            coordinate = reflect_coordinates(coordinate, 0, static_cast<int>(2 * (size - 1)));
        } else {
            coordinate = reflect_coordinates(coordinate, -1, static_cast<int>(2 * size - 1));
        }
        coordinate = std::min(static_cast<float>(size - 1), std::max(coordinate, 0.0f));
    }

    return coordinate;
}

template <typename scalar_t>
inline std::vector<scalar_t> run_grid_sample(
    const std::vector<scalar_t>& input,
    const std::vector<scalar_t>& grid,
    std::size_t N,
    std::size_t C,
    std::size_t D_in,
    std::size_t H_in,
    std::size_t W_in,
    std::size_t D_grid,
    std::size_t H_grid,
    std::size_t W_grid,
    bool align_corners,
    GridSample3DInterpolationMode interpolation_mode,
    GridSample3DPaddingMode padding_mode) {
    std::vector<scalar_t> output(N * C * D_grid * H_grid * W_grid);

    scalar_t* d_input = nullptr;
    scalar_t* d_grid = nullptr;
    scalar_t* d_output = nullptr;

    CHECK_CUDA(cudaMalloc(&d_input, input.size() * sizeof(scalar_t)));
    CHECK_CUDA(cudaMalloc(&d_grid, grid.size() * sizeof(scalar_t)));
    CHECK_CUDA(cudaMalloc(&d_output, output.size() * sizeof(scalar_t)));
    CHECK_CUDA(cudaMemcpy(d_input, input.data(), input.size() * sizeof(scalar_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_grid, grid.data(), grid.size() * sizeof(scalar_t), cudaMemcpyHostToDevice));

    if (grid_sample_3d_cuda<scalar_t>(
            d_input,
            d_grid,
            N,
            C,
            D_in,
            H_in,
            W_in,
            D_grid,
            H_grid,
            W_grid,
            align_corners,
            interpolation_mode,
            padding_mode,
            d_output,
            0) != 0) {
        throw std::runtime_error("grid_sample_3d_cuda returned an error");
    }

    CHECK_CUDA(cudaMemcpy(output.data(), d_output, output.size() * sizeof(scalar_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_grid));
    CHECK_CUDA(cudaFree(d_output));

    return output;
}

inline std::vector<float> make_grid(std::initializer_list<float> values) {
    return std::vector<float>(values);
}