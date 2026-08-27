#include <iostream>
#include <vector>

#include "grid_sample_3d_test_utils.h"

namespace {

bool test_nearest_multi_channel_regression() {
    const std::size_t N = 1;
    const std::size_t C = 3;
    const std::size_t D_in = 2;
    const std::size_t H_in = 2;
    const std::size_t W_in = 2;
    const std::size_t D_grid = 1;
    const std::size_t H_grid = 1;
    const std::size_t W_grid = 2;

    std::vector<float> input = {
        10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f, 17.f,
        110.f, 111.f, 112.f, 113.f, 114.f, 115.f, 116.f, 117.f,
        210.f, 211.f, 212.f, 213.f, 214.f, 215.f, 216.f, 217.f,
    };
    std::vector<float> grid = {
        -1.f, -1.f, -1.f,
         1.f,  1.f,  1.f,
    };

    auto output = run_grid_sample<float>(
        input,
        grid,
        N,
        C,
        D_in,
        H_in,
        W_in,
        D_grid,
        H_grid,
        W_grid,
        true,
        GridSample3DInterpolationMode::Nearest,
        GridSample3DPaddingMode::Border);

    expect_near(output, {10.f, 17.f, 110.f, 117.f, 210.f, 217.f}, 0.0f, "nearest multi-channel regression");
    return true;
}

bool test_bilinear_align_corners_variants() {
    const std::size_t N = 1;
    const std::size_t C = 1;
    const std::size_t D_in = 2;
    const std::size_t H_in = 2;
    const std::size_t W_in = 2;
    const std::size_t D_grid = 1;
    const std::size_t H_grid = 1;
    const std::size_t W_grid = 2;

    std::vector<float> input = {0.f, 1.f, 10.f, 11.f, 100.f, 101.f, 110.f, 111.f};
    std::vector<float> grid = {
        -1.f, -1.f, -1.f,
         0.f,  0.f,  0.f,
    };

    auto output_align = run_grid_sample<float>(
        input,
        grid,
        N,
        C,
        D_in,
        H_in,
        W_in,
        D_grid,
        H_grid,
        W_grid,
        true,
        GridSample3DInterpolationMode::Bilinear,
        GridSample3DPaddingMode::Zeros);

    auto output_no_align = run_grid_sample<float>(
        input,
        grid,
        N,
        C,
        D_in,
        H_in,
        W_in,
        D_grid,
        H_grid,
        W_grid,
        false,
        GridSample3DInterpolationMode::Bilinear,
        GridSample3DPaddingMode::Zeros);

    expect_near(output_align, {0.f, 55.5f}, 1e-5f, "bilinear align_corners=true");
    expect_near(output_no_align, {0.f, 55.5f}, 1e-5f, "bilinear align_corners=false");
    return true;
}

bool test_nearest_rounding_thresholds() {
    const std::size_t N = 1;
    const std::size_t C = 1;
    const std::size_t D_in = 1;
    const std::size_t H_in = 1;
    const std::size_t W_in = 2;
    const std::size_t D_grid = 1;
    const std::size_t H_grid = 1;
    const std::size_t W_grid = 2;

    std::vector<float> input = {3.f, 7.f};
    std::vector<float> grid = {
        -0.02f, 0.f, 0.f,
         0.02f, 0.f, 0.f,
    };

    auto output = run_grid_sample<float>(
        input,
        grid,
        N,
        C,
        D_in,
        H_in,
        W_in,
        D_grid,
        H_grid,
        W_grid,
        true,
        GridSample3DInterpolationMode::Nearest,
        GridSample3DPaddingMode::Border);

    expect_near(output, {3.f, 7.f}, 0.0f, "nearest rounding thresholds");
    return true;
}

} // namespace

int main() {
    try {
        test_nearest_multi_channel_regression();
        test_bilinear_align_corners_variants();
        test_nearest_rounding_thresholds();
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }

    std::cout << "test_grid_sample3d_kernel passed" << std::endl;
    return 0;
}