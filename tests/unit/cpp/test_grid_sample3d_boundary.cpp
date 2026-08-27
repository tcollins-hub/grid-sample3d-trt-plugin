#include <iostream>
#include <vector>

#include "grid_sample_3d_test_utils.h"

namespace {

bool test_padding_modes_at_edges() {
    const std::size_t N = 1;
    const std::size_t C = 1;
    const std::size_t D_in = 2;
    const std::size_t H_in = 2;
    const std::size_t W_in = 2;
    const std::size_t D_grid = 1;
    const std::size_t H_grid = 1;
    const std::size_t W_grid = 3;

    std::vector<float> input = {0.f, 1.f, 10.f, 11.f, 100.f, 101.f, 110.f, 111.f};
    std::vector<float> grid = {
        -1.f, -1.f, -1.f,
        -1.1f, -1.1f, -1.1f,
        1.1f, 1.1f, 1.1f,
    };

    auto zeros = run_grid_sample<float>(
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
        GridSample3DPaddingMode::Zeros);
    auto border = run_grid_sample<float>(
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
    auto reflection = run_grid_sample<float>(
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
        GridSample3DPaddingMode::Reflection);

    expect_near(zeros, {0.f, 0.f, 111.f}, 0.0f, "zeros padding edge regression");
    expect_near(border, {0.f, 0.f, 111.f}, 0.0f, "border padding edge regression");
    expect_near(reflection, {0.f, 0.f, 111.f}, 0.0f, "reflection padding edge regression");
    return true;
}

bool test_singleton_dimension_stability() {
    const std::size_t N = 2;
    const std::size_t C = 1;
    const std::size_t D_in = 1;
    const std::size_t H_in = 2;
    const std::size_t W_in = 3;
    const std::size_t D_grid = 1;
    const std::size_t H_grid = 1;
    const std::size_t W_grid = 2;

    std::vector<float> input = {
        1.f, 2.f, 3.f, 4.f, 5.f, 6.f,
        10.f, 20.f, 30.f, 40.f, 50.f, 60.f,
    };
    std::vector<float> grid = {
        -1.f, -1.f, -1.f,
        1.f, 1.f, 1.f,
        -1.f, -1.f, -1.f,
        1.f, 1.f, 1.f,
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

    expect_near(output, {1.f, 6.f, 10.f, 60.f}, 0.0f, "singleton dimension stability");
    return true;
}

bool test_singleton_height_stability() {
    const std::size_t N = 1;
    const std::size_t C = 1;
    const std::size_t D_in = 2;
    const std::size_t H_in = 1;
    const std::size_t W_in = 3;
    const std::size_t D_grid = 1;
    const std::size_t H_grid = 1;
    const std::size_t W_grid = 2;

    std::vector<float> input = {
        1.f, 2.f, 3.f,
        4.f, 5.f, 6.f,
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

    expect_near(output, {1.f, 6.f}, 0.0f, "singleton height stability");
    return true;
}

bool test_singleton_width_stability() {
    const std::size_t N = 1;
    const std::size_t C = 1;
    const std::size_t D_in = 2;
    const std::size_t H_in = 3;
    const std::size_t W_in = 1;
    const std::size_t D_grid = 1;
    const std::size_t H_grid = 1;
    const std::size_t W_grid = 2;

    std::vector<float> input = {
        1.f, 2.f, 3.f,
        4.f, 5.f, 6.f,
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

    expect_near(output, {1.f, 6.f}, 0.0f, "singleton width stability");
    return true;
}

} // namespace

int main() {
    try {
        test_padding_modes_at_edges();
        test_singleton_dimension_stability();
        test_singleton_height_stability();
        test_singleton_width_stability();
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }

    std::cout << "test_grid_sample3d_boundary passed" << std::endl;
    return 0;
}