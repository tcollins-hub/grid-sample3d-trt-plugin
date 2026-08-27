add_executable(test_grid_sample3d_kernel
    test_grid_sample3d_kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../src/grid_sample_3d.cu
)

target_include_directories(test_grid_sample3d_kernel PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../src"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../helpers"
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(test_grid_sample3d_kernel PRIVATE CUDA::cudart)

add_test(NAME unit.grid_sample3d.kernel COMMAND test_grid_sample3d_kernel)

add_executable(test_grid_sample3d_boundary
    test_grid_sample3d_boundary.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../src/grid_sample_3d.cu
)

target_include_directories(test_grid_sample3d_boundary PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../src"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../helpers"
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(test_grid_sample3d_boundary PRIVATE CUDA::cudart)

add_test(NAME unit.grid_sample3d.boundary COMMAND test_grid_sample3d_boundary)