add_executable(test_grid_sample3d_plugin
    test_grid_sample3d_plugin.cpp
)

target_include_directories(test_grid_sample3d_plugin PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../src"
    ${CUDAToolkit_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
)

target_link_libraries(test_grid_sample3d_plugin PRIVATE
    ${PROJECT_NAME}
    ${NVINFER_LIBRARY}
    ${NVINFER_PLUGIN_LIBRARY}
    CUDA::cudart
    dl
)

add_test(NAME integration.trt.grid_sample3d_plugin COMMAND test_grid_sample3d_plugin)
set_tests_properties(integration.trt.grid_sample3d_plugin PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")