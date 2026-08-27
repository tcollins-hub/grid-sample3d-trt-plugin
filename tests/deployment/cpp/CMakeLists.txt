add_executable(test_load_plugin
    test_load_plugin.cpp
)

target_include_directories(test_load_plugin PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../src"
    ${TENSORRT_INCLUDE_DIR}
)

target_link_libraries(test_load_plugin PRIVATE
    ${PROJECT_NAME}
    ${NVINFER_LIBRARY}
    ${NVINFER_PLUGIN_LIBRARY}
    dl
)

add_test(NAME deployment.cpp.load_plugin COMMAND test_load_plugin)
set_tests_properties(deployment.cpp.load_plugin PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")