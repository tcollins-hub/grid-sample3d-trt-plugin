find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(
    NAME integration.python.grid_sample3d_plugin
    COMMAND ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/test_grid_sample3d_plugin.py
)

set_tests_properties(integration.python.grid_sample3d_plugin PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")