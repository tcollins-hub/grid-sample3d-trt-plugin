find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(
    NAME deployment.python.load_plugin
    COMMAND ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/test_load_plugin.py
)

set_tests_properties(deployment.python.load_plugin PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")