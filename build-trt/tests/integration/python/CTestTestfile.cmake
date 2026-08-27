# CMake generated Testfile for 
# Source directory: /home/tcollins/repos/grid-sample3d-trt-plugin/tests/integration/python
# Build directory: /home/tcollins/repos/grid-sample3d-trt-plugin/build-trt/tests/integration/python
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(integration.python.grid_sample3d_plugin "/home/tcollins/miniforge3/envs/TransMorph/bin/python3" "-m" "pytest" "-q" "/home/tcollins/repos/grid-sample3d-trt-plugin/tests/integration/python/test_grid_sample3d_plugin.py")
set_tests_properties(integration.python.grid_sample3d_plugin PROPERTIES  WORKING_DIRECTORY "/home/tcollins/repos/grid-sample3d-trt-plugin/build-trt" _BACKTRACE_TRIPLES "/home/tcollins/repos/grid-sample3d-trt-plugin/tests/integration/python/CMakeLists.txt;3;add_test;/home/tcollins/repos/grid-sample3d-trt-plugin/tests/integration/python/CMakeLists.txt;0;")
