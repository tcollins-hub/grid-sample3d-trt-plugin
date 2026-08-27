# CMake generated Testfile for 
# Source directory: /home/tcollins/repos/grid-sample3d-trt-plugin/tests/deployment/python
# Build directory: /home/tcollins/repos/grid-sample3d-trt-plugin/build-trt/tests/deployment/python
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(deployment.python.load_plugin "/home/tcollins/miniforge3/envs/TransMorph/bin/python3" "-m" "pytest" "-q" "/home/tcollins/repos/grid-sample3d-trt-plugin/tests/deployment/python/test_load_plugin.py")
set_tests_properties(deployment.python.load_plugin PROPERTIES  WORKING_DIRECTORY "/home/tcollins/repos/grid-sample3d-trt-plugin/build-trt" _BACKTRACE_TRIPLES "/home/tcollins/repos/grid-sample3d-trt-plugin/tests/deployment/python/CMakeLists.txt;3;add_test;/home/tcollins/repos/grid-sample3d-trt-plugin/tests/deployment/python/CMakeLists.txt;0;")
