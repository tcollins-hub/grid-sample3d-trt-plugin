if(BUILD_UNIT_TESTS)
    add_subdirectory(unit)
endif()

if(BUILD_INTEGRATION_TESTS)
    add_subdirectory(integration)
endif()

if(BUILD_DEPLOYMENT_TESTS)
    add_subdirectory(deployment)
endif()