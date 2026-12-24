cmake_minimum_required(VERSION 3.15...4.10)
project(cavlc2cabac VERSION 0.1.0 LANGUAGES CXX)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
                 Debug Release RelWithDebInfo MinSizeRel)
endif()

find_package(Threads REQUIRED)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_cavlc2cabac_top_level ON)
else()
    set(_cavlc2cabac_top_level OFF)
endif()

option(CAVLC2CABAC_BUILD_CLI "Build the cavlc2cabac CLI executable" ${_cavlc2cabac_top_level})
option(CAVLC2CABAC_BUILD_TESTS "Build the cavlc2cabac unit tests" ${_cavlc2cabac_top_level})
option(CAVLC2CABAC_BUILD_FUZZER "Build the libFuzzer target" OFF)

add_library(cavlc2cabac_lib STATIC
    src/messages.cpp
    src/h264_nal.cpp
    src/h264_slice.cpp
    src/annexb.cpp
    src/isobmff.cpp
    src/cavlc2cabac.cpp
)

target_include_directories(cavlc2cabac_lib
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cavlc2cabac_lib PRIVATE Threads::Threads)

if(MSVC)
    target_compile_options(cavlc2cabac_lib PRIVATE /W4 /permissive-)
else()
    target_compile_options(cavlc2cabac_lib PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow)
endif()

if(CAVLC2CABAC_BUILD_CLI)
    add_executable(cavlc2cabac src/main.cpp)
    target_link_libraries(cavlc2cabac PRIVATE cavlc2cabac_lib)
    target_compile_definitions(cavlc2cabac PRIVATE CAVLC2CABAC_VERSION="${PROJECT_VERSION}")
    if(MSVC)
        target_compile_options(cavlc2cabac PRIVATE /W4 /permissive-)
    else()
        target_compile_options(cavlc2cabac PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow)
    endif()
    install(TARGETS cavlc2cabac DESTINATION bin)
endif()

if(CAVLC2CABAC_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(CAVLC2CABAC_BUILD_FUZZER)
    add_library(cavlc2cabac_fuzz_lib STATIC
        src/messages.cpp
        src/h264_nal.cpp
        src/h264_slice.cpp
        src/annexb.cpp
        src/isobmff.cpp
        src/cavlc2cabac.cpp
    )
    target_include_directories(cavlc2cabac_fuzz_lib
        PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(cavlc2cabac_fuzz_lib PRIVATE Threads::Threads)
    target_compile_options(cavlc2cabac_fuzz_lib PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow
        -fsanitize=fuzzer-no-link,address,undefined -fno-omit-frame-pointer)

    add_executable(fuzz_process tests/fuzz_process.cpp)
    target_link_libraries(fuzz_process PRIVATE cavlc2cabac_fuzz_lib)
    target_compile_options(fuzz_process PRIVATE -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer)
    target_link_options(fuzz_process PRIVATE -fsanitize=fuzzer,address,undefined)
endif()
