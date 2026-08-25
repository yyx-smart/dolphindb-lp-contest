# Label Propagation Programming Challenge
#
# Third-party dependencies: NONE.
# The only external component is the system threading library, located through
# CMake's built-in FindThreads module. No open-source library is bundled, linked
# or required beyond the C++ standard library shipped with the compiler.
#
# Recommended compiler: g++ 15.2 (built and timed with gxx_linux-64 15.2.0).

cmake_minimum_required(VERSION 3.16)
project(label_propagation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The evaluator may configure without specifying a build type. An empty
# CMAKE_BUILD_TYPE means g++ defaults to -O0, which would silently discard every
# optimisation in this project, so fill it in and additionally apply the
# optimisation flags unconditionally below.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_compile_options(-O3 -fno-plt)

# AVX2/BMI2/FMA only. Any 8-core Core i7 is Coffee Lake Refresh or newer, so
# these are always available, whereas AVX-512 is absent from consumer i7 parts.
# -march=native is deliberately avoided: it would make the binary depend on
# whichever machine happens to run the compiler.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    add_compile_options(-mavx2 -mbmi2 -mfma)
endif()

find_package(Threads REQUIRED)

add_executable(label_propagation src/main.cpp)
target_link_libraries(label_propagation PRIVATE Threads::Threads)

# Development helpers (graph generator, brute-force reference implementation).
# Off by default so that a plain `cmake .. && make` builds only the submission
# binary and cannot be broken by anything under tools/.
option(BUILD_TOOLS "Build the graph generator and reference implementation" OFF)
if(BUILD_TOOLS)
    add_executable(gen_graph tools/gen_graph.cpp)
    add_executable(oracle tools/oracle.cpp)
endif()
