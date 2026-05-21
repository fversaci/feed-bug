cmake_minimum_required(VERSION 3.25.2)
project(feedbug_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")

# Find Python in the same venv that has nvidia-dali-cuda130 installed
if(DEFINED ENV{VIRTUAL_ENV})
    set(PYTHON_EXE "$ENV{VIRTUAL_ENV}/bin/python3")
else()
    find_package(Python3 REQUIRED)
    set(PYTHON_EXE Python3::Interpreter)
endif()

# Query DALI include paths and compile flags via Python
execute_process(
    COMMAND ${PYTHON_EXE} -c "import nvidia.dali as dali; print(dali.sysconfig.get_include_dir())"
    OUTPUT_VARIABLE DALI_INCLUDE_DIR
)
string(STRIP "${DALI_INCLUDE_DIR}" DALI_INCLUDE_DIR)

execute_process(
    COMMAND ${PYTHON_EXE} -c "import nvidia.dali as dali; print(' '.join(dali.sysconfig.get_compile_flags()))"
    OUTPUT_VARIABLE DALI_COMPILE_FLAGS
)
string(STRIP "${DALI_COMPILE_FLAGS}" DALI_COMPILE_FLAGS)

execute_process(
    COMMAND ${PYTHON_EXE} -c "import nvidia.dali as dali; print(dali.sysconfig.get_lib_dir())"
    OUTPUT_VARIABLE DALI_LIB_DIR
)
string(STRIP "${DALI_LIB_DIR}" DALI_LIB_DIR)

include_directories(SYSTEM "${DALI_INCLUDE_DIR}")

# CUDA toolkit headers (needed by DALI's CUDA-dependent headers like driver_types.h).
# Auto-detect from CUDA_ROOT env var, cuda_config.h, or standard paths.
find_path(CUDA_INCLUDE_DIR driver_types.h
    PATHS
        $ENV{CUDA_ROOT}/include
        $ENV{CUDA_PATH}/include
        /usr/local/cuda/include
        /opt/cuda/include
    NO_DEFAULT_PATH
)
if(CUDA_INCLUDE_DIR)
    include_directories(SYSTEM "${CUDA_INCLUDE_DIR}")
    link_directories("${CUDA_INCLUDE_DIR}/../lib64" "$ENV{CUDA_ROOT}/lib64" "$ENV{CUDA_PATH}/lib64" PARENT_SCOPE)
else()
    message(FATAL_ERROR "CUDA include directory not found. "
        "This plugin must be built in an environment with the CUDA toolkit installed "
        "(e.g., NVIDIA PyTorch container). Set CUDA_ROOT or CUDA_PATH env var if non-standard location.")
endif()

link_directories("${DALI_LIB_DIR}")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${DALI_COMPILE_FLAGS}")

add_library(feedbug SHARED feedbug.cc)
target_link_libraries(feedbug dali)