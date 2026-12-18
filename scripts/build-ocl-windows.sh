#!/usr/bin/env bash
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

set -ex

git clone --branch v2022.01.04 https://github.com/KhronosGroup/OpenCL-ICD-Loader

git clone --branch v2022.01.04 https://github.com/KhronosGroup/OpenCL-Headers


cmake -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -D CMAKE_INSTALL_PREFIX=./OpenCL-Headers/install -S ./OpenCL-Headers -B ./OpenCL-Headers/build
cmake --build ./OpenCL-Headers/build --target install

# if someone would like to try to create win32 wheels the below lines may be useful
# cmake -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -D CMAKE_PREFIX_PATH=${PWD}/OpenCL-Headers/install -DOPENCL_ICD_LOADER_HEADERS_DIR=${PWD}/OpenCL-Headers/install/include -S ./OpenCL-ICD-Loader -B ./OpenCL-ICD-Loader/build
# cmake --build ./OpenCL-ICD-Loader/build --target install --config Release

cmake -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -D CMAKE_PREFIX_PATH="${PWD}/OpenCL-Headers/install" \
    -D OPENCL_ICD_LOADER_HEADERS_DIR="${PWD}/OpenCL-Headers/install/include" \
    -D CMAKE_INSTALL_PREFIX="${PWD}/OpenCL-ICD-Loader/install" \
    -S ./OpenCL-ICD-Loader -B ./OpenCL-ICD-Loader/build2 \
    -A "${OPENCL_CMAKE_PLATFORM:-x64}"
cmake --build ./OpenCL-ICD-Loader/build2 --target install --config Release

echo "PyOpenCL wheel includes Khronos Group OpenCL-ICD-Loader which is licensed as below:" >> "${SCRIPT_DIR}/../LICENSE"
cat ./OpenCL-ICD-Loader/LICENSE >> "${SCRIPT_DIR}/../LICENSE"
