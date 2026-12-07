cmake_minimum_required(VERSION 3.16)
project(rig_engine CXX)

if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "rig-engine builds only with Emscripten: run scripts/build-wasm.sh")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(NAM_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/NeuralAmpModelerCore)
set(RTN_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/RTNeural)

foreach(required ${NAM_DIR}/NAM/dsp.h ${RTN_DIR}/RTNeural/RTNeural.h ${NAM_DIR}/Dependencies/eigen/Eigen/Dense)
  if(NOT EXISTS ${required})
    message(FATAL_ERROR "Missing ${required}. Run: git submodule update --init --recursive")
  endif()
endforeach()

option(RIG_SIMD "Build with wasm SIMD (-msimd128)" ON)
set(RIG_OPT "-O3" CACHE STRING "Optimization flag")
set(RIG_OUTPUT_NAME "rig-engine" CACHE STRING "Output base name")
set(RIG_EXTRA_CFLAGS "" CACHE STRING "Extra compile flags (benchmarking variants)")

file(GLOB NAM_SOURCES ${NAM_DIR}/NAM/*.cpp ${NAM_DIR}/NAM/wavenet/*.cpp)

add_executable(rig-engine
  src/cpp/engine.cpp
  src/cpp/rtn_models.cpp
  src/cpp/nam_model.cpp
  ${NAM_SOURCES})

set_target_properties(rig-engine PROPERTIES OUTPUT_NAME ${RIG_OUTPUT_NAME} SUFFIX ".mjs")

# One Eigen (NAM core's submodule, needed for unsupported/FFT) and one nlohmann::json (NAM's 3.12, force-included
# first so RTNeural's older copy is skipped by the shared include guard).
target_include_directories(rig-engine SYSTEM PRIVATE
  ${NAM_DIR}/Dependencies/eigen
  ${NAM_DIR}/Dependencies/nlohmann
  ${NAM_DIR}
  ${RTN_DIR})
target_include_directories(rig-engine PRIVATE src/cpp)

target_compile_definitions(rig-engine PRIVATE
  NAM_SAMPLE_FLOAT
  NAM_USE_INLINE_GEMM
  NAM_ENABLE_A2_FAST
  EIGEN_STACK_ALLOCATION_LIMIT=0
  RTNEURAL_USE_EIGEN=1
  RTNEURAL_DEFAULT_ALIGNMENT=16
  RTNEURAL_NAMESPACE=RTNeural)

set(RIG_CFLAGS ${RIG_OPT} -fwasm-exceptions -include ${NAM_DIR}/Dependencies/nlohmann/json.hpp)
if(RIG_SIMD)
  list(APPEND RIG_CFLAGS -msimd128)
endif()
separate_arguments(RIG_EXTRA_LIST UNIX_COMMAND "${RIG_EXTRA_CFLAGS}")
target_compile_options(rig-engine PRIVATE ${RIG_CFLAGS} ${RIG_EXTRA_LIST})

target_link_options(rig-engine PRIVATE
  ${RIG_OPT}
  -fwasm-exceptions
  --no-entry
  -sMODULARIZE=1
  -sEXPORT_ES6=1
  -sEXPORT_NAME=createRigEngine
  -sENVIRONMENT=web,worker,node
  -sALLOW_MEMORY_GROWTH=1
  -sINITIAL_MEMORY=32MB
  -sMAXIMUM_MEMORY=1GB
  -sSTACK_SIZE=4MB
  -sINCOMING_MODULE_JS_API=wasmBinary,locateFile,instantiateWasm,onRuntimeInitialized,print,printErr
  -sEXPORTED_FUNCTIONS=_malloc,_free
  -sEXPORTED_RUNTIME_METHODS=stringToUTF8,lengthBytesUTF8,UTF8ToString,HEAPF32,HEAPU8
  -sFILESYSTEM=0
  -sDYNAMIC_EXECUTION=0)
