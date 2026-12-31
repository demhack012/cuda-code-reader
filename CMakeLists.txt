cmake_minimum_required(VERSION 3.24)
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(cuda_code_reader LANGUAGES C CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/O2> $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()

# --- zxing-cpp: independent encoder and CPU baseline (tests only) ---
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(ZXING_READERS ON CACHE BOOL "" FORCE)
set(ZXING_WRITERS NEW CACHE STRING "" FORCE)
set(ZXING_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ZXING_C_API OFF CACHE BOOL "" FORCE)
include(FetchContent)
if(EXISTS ${CMAKE_SOURCE_DIR}/third_party/zxing-cpp/CMakeLists.txt AND NOT FETCHCONTENT_SOURCE_DIR_ZXING)
  set(FETCHCONTENT_SOURCE_DIR_ZXING ${CMAKE_SOURCE_DIR}/third_party/zxing-cpp)
endif()
FetchContent_Declare(zxing
  GIT_REPOSITORY https://github.com/zxing-cpp/zxing-cpp.git
  GIT_TAG 16f1d281f280700abb73ea14b16f6af197a98a09  # v3.2.2
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(zxing)

# --- host decoder ---
add_library(dm_decoder STATIC
  src/decoder/rs_ecc200.cpp src/decoder/dm_decoder.cpp src/decoder/gs1_parser.cpp
  src/decoder/linear_decoder.cpp src/decoder/databar.cpp src/decoder/pdf417.cpp src/decoder/postal.cpp src/decoder/maxicode.cpp src/decoder/hanxin.cpp src/decoder/dotcode.cpp src/decoder/anchor_codes.cpp src/decoder/qr_decoder.cpp)
target_include_directories(dm_decoder PUBLIC src/decoder include)
if(MSVC)
  target_compile_options(dm_decoder PRIVATE /arch:AVX2)
else()
  target_compile_options(dm_decoder PRIVATE -mavx2 -mbmi)
endif()

# --- CUDA pipeline ---
if(EXISTS ${CMAKE_SOURCE_DIR}/src/pipeline.cu)
  add_library(cuda_code_reader STATIC
    src/pipeline.cu src/kernels/stage1_saliency.cu src/kernels/stage2_finder.cu
    src/kernels/stage3_sampler.cu src/kernels/stage4_linear.cu src/kernels/stage5_qr.cu
    src/kernels/stage6_anchor.cu src/kernels/stage7_small.cu src/keep_awake.cpp)
  target_include_directories(cuda_code_reader PUBLIC include PRIVATE src src/kernels)
  target_compile_options(cuda_code_reader PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr --use_fast_math -lineinfo>)
  target_link_libraries(cuda_code_reader PUBLIC dm_decoder)
  if(WIN32)
    target_link_libraries(cuda_code_reader PRIVATE d3d11 dxgi)
  endif()
endif()

enable_testing()
add_executable(test_unit_decoder tests/test_unit_decoder.cpp)
target_link_libraries(test_unit_decoder PRIVATE dm_decoder ZXing::ZXing)
add_test(NAME unit_decoder COMMAND test_unit_decoder)
# Reference writer for the types zxing-cpp cannot draw; a shared library, so that the Python generator can use it too
file(GLOB ZINT_SRC ${zxing_SOURCE_DIR}/zint/backend/*.c)
list(FILTER ZINT_SRC EXCLUDE REGEX "(png|dllversion)\\.c$")
add_library(zintref SHARED tests/zintref.c ${ZINT_SRC})
target_include_directories(zintref PRIVATE ${zxing_SOURCE_DIR}/zint/backend)
target_compile_definitions(zintref PRIVATE ZINT_NO_PNG ZINT_VERSION="ref")
if(MSVC)
  target_compile_options(zintref PRIVATE /w)
endif()
add_executable(test_unit_codes tests/test_unit_codes.cpp)
target_link_libraries(test_unit_codes PRIVATE dm_decoder ZXing::ZXing zintref)
add_test(NAME unit_codes COMMAND test_unit_codes)

if(EXISTS ${CMAKE_SOURCE_DIR}/tests/benchmark_24mp.cpp)
  add_executable(benchmark_24mp tests/benchmark_24mp.cpp)
  target_link_libraries(benchmark_24mp PRIVATE dm_decoder ZXing::ZXing)
  if(TARGET cuda_code_reader)
    target_link_libraries(benchmark_24mp PRIVATE cuda_code_reader)
    target_compile_definitions(benchmark_24mp PRIVATE HAVE_CUDA_PIPELINE)
  endif()
endif()

if(TARGET cuda_code_reader)
  add_executable(test_pyramid tests/test_pyramid.cpp)
  target_link_libraries(test_pyramid PRIVATE cuda_code_reader)
  add_test(NAME gpu_pyramid COMMAND test_pyramid)
  add_executable(stage_stats tests/stage_stats.cpp)
  target_link_libraries(stage_stats PRIVATE cuda_code_reader)
  add_executable(pacing tests/pacing.cpp)
  target_link_libraries(pacing PRIVATE cuda_code_reader)
  add_executable(bench_images tests/bench_images.cpp)
  target_link_libraries(bench_images PRIVATE cuda_code_reader ZXing::ZXing)
  add_executable(diagnose_qr tests/diagnose_qr.cpp)
  target_link_libraries(diagnose_qr PRIVATE cuda_code_reader)
  add_executable(diagnose_small tests/diagnose_small.cpp)
  target_link_libraries(diagnose_small PRIVATE cuda_code_reader)
  add_executable(diagnose tests/diagnose.cpp)
  target_link_libraries(diagnose PRIVATE cuda_code_reader)
endif()
