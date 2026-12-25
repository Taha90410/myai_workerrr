cmake_minimum_required(VERSION 3.18)
project(tiny_transformer LANGUAGES CXX)

option(USE_CUDA "Build the CUDA matrix-multiplication backend" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(tiny_transformer src/main.cpp src/model.cpp)
target_include_directories(tiny_transformer PRIVATE src)
target_compile_options(tiny_transformer PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall>"
  "$<$<COMPILE_LANGUAGE:CXX>:-Wextra>"
  "$<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>"
)

if(USE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_sources(tiny_transformer PRIVATE src/cuda_backend.cu)
  target_compile_definitions(tiny_transformer PRIVATE TINY_TRANSFORMER_CUDA=1)
  target_link_libraries(tiny_transformer PRIVATE CUDA::cudart)
  set_target_properties(tiny_transformer PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
  )
endif()
