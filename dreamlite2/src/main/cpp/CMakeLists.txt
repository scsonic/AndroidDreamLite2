cmake_minimum_required(VERSION 3.18)
project(dreamlite2_jni CXX)

add_library(dreamlite2_jni SHARED
    dreamlite2_jni.cpp
    engine/cl_loader.cpp
    engine/vk_loader.cpp
    engine/gemm_backend.cpp
    engine/qwen2_tokenizer.cpp
    engine/qwen35_te.cpp
    engine/dl2_dit_engine.cpp
    engine/taef2_vae.cpp
    engine/gemm_bench.cpp
    engine/dl2_pipeline.cpp)

target_include_directories(dreamlite2_jni PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/include
    ${CMAKE_CURRENT_LIST_DIR}/include/QNN
    ${CMAKE_CURRENT_LIST_DIR}/engine)

target_compile_options(dreamlite2_jni PRIVATE -O3 -std=c++17 -fexceptions)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(dreamlite2_jni PRIVATE -march=armv8.2-a+fp16)
endif()

target_link_libraries(dreamlite2_jni dl log android z)
