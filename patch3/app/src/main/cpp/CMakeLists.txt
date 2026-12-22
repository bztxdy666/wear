cmake_minimum_required(VERSION 3.22.1)

project(ai-chat LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp build options — match your working CLI build
set(GGML_OPENMP    OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE    OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS   ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON  ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)

# Pull in llama.cpp's CMake project as a subdirectory.
# This produces the `llama` and `ggml` targets we can link against.
add_subdirectory(llama.cpp)

# Our own native library — currently just a placeholder.
# We'll fill it in with JNI code in the next phase.
add_library(ai-chat SHARED
        ai_chat.cpp
)

target_include_directories(ai-chat PRIVATE
        llama.cpp
        llama.cpp/common
        llama.cpp/include
        llama.cpp/ggml/include
        llama.cpp/ggml/src
        llama.cpp/examples/llama.android/lib/src/main/cpp
)

# Standard Android logging library
find_library(log-lib log)

target_link_libraries(ai-chat
        llama
        llama-common
        android
        ${log-lib}
)