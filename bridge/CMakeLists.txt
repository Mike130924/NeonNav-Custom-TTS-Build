cmake_minimum_required(VERSION 3.22.1)
project(neutts_jni LANGUAGES C CXX)

add_library(neutts SHARED IMPORTED)
set_target_properties(neutts PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/lib/libneutts.so"
)

add_library(neutts_jni SHARED neutts_jni.cpp)
target_include_directories(neutts_jni PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(neutts_jni PRIVATE cxx_std_17)
target_compile_options(neutts_jni PRIVATE -Wall -Wextra -Werror=return-type)
find_library(log-lib log)
target_link_libraries(neutts_jni neutts ${log-lib})
