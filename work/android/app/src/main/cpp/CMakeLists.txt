cmake_minimum_required(VERSION 3.22.1)
project(ffnative)

add_library(ffnative SHARED ffjni.cpp ffpipe.cpp ffcv.cpp 
                            ffnn.cpp ffqnn_stub.cpp ffaudio.cpp ffportrait.cpp)

target_include_directories(ffnative PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/QNN)

target_link_libraries(ffnative android log dl jnigraphics)
target_compile_options(ffnative PRIVATE -O3 -fvisibility=hidden -Wall)

option(FF_NCNN "Link the ncnn backend for non-Qualcomm parts" OFF)
set(NCNN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../ncnn" CACHE PATH "staged ncnn tree")
if(FF_NCNN)
    if(NOT EXISTS "${NCNN_DIR}/lib/libncnn.a")
        message(FATAL_ERROR "FF_NCNN=ON but no ${NCNN_DIR}/lib/libncnn.a")
    endif()
    target_sources(ffnative PRIVATE ffnn_ncnn.cpp)
    target_compile_definitions(ffnative PRIVATE FFNN_HAVE_NCNN)
    target_include_directories(ffnative PRIVATE "${NCNN_DIR}/include")

    set(NCNN_LIBS "${NCNN_DIR}/lib/libncnn.a")
    foreach(EXTRA_LIB
        libglslang.a
        libMachineIndependent.a
        libGenericCodeGen.a
        libOSDependent.a
        libSPIRV.a
        libglslang-default-resource-limits.a)
        if(EXISTS "${NCNN_DIR}/lib/${EXTRA_LIB}")
            list(APPEND NCNN_LIBS "${NCNN_DIR}/lib/${EXTRA_LIB}")
        endif()
    endforeach()

    target_link_libraries(ffnative ${NCNN_LIBS})
    target_link_options(ffnative PRIVATE -fopenmp -static-openmp)
    target_link_libraries(ffnative android)
endif()
