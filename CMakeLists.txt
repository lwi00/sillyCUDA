cmake_minimum_required(VERSION 3.20)
project(sillyCUDA LANGUAGES CXX OBJCXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_library(sillycuda STATIC src/runtime.mm)
target_include_directories(sillycuda PUBLIC include)
target_compile_options(sillycuda PRIVATE -fobjc-arc)
target_link_libraries(sillycuda PUBLIC "-framework Metal" "-framework Foundation" "-framework IOKit")

# sillycuda_add_executable(name file.cu): translate with sillycc, build, link the runtime.
function(sillycuda_add_executable name cu)
  set(gen ${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp)
  add_custom_command(OUTPUT ${gen}
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/tools/sillycc.py ${cu} -o ${gen}
    DEPENDS ${cu} ${PROJECT_SOURCE_DIR}/tools/sillycc.py ${PROJECT_SOURCE_DIR}/tools/silly_device.metal)
  add_executable(${name} ${gen})
  target_link_libraries(${name} sillycuda)
endfunction()

enable_testing()
foreach(t vector_add saxpy matmul reduction tiled_matmul histogram softmax conv1d streams host_ptr threads templates textures device_lib)
  sillycuda_add_executable(${t} ${PROJECT_SOURCE_DIR}/tests/${t}.cu)
  add_test(NAME cuda_${t} COMMAND ${t})
endforeach()
# Device printf output must reach stdout (it is printed at the next sync).
set_tests_properties(cuda_device_lib PROPERTIES PASS_REGULAR_EXPRESSION "thread 5 of 96: \\(device string\\) 1\\.50.*PASS")

# The nvcc-style driver, end to end: build an unmodified sample and run it.
set(NVCC ${PROJECT_SOURCE_DIR}/tools/sillynvcc)
add_test(NAME sillynvcc_sample
  COMMAND ${NVCC} -arch=sm_80 -O2 ${PROJECT_SOURCE_DIR}/tests/vector_add_sample.cu
          -o ${CMAKE_CURRENT_BINARY_DIR}/vector_add_sample -run)
set_tests_properties(sillynvcc_sample PROPERTIES PASS_REGULAR_EXPRESSION "Test PASSED")
add_test(NAME sillynvcc_bad_kernel
  COMMAND ${NVCC} ${PROJECT_SOURCE_DIR}/tests/bad_kernel.cu -o ${CMAKE_CURRENT_BINARY_DIR}/bad_kernel)
set_tests_properties(sillynvcc_bad_kernel PROPERTIES PASS_REGULAR_EXPRESSION "bad_kernel.cu: error: kernel 'broken'")

# Hand-written Metal shader through the same runtime.
add_executable(metal_shader tests/metal_shader.cpp)
target_link_libraries(metal_shader sillycuda)
add_test(NAME metal_shader COMMAND metal_shader ${PROJECT_SOURCE_DIR}/tests/vector_add.metal)
add_test(NAME metal_offline_compile
  COMMAND xcrun metal -c ${PROJECT_SOURCE_DIR}/tests/vector_add.metal -o ${CMAKE_CURRENT_BINARY_DIR}/vector_add.air)
