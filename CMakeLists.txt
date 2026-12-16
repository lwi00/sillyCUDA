cmake_minimum_required(VERSION 3.20)
project(sillyCUDA LANGUAGES C CXX OBJCXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_library(sillycuda STATIC src/runtime.mm src/driver.mm src/driver_abi.mm src/gl_interop.mm src/cublas.mm)
target_compile_definitions(sillycuda PRIVATE SILLY_TOOLS_DIR="${PROJECT_SOURCE_DIR}/tools")
target_include_directories(sillycuda PUBLIC include)
target_compile_options(sillycuda PRIVATE -fobjc-arc)
target_link_libraries(sillycuda PUBLIC "-framework Metal" "-framework Foundation" "-framework IOKit" "-framework OpenGL" "-framework Accelerate" "-framework MetalPerformanceShaders")

# Drop-in libcuda.dylib for programs that dlopen NVIDIA's driver (cuda_drvapi_dynlink):
# run them with DYLD_LIBRARY_PATH=<this build dir>. The whole runtime goes in.
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/libcuda_empty.c "")
add_library(cuda_dylib SHARED ${CMAKE_CURRENT_BINARY_DIR}/libcuda_empty.c)
set_target_properties(cuda_dylib PROPERTIES OUTPUT_NAME cuda LINKER_LANGUAGE CXX)
target_link_libraries(cuda_dylib PRIVATE "-Wl,-force_load,$<TARGET_FILE:sillycuda>"
  "-framework Metal" "-framework Foundation" "-framework IOKit" "-framework OpenGL" "-framework Accelerate" "-framework MetalPerformanceShaders")
add_dependencies(cuda_dylib sillycuda)

# sillycuda_add_executable(name file.cu): translate with sillycc, build, link the runtime.
function(sillycuda_add_executable name cu)
  set(gen ${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp)
  add_custom_command(OUTPUT ${gen}
    COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/tools/sillycc.py ${cu} -o ${gen}
    DEPENDS ${cu} ${PROJECT_SOURCE_DIR}/tools/sillycc.py ${PROJECT_SOURCE_DIR}/tools/silly_device.metal)
  add_executable(${name} ${gen})
  target_link_libraries(${name} sillycuda)
  # The translation lives in the build dir: "local.h" still resolves next to the .cu.
  get_filename_component(dir ${cu} DIRECTORY)
  target_compile_options(${name} PRIVATE -iquote ${dir})
endfunction()

enable_testing()
foreach(t vector_add saxpy matmul reduction tiled_matmul histogram softmax conv1d streams host_ptr threads templates textures device_lib gl_interop cublas local_include ipc big_host cublas_gemm translate_features host_templates)
  sillycuda_add_executable(${t} ${PROJECT_SOURCE_DIR}/tests/${t}.cu)
  add_test(NAME cuda_${t} COMMAND ${t})
endforeach()
# Device printf output must reach stdout (it is printed at the next sync).
set_tests_properties(cuda_device_lib PROPERTIES PASS_REGULAR_EXPRESSION "thread 5 of 96: \\(device string\\) 1\\.50.*PASS")

# Driver API + NVRTC: kernels built into a module the host loads at run time.
set(module ${CMAKE_CURRENT_BINARY_DIR}/driver_kernels.fatbin)
add_custom_command(OUTPUT ${module}
  COMMAND Python3::Interpreter ${PROJECT_SOURCE_DIR}/tools/sillycc.py --module ${PROJECT_SOURCE_DIR}/tests/driver_kernels.cu -o ${module}
  DEPENDS tests/driver_kernels.cu ${PROJECT_SOURCE_DIR}/tools/sillycc.py ${PROJECT_SOURCE_DIR}/tools/silly_device.metal)
add_executable(driver_api tests/driver_api.cpp ${module})
target_link_libraries(driver_api sillycuda)
add_test(NAME driver_api COMMAND driver_api ${module})
add_executable(ptx_jit tests/ptx_jit.cpp)
target_link_libraries(ptx_jit sillycuda)
add_test(NAME ptx_jit COMMAND ptx_jit)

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
# Same compiler sillycc uses: SILLYCC_METAL (at configure time) or xcrun's.
if(DEFINED ENV{SILLYCC_METAL})
  set(METAL_COMPILER $ENV{SILLYCC_METAL})
else()
  set(METAL_COMPILER xcrun metal)
endif()
add_test(NAME metal_offline_compile
  COMMAND ${METAL_COMPILER} -c ${PROJECT_SOURCE_DIR}/tests/vector_add.metal -o ${CMAKE_CURRENT_BINARY_DIR}/vector_add.air)
