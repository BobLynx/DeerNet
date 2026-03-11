cmake_minimum_required(VERSION 3.15)

project(DeerNet)

set(CMAKE_CXX_STANDARD 17)

set(Torch_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libtorch/share/cmake/Torch")

find_package(Torch REQUIRED)

find_package(OpenCV REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_library(DeerNet-lib
	src/image.cpp
	src/network.cpp
	include/image.hpp
	include/network.hpp
)

target_include_directories(DeerNet-lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_link_libraries(DeerNet-lib PUBLIC "${TORCH_LIBRARIES}" ${OpenCV_LIBS})

add_executable(${PROJECT_NAME} src/main.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE DeerNet-lib)

