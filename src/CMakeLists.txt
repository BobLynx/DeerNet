add_library(DeerNet-lib
	network.cpp
)

target_include_directories(DeerNet-lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../include)

target_link_libraries(DeerNet-lib PUBLIC "${TORCH_LIBRARIES}" ${OpenCV_LIBS})

add_executable(${PROJECT_NAME} main.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE DeerNet-lib)