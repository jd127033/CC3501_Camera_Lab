cmake_minimum_required(VERSION 3.10)
project(lab7_step3)

find_package(OpenCV REQUIRED)

add_executable(lab7_step3 main.cpp)
target_link_libraries(lab7_step3 ${OpenCV_LIBS})
target_include_directories(lab7_step3 PRIVATE ${OpenCV_INCLUDE_DIRS})
