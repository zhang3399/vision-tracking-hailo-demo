cmake_minimum_required(VERSION 3.16)
project(yolo_tracker_ptz VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_library(HAILORT_LIB NAMES hailort)

add_library(project_includes INTERFACE)
target_include_directories(project_includes INTERFACE ${PROJECT_SOURCE_DIR}/src)

add_subdirectory(src/detector)
add_subdirectory(src/tracker)

add_executable(yolo_tracker
    src/main.cpp
    src/camera/cam_model.cpp
    src/servo/servo_pca9685.cpp)
target_link_libraries(yolo_tracker PRIVATE
    project_includes detector_lib tracker_lib ${HAILORT_LIB} ${OpenCV_LIBS})
