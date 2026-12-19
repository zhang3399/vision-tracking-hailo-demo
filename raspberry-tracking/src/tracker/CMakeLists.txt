add_library(tracker_lib STATIC kf_tracker.cpp)


target_include_directories(tracker_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tracker_lib PUBLIC project_includes Eigen3::Eigen)

