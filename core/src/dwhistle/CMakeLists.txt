cmake_minimum_required(VERSION 3.0.2)
project(dwhistle)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
)

catkin_package(
#  INCLUDE_DIRS include
#  LIBRARIES dwhistle
#  CATKIN_DEPENDS roscpp std_msgs
#  DEPENDS system_lib
)

# 添加可执行文件
add_executable(whistle_detector_node src/whistle_detector_node.cpp)

# 链接库：ROS 和 PulseAudio
target_link_libraries(whistle_detector_node
  ${catkin_LIBRARIES}
  pulse-simple
  pulse
)

# 注意：如果 PulseAudio 头文件路径不在标准位置，可能需要 include_directories
include_directories(
  ${catkin_INCLUDE_DIRS}
)