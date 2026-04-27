cmake_minimum_required(VERSION 2.8.3)
project(trainodom)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  livelybot_msg
)

catkin_package()

include_directories(${catkin_INCLUDE_DIRS})

catkin_install_python(PROGRAMS
  scripts/real_velocity_estimator.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
