#!/usr/bin/env python3
import os
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

OUT_DIR = '/tmp/dvision_frames'
NUM_FRAMES = 5

def main():
    rospy.init_node('extract_frames', anonymous=True)
    robot_id = rospy.get_param('~robot_id', 3)
    topic = '/dvision_{}/cam_image'.format(robot_id)
    if not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR)
    bridge = CvBridge()
    count = {'n': 0}

    def cb(msg):
        if count['n'] >= NUM_FRAMES:
            rospy.signal_shutdown('Done')
            return
        try:
            img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            rospy.logerr('cv_bridge error: %s', e)
            return
        fname = os.path.join(OUT_DIR, 'frame_{:03d}.jpg'.format(count['n']))
        cv2.imwrite(fname, img)
        rospy.loginfo('Saved %s', fname)
        count['n'] += 1

    sub = rospy.Subscriber(topic, Image, cb, queue_size=1)
    rospy.loginfo('Subscribing to %s, saving %d frames to %s', topic, NUM_FRAMES, OUT_DIR)
    rospy.spin()

if __name__ == '__main__':
    main()
