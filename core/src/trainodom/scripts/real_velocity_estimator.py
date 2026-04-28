

#!/usr/bin/env python3
import os
import time
from pathlib import Path


import numpy as np
import torch
import rospy
from sensor_msgs.msg import Imu
from geometry_msgs.msg import Twist
from livelybot_msg.msg import MotorState

# ✅ 关键：不导入任何自定义消息！跨空间也能用！


class RealVelocityEstimatorNode:
    def __init__(self):
        root = Path(__file__).resolve().parent
        model_dir = root.parent / "model"

        estimator_pt = rospy.get_param("~estimator_pt", str(model_dir / "odom_velocity_model.pt"))
        stats_path = rospy.get_param("~stats", str(model_dir / "normalization_stats.npz"))
        self.seq_len = rospy.get_param("~est_seq_len", 10)
        self.rate_hz = rospy.get_param("~hz", 50)

        if not os.path.isfile(estimator_pt):
            raise FileNotFoundError(f"Estimator pt not found: {estimator_pt}")
        if not os.path.isfile(stats_path):
            raise FileNotFoundError(f"Stats file not found: {stats_path}")

        self.estimator = torch.jit.load(estimator_pt, map_location="cpu")
        self.estimator.eval()

        stats = np.load(stats_path)
        self.x_mean = stats["x_mean"].astype(np.float32)
        self.x_std = stats["x_std"].astype(np.float32)
        self.y_mean = stats["y_mean"].astype(np.float32)
        self.y_std = stats["y_std"].astype(np.float32)

        if int(self.x_mean.shape[0]) != 46:
            raise ValueError(f"Expected estimator input_dim=46, got {self.x_mean.shape[0]}")

        # 传感器数据
        self.joint_pos = np.zeros(20, dtype=np.float32)
        self.joint_vel = np.zeros(20, dtype=np.float32)
        self.imu_ang_vel = np.zeros(3, dtype=np.float32)
        self.imu_gravity = np.zeros(3, dtype=np.float32)

        self.est_history = np.zeros((self.seq_len, 46), dtype=np.float32)

        # 低通滤波参数和状态
        self.y_filt = np.zeros(3, dtype=np.float32)
        self.lpf_alpha = 0.2  # 可调节滤波系数，0.0~1.0，越小越平滑

        # IMU
        rospy.Subscriber('/imu/data', Imu, self.imu_cb, queue_size=10)

        # 20个关节话题
        joint_topics = [
            'livelybot_real_real/L_hip_yaw_controller/state',
            'livelybot_real_real/L_hip_roll_controller/state',
            'livelybot_real_real/L_hip_pitch_controller/state',
            'livelybot_real_real/L_calf_controller/state',
            'livelybot_real_real/L_up_foot_controller/state',
            'livelybot_real_real/L_low_foot_controller/state',
            'livelybot_real_real/L_shoulder_controller/state',
            'livelybot_real_real/L_arm_1_controller/state',
            'livelybot_real_real/L_arm_2_controller/state',
            'livelybot_real_real/L_wrist_controller/state',
            'livelybot_real_real/R_hip_yaw_controller/state',
            'livelybot_real_real/R_hip_roll_controller/state',
            'livelybot_real_real/R_hip_pitch_controller/state',
            'livelybot_real_real/R_calf_controller/state',
            'livelybot_real_real/R_up_foot_controller/state',
            'livelybot_real_real/R_low_foot_controller/state',
            'livelybot_real_real/R_shoulder_controller/state',
            'livelybot_real_real/R_arm_1_controller/state',
            'livelybot_real_real/R_arm_2_controller/state',
            'livelybot_real_real/R_wrist_controller/state',
        ]

        # subscribe to MotorState messages and read pos/vel fields
        for idx, topic in enumerate(joint_topics):
            rospy.Subscriber('/' + topic, MotorState, self._make_joint_cb(idx), queue_size=10)

        self.pub = rospy.Publisher('/odom_velocity_estimate', Twist, queue_size=1)

    # 工厂回调
    @staticmethod
    def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        旋转向量v，q为四元数(x, y, z, w)，返回q* v *q^-1
        """
        q_w = q[-1]
        q_vec = q[:3]
        a = v * (2.0 * q_w**2 - 1.0)
        b = np.cross(q_vec, v) * q_w * 2.0
        c = q_vec * np.dot(q_vec, v) * 2.0
        return a - b + c
    def _make_joint_cb(self, idx):
        def cb(msg):
            # MotorState: float32 pos, float32 vel, float32 tau, int8 temperature
            try:
                pos = float(msg.pos)
                vel = float(msg.vel)
            except Exception:
                return
            self.joint_pos[idx] = pos
            self.joint_vel[idx] = vel

# 只在 joint_pos 上做修正
            if idx ==2:
                self.joint_vel[2] = -self.joint_vel[2] 
                self.joint_pos[2] = -self.joint_pos[2] 
            if idx == 3:
                self.joint_pos[3] = -self.joint_pos[3]
                self.joint_vel[3] = -self.joint_vel[3]
            if idx == 6:
                self.joint_pos[6] = self.joint_pos[6] - 1.57
            if idx == 7:
                self.joint_pos[7] = -self.joint_pos[7] + 1.57
                self.joint_vel[7] = -self.joint_vel[7]
            if idx == 8:
                self.joint_vel[8] = -self.joint_vel[8]
                self.joint_pos[8] = -self.joint_pos[8]
            if idx == 9:
                self.joint_pos[9] = -self.joint_pos[9]
                self.joint_vel[9] = -self.joint_vel[9]
            if idx == 10:
                self.joint_pos[10] = -self.joint_pos[10]
                self.joint_vel[10] = -self.joint_vel[10]
            if idx == 12:
                self.joint_pos[12] = -self.joint_pos[12]
                self.joint_vel[12] = -self.joint_vel[12]
            if idx == 14:
                self.joint_pos[14] = -self.joint_pos[14]
                self.joint_vel[14] = -self.joint_vel[14]
            if idx == 16:
                self.joint_pos[16] = -self.joint_pos[16] - 1.57
                self.joint_vel[16] = -self.joint_vel[16]
            if idx == 17:
                self.joint_pos[17] = -self.joint_pos[17] - 1.57
                self.joint_vel[17] = -self.joint_vel[17]
            if idx == 18:
                self.joint_pos[18] = -self.joint_pos[18]
                self.joint_vel[18] = -self.joint_vel[18]

        return cb

    def imu_cb(self, msg: Imu):
        self.imu_ang_vel[0] = msg.angular_velocity.x
        self.imu_ang_vel[1] = msg.angular_velocity.y
        self.imu_ang_vel[2] = msg.angular_velocity.z

        # 获取IMU四元数，注意顺序为(x, y, z, w)
        q = np.array([
            msg.orientation.x,
            msg.orientation.y,
            msg.orientation.z,
            msg.orientation.w
        ], dtype=np.float32)
        # 世界坐标下重力方向
        gravity_vec = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        # 旋转到IMU坐标系
        imu_gravity = self.quat_apply_inverse(q, gravity_vec)
        self.imu_gravity[:] = imu_gravity.astype(np.float32)

    def run(self):
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            feat = np.concatenate([
                self.joint_pos,
                self.joint_vel,
                self.imu_ang_vel,
                self.imu_gravity
            ], axis=0).astype(np.float32)

            if feat.shape[0] != 46:
                rate.sleep()
                continue

            feat_norm = (feat - self.x_mean) / (self.x_std + 1e-12)
            print("[归一化输入] feat_norm:", feat_norm)
            self.est_history = np.roll(self.est_history, -1, axis=0)
            self.est_history[-1] = feat_norm

            x = torch.from_numpy(self.est_history).unsqueeze(0)
            with torch.no_grad():
                y_norm = self.estimator(x).cpu().numpy()[0]
            y = y_norm * self.y_std + self.y_mean
            print("[反归一化输出] y:", y)

            # 一阶低通滤波
            #self.y_filt = self.lpf_alpha * y + (1 - self.lpf_alpha) * self.y_filt
            #print("[低通滤波后] y_filt:", self.y_filt)

            twist = Twist()
            twist.linear.x = float(y[0])
            twist.linear.y = float(y[1])
            twist.angular.z = float(y[2])
            self.pub.publish(twist)

            rate.sleep()


def main():
    rospy.init_node('real_velocity_estimator')
    node = RealVelocityEstimatorNode()
    rospy.loginfo('real_velocity_estimator started')
    try:
        node.run()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()