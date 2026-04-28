import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer as mujoco_passive_viewer
import numpy as np
import torch
import pygame

try:
    import mujoco_viewer as legacy_mujoco_viewer
except ImportError:
    legacy_mujoco_viewer = None


def pd_control(target_q, q, kp, target_dq, dq, kd):
    return (target_q - q) * kp + (target_dq - dq) * kd


def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


class SimToSimCfg:
    class sim:
        sim_duration = 60.0
        num_action = 20
        num_obs_per_step = 69
        actor_obs_history_length = 5
        dt = 0.002
        decimation = 10
        clip_observations = 100.0
        clip_actions = 100.0
        action_scale = 0.25


class VelocityEstimatorRunner:
    def __init__(
        self,
        cfg: SimToSimCfg,
        policy_path: str,
        estimator_path: str,
        stats_path: str,
        model_path: str,
        cmd_vel: np.ndarray,
        est_seq_len: int,
        view: bool,
        joystick: bool,
        joystick_deadzone: float,
    ):
        self.cfg = cfg
        self.cmd_vel = cmd_vel.astype(np.float32)
        self.est_seq_len = est_seq_len
        self.enable_joystick = joystick
        self.joystick_deadzone = joystick_deadzone
        self.joystick = None
        self.joystick_center = {0: 0.0, 1: 0.0, 3: 0.0}
        self.x_vel_max, self.y_vel_max, self.yaw_vel_max = 1.5, 1.0, 3.0

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.model.opt.timestep = self.cfg.sim.dt
        self.data = mujoco.MjData(self.model)

        self.policy = torch.jit.load(policy_path, map_location="cpu")
        self.estimator = torch.jit.load(estimator_path, map_location="cpu")
        self.estimator.eval()

        stats = np.load(stats_path)
        self.x_mean = stats["x_mean"].astype(np.float32)
        self.x_std = stats["x_std"].astype(np.float32)
        self.y_mean = stats["y_mean"].astype(np.float32)
        self.y_std = stats["y_std"].astype(np.float32)

        self.input_dim = int(self.x_mean.shape[0])
        if self.input_dim != 46:
            raise ValueError(f"Expected estimator input_dim=46 (no action feature), got {self.input_dim}")

        self.default_dof_pos = np.array(
            [-0.25, 0.0, 0.0, 0.65, -0.4, 0.0, 0.0, 0.2, 0.0, -1.2,
             -0.25, 0.0, 0.0, 0.65, -0.4, 0.0, 0.0, -0.2, 0.0, -1.2],
            dtype=np.float32,
        )
        self.kps = np.array([80, 80, 80, 80, 60, 60, 30, 30, 30, 30, 80, 80, 80, 80, 60, 60, 30, 30, 30, 30], dtype=np.float32)
        self.kds = np.array([1.1, 1.1, 1.1, 1.1, 1.2, 1.2, 0.6, 0.6, 0.6, 0.6, 1.1, 1.1, 1.1, 1.1, 1.2, 1.2, 0.6, 0.6, 0.6, 0.6], dtype=np.float32)
        self.isaac_to_mujoco_idx = [0, 4, 8, 12, 16, 18, 1, 5, 9, 13, 2, 6, 10, 14, 17, 19, 3, 7, 11, 15]
        self.mujoco_to_isaac_idx = [0, 6, 10, 16, 1, 7, 11, 17, 2, 8, 12, 18, 3, 9, 13, 19, 4, 14, 5, 15]

        self.action = np.zeros(self.cfg.sim.num_action, dtype=np.float32)
        self.obs_history = np.zeros(
            (self.cfg.sim.num_obs_per_step * self.cfg.sim.actor_obs_history_length,),
            dtype=np.float32,
        )

        self.estimator_history = np.zeros((self.est_seq_len, self.input_dim), dtype=np.float32)

        self.data.qpos[7:] = self.default_dof_pos.copy()
        self.data.qvel[6:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.viewer = None
        self.use_legacy_viewer = False
        if view:
            if legacy_mujoco_viewer is not None:
                self.viewer = legacy_mujoco_viewer.MujocoViewer(self.model, self.data)
                self.viewer._render_every_frame = False
                self.use_legacy_viewer = True
            else:
                self.viewer = mujoco_passive_viewer.launch_passive(self.model, self.data)

        if self.enable_joystick:
            self._init_joystick()

    def _init_joystick(self) -> None:
        pygame.init()
        pygame.joystick.init()
        try:
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()
            print(f"[INFO] Joystick connected: {self.joystick.get_name()}")

            pygame.event.pump()
            samples = 20
            center_sum = {0: 0.0, 1: 0.0, 3: 0.0}
            for _ in range(samples):
                pygame.event.pump()
                for axis_idx in center_sum:
                    center_sum[axis_idx] += self.joystick.get_axis(axis_idx)
                pygame.time.delay(20)
            for axis_idx in center_sum:
                self.joystick_center[axis_idx] = center_sum[axis_idx] / samples
            print(
                "[INFO] Joystick calibrated: "
                f"lx={self.joystick_center[0]:.3f}, "
                f"ly={self.joystick_center[1]:.3f}, "
                f"rx={self.joystick_center[3]:.3f}"
            )
            print("[INFO] Mapping: left_y->x, left_x->y, right_x->yaw")
        except Exception as e:
            print(f"[WARN] Joystick unavailable, fallback to fixed cmd: {e}")
            self.joystick = None

    def _apply_deadzone(self, value: float) -> float:
        if abs(value) < self.joystick_deadzone:
            return 0.0
        return value

    def _update_cmd_from_joystick(self) -> None:
        if self.joystick is None:
            return
        pygame.event.pump()
        left_x = self._apply_deadzone(-(self.joystick.get_axis(0) - self.joystick_center[0]))
        left_y = self._apply_deadzone(-(self.joystick.get_axis(1) - self.joystick_center[1]))
        right_x = self._apply_deadzone(-(self.joystick.get_axis(3) - self.joystick_center[3]))

        x_cmd = left_y * self.x_vel_max
        if x_cmd < 0:
            x_cmd *= 0.5
        self.cmd_vel[0] = x_cmd
        self.cmd_vel[1] = left_x * self.y_vel_max
        self.cmd_vel[2] = right_x * self.yaw_vel_max

    def get_policy_obs(self) -> np.ndarray:
        dof_pos = self.data.qpos[7:]
        dof_vel = self.data.qvel[6:]

        obs = np.zeros((self.cfg.sim.num_obs_per_step,), dtype=np.float32)
        obs[0:3] = self.data.sensor("angular-velocity").data.astype(np.float32)
        obs[3:6] = quat_apply_inverse(
            self.data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
        )
        obs[6:9] = self.cmd_vel
        obs[9:29] = (dof_pos - self.default_dof_pos)[self.mujoco_to_isaac_idx]
        obs[29:49] = dof_vel[self.mujoco_to_isaac_idx]
        obs[49:69] = np.clip(self.action, -self.cfg.sim.clip_actions, self.cfg.sim.clip_actions)

        self.obs_history = np.roll(self.obs_history, -self.cfg.sim.num_obs_per_step)
        self.obs_history[-self.cfg.sim.num_obs_per_step:] = obs
        return np.clip(self.obs_history, -self.cfg.sim.clip_observations, self.cfg.sim.clip_observations)

    def get_estimator_feature(self) -> np.ndarray:
        joint_pos = self.data.qpos[7:].astype(np.float32)
        joint_vel = self.data.qvel[6:].astype(np.float32)
        imu_ang_vel = self.data.sensor("angular-velocity").data.astype(np.float32)
        imu_gravity = quat_apply_inverse(
            self.data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
        ).astype(np.float32)
        feat = np.concatenate([joint_pos, joint_vel, imu_ang_vel, imu_gravity], axis=0)
        if feat.shape[0] != self.input_dim:
            raise ValueError(f"Estimator feature dim mismatch: got {feat.shape[0]}, expected {self.input_dim}")
        feat_norm = (feat - self.x_mean) / self.x_std
        return feat_norm.astype(np.float32)

    def estimate_velocity(self) -> np.ndarray:
        feat_norm = self.get_estimator_feature()
        self.estimator_history = np.roll(self.estimator_history, -1, axis=0)
        self.estimator_history[-1] = feat_norm

        x = torch.from_numpy(self.estimator_history).unsqueeze(0)
        with torch.no_grad():
            y_norm = self.estimator(x).cpu().numpy()[0]
        y = y_norm * self.y_std + self.y_mean
        return y.astype(np.float32)

    def get_ground_truth_body_velocity(self) -> np.ndarray:
        base_vel_world = self.data.qvel[:3].astype(np.float32)
        quat_wxyz = self.data.qpos[3:7].astype(np.float32)
        quat_xyzw = quat_wxyz[[1, 2, 3, 0]]
        return quat_apply_inverse(quat_xyzw, base_vel_world).astype(np.float32)

    def run(self) -> None:
        print("[INFO] Running sim2sim with velocity estimator...")
        while self.data.time < self.cfg.sim.sim_duration:
            self._update_cmd_from_joystick()
            obs_history = self.get_policy_obs()
            obs_tensor = torch.tensor(obs_history, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action_tensor = self.policy(obs_tensor).cpu().numpy()[0]

            self.action[:] = np.clip(action_tensor[:20], -self.cfg.sim.clip_actions, self.cfg.sim.clip_actions)
            actions_scaled = self.action * self.cfg.sim.action_scale
            target_dof_pos = actions_scaled[self.isaac_to_mujoco_idx] + self.default_dof_pos

            for _ in range(self.cfg.sim.decimation):
                step_t0 = time.perf_counter()
                tau = pd_control(
                    target_dof_pos,
                    self.data.qpos[7:],
                    self.kps,
                    np.zeros_like(self.kds),
                    self.data.qvel[6:],
                    self.kds,
                )
                self.data.ctrl = tau
                mujoco.mj_step(self.model, self.data)

                if self.viewer is not None:
                    if self.use_legacy_viewer:
                        self.viewer.render()
                    else:
                        if not self.viewer.is_running():
                            print("\n[INFO] Viewer closed. Exiting.")
                            return
                        self.viewer.sync()

                    elapsed = time.perf_counter() - step_t0
                    sleep_time = self.cfg.sim.dt - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)

            est_v = self.estimate_velocity()
            gt_v = self.get_ground_truth_body_velocity()
            print(
                "\r"
                f"t={self.data.time:6.2f}s | "
                f"cmd=[{self.cmd_vel[0]: .2f},{self.cmd_vel[1]: .2f},{self.cmd_vel[2]: .2f}] | "
                f"est=[{est_v[0]: .3f},{est_v[1]: .3f},{est_v[2]: .3f}] | "
                f"gt=[{gt_v[0]: .3f},{gt_v[1]: .3f},{gt_v[2]: .3f}]",
                end="",
                flush=True,
            )

        print("\n[INFO] Simulation finished.")

    def close(self) -> None:
        if self.joystick is not None:
            try:
                self.joystick.quit()
            except Exception:
                pass
        try:
            pygame.quit()
        except Exception:
            pass
        if self.viewer is not None and hasattr(self.viewer, "close"):
            self.viewer.close()


def parse_args() -> argparse.Namespace:
    root_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run sim2sim with trained velocity estimator.")
    parser.add_argument("--policy", type=str, default=str(root_dir / "足球策略文件汇总" / "AMP_policy" / "policy.pt"), help="TorchScript policy path")
    parser.add_argument("--model", type=str, default=str(root_dir / "pi_plus" / "pi_plus.xml"), help="MuJoCo XML model path")
    parser.add_argument("--estimator-pt", type=str, default=str(root_dir / "trained_models" / "odom_velocity_model.pt"), help="Trained estimator TorchScript path")
    parser.add_argument("--stats", type=str, default=str(root_dir / "trained_models" / "normalization_stats.npz"), help="Normalization stats path")
    parser.add_argument("--duration", type=float, default=30.0, help="Simulation duration in seconds")
    parser.add_argument("--est-seq-len", type=int, default=10, help="Estimator input sequence length")
    parser.add_argument("--cmd-x", type=float, default=0.6, help="Commanded forward speed for policy")
    parser.add_argument("--cmd-y", type=float, default=0.0, help="Commanded lateral speed for policy")
    parser.add_argument("--cmd-yaw", type=float, default=0.0, help="Commanded yaw rate for policy")
    parser.add_argument("--no-view", action="store_true", help="Disable MuJoCo viewer")
    parser.add_argument("--no-joystick", action="store_true", help="Disable joystick control")
    parser.add_argument("--joystick-deadzone", type=float, default=0.12, help="Joystick deadzone threshold")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.policy):
        raise FileNotFoundError(f"Policy not found: {args.policy}")
    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"MuJoCo model not found: {args.model}")
    if not os.path.isfile(args.estimator_pt):
        raise FileNotFoundError(f"Estimator pt not found: {args.estimator_pt}")
    if not os.path.isfile(args.stats):
        raise FileNotFoundError(f"Stats file not found: {args.stats}")

    cfg = SimToSimCfg()
    cfg.sim.sim_duration = args.duration

    runner = VelocityEstimatorRunner(
        cfg=cfg,
        policy_path=args.policy,
        estimator_path=args.estimator_pt,
        stats_path=args.stats,
        model_path=args.model,
        cmd_vel=np.array([args.cmd_x, args.cmd_y, args.cmd_yaw], dtype=np.float32),
        est_seq_len=args.est_seq_len,
        view=(not args.no_view),
        joystick=(not args.no_joystick),
        joystick_deadzone=args.joystick_deadzone,
    )

    try:
        runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
