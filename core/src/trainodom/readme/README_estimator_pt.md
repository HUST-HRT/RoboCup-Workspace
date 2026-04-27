# 速度估计模型使用说明（estimator-pt）

本说明面向以下文件：
- 运行脚本：[sim2sim_velocity_estimator.py](sim2sim_velocity_estimator.py)
- 训练脚本：[train_odom_velocity_model.py](train_odom_velocity_model.py)

目标：说明 odom_velocity_model.pt 应该如何使用，包括输入、输出、参数与常见问题。

## 1. 模型文件与关系

速度估计模型最少需要两个文件：
- 模型文件：trained_models/odom_velocity_model.pt
- 归一化参数：trained_models/normalization_stats.npz

可选文件：
- ONNX 模型：trained_models/odom_velocity_model.onnx

说明：
- pt 模型输出的是归一化空间的速度，运行脚本会使用 normalization_stats.npz 做反归一化。
- 如果只加载 pt 而不加载 stats，输出数值不可直接当真实速度使用。

## 2. estimator-pt 的输入与输出

### 2.1 输入张量形状

pt 模型输入形状为：
- [batch, seq_len, 46]

其中：
- batch：批大小
- seq_len：时间窗口长度，必须与训练时一致（默认 10）
- 46：每帧特征维度

### 2.2 每帧 46 维特征顺序

来自运行脚本中的 get_estimator_feature，顺序固定：
1. joint_pos：20 维
2. joint_vel：20 维
3. imu_ang_vel：3 维
4. imu_gravity：3 维

拼接后共 46 维。

### 2.3 归一化

输入归一化公式：
- x_norm = (x - x_mean) / x_std

输出反归一化公式：
- y = y_norm * y_std + y_mean

其中 x_mean、x_std、y_mean、y_std 全部来自 normalization_stats.npz。

### 2.4 输出含义

模型输出形状为：
- [batch, 3]

三维顺序为：
1. vx（机体坐标系前向速度）
2. vy（机体坐标系侧向速度）
3. wz（机体坐标系偏航角速度）

单位通常为 m/s, m/s, rad/s。

## 3. 在 sim2sim 中使用 estimator-pt

运行命令（默认使用 trained_models）：

python sim2sim_velocity_estimator.py

默认行为：
- 默认打开可视化
- 默认 duration=30 秒
- 默认启用手柄控制
- 默认模型路径：
  - trained_models/odom_velocity_model.pt
  - trained_models/normalization_stats.npz

终端会单行刷新输出：
- cmd：当前控制命令
- est：估计速度
- gt：仿真真值速度（机体系）

## 4. 关键参数说明

来自 [sim2sim_velocity_estimator.py](sim2sim_velocity_estimator.py) 的参数：

- --estimator-pt
  - 速度估计 pt 模型路径
  - 默认：trained_models/odom_velocity_model.pt

- --stats
  - 归一化参数路径
  - 默认：trained_models/normalization_stats.npz

- --est-seq-len
  - 估计模型输入序列长度
  - 必须与训练时 seq_len 相同
  - 默认：10

- --duration
  - 仿真时长（秒）
  - 默认：30

- --no-view
  - 关闭可视化

- --no-joystick
  - 关闭手柄控制，使用固定 cmd 参数

- --cmd-x --cmd-y --cmd-yaw
  - 当关闭手柄或手柄不可用时使用的固定速度命令

- --joystick-deadzone
  - 手柄死区阈值
  - 默认：0.12

## 5. 常见报错与排查

### 5.1 输入维度不匹配

典型报错：Expected estimator input_dim=66
（新版本为 Expected estimator input_dim=46）

排查：
1. 确认训练输入字段是 joint_pos/joint_vel/imu_ang_vel/imu_gravity（不包含 action）
2. 确认模型与 stats 是同一轮训练导出的
3. 确认特征拼接顺序未改动

### 5.2 序列长度不匹配

表现：估计结果异常或报形状错误。

排查：
1. 查看训练时的 seq_len
2. 运行时用相同的 --est-seq-len

### 5.3 估计数值明显偏离

排查：
1. 是否忘记加载或错误加载 stats
2. 是否混用了其他实验目录下的 pt 与 stats
3. 数据分布是否与训练集差异过大

## 6. ONNX 使用说明

如果使用 onnx 文件（trained_models/odom_velocity_model.onnx）：
- 输入仍是 [batch, seq_len, 46] 的归一化特征
- 输出是 [batch, 3] 的归一化速度
- 推理后同样需要按 y_std、y_mean 做反归一化

也就是说，ONNX 与 pt 的输入输出语义一致，差别仅在推理后端。

## 7. 推荐实践

1. 每次训练导出后，将 pt 与 stats 放在同一目录，避免错配。
2. 推理脚本里打印 est 与 gt 对比，先确认量纲和数值范围再接入定位。
3. 新模型上线前先跑无可视化短测：
   - python sim2sim_velocity_estimator.py --no-view --duration 10
4. 若手柄干扰测试，可禁用手柄并固定命令：
   - python sim2sim_velocity_estimator.py --no-joystick --cmd-x 0.6 --cmd-y 0.0 --cmd-yaw 0.0
