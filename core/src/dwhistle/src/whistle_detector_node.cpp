// whistle_detector_node.cpp
// ROS 节点：实时哨音检测，检测到哨音时发布 std_msgs::Bool (true)

#include <iostream>
#include <vector>
#include <cmath>
#include <atomic>
#include <csignal>
#include <cstring>
#include <complex>
#include <numeric>
#include <algorithm>
#include <pulse/simple.h>
#include <pulse/error.h>

#include <ros/ros.h>
#include <std_msgs/Bool.h>

// ========== 以下为哨音检测核心算法（与原独立程序相同） ==========

// 迭代 FFT（Cooley–Tukey，原位变换，仅支持 2 的幂）
void fft(std::vector<std::complex<double>>& data, bool inverse) {
    size_t n = data.size();
    if (n == 0 || (n & (n - 1)) != 0) {
        ROS_ERROR("FFT length must be a power of 2.");
        return;
    }

    // 位反转置换
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(data[i], data[j]);
    }

    // 蝶形运算
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = 2 * M_PI / len * (inverse ? -1 : 1);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1);
            for (size_t j = 0; j < len / 2; ++j) {
                std::complex<double> u = data[i + j];
                std::complex<double> v = data[i + j + len / 2] * w;
                data[i + j] = u + v;
                data[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }

    if (inverse) {
        for (auto& x : data)
            x /= static_cast<double>(n);
    }
}

// 汉宁窗（减少频谱泄漏）
void apply_hann_window(std::vector<double>& samples) {
    size_t n = samples.size();
    for (size_t i = 0; i < n; ++i) {
        double hann = 0.5 * (1.0 - std::cos(2.0 * M_PI * i / (n - 1)));
        samples[i] *= hann;
    }
}

// 检测哨音：对 samples 进行 FFT，计算 2000–5000 Hz 频段能量占比
bool detect_whistle(const std::vector<double>& samples, int fs, double threshold) {
    size_t n = samples.size();
    if (n == 0) return false;

    std::vector<std::complex<double>> freq_data(n);
    for (size_t i = 0; i < n; ++i) {
        freq_data[i] = std::complex<double>(samples[i], 0.0);
    }

    fft(freq_data, false);

    std::vector<double> energy(n / 2 + 1, 0.0);
    double total_energy = 0.0;
    for (size_t i = 0; i <= n / 2; ++i) {
        double real = freq_data[i].real();
        double imag = freq_data[i].imag();
        energy[i] = real * real + imag * imag;
        total_energy += energy[i];
    }

    if (total_energy < 1e-9) return false;

    double freq_res = static_cast<double>(fs) / n;
    int low_bin = static_cast<int>(std::ceil(2000.0 / freq_res));
    int high_bin = static_cast<int>(std::floor(5000.0 / freq_res));
    low_bin = std::max(low_bin, 0);
    high_bin = std::min(high_bin, static_cast<int>(n / 2));

    double target_energy = 0.0;
    for (int i = low_bin; i <= high_bin; ++i) {
        target_energy += energy[i];
    }

    double ratio = target_energy / total_energy;
    // 可选的调试输出（取消注释以查看实时能量比）
    // ROS_DEBUG("Energy ratio (2000-5000Hz): %.3f", ratio);

    return ratio > threshold;
}

// ========== ROS 节点主函数 ==========

int main(int argc, char** argv) {
    // 初始化 ROS 节点
    ros::init(argc, argv, "whistle_detector_node");
    ros::NodeHandle nh("~");  // 使用私有命名空间，方便参数配置

    // 从参数服务器读取可配置参数（带默认值）
    int sample_rate = 44100;          // 采样率 (Hz)
    int frame_size = 2048;            // 每帧样本数（2 的幂）
    double threshold = 0.7;           // 哨音判定阈值
    std::string audio_device = "";    // 空字符串表示 PulseAudio 默认设备

    nh.getParam("sample_rate", sample_rate);
    nh.getParam("frame_size", frame_size);
    nh.getParam("threshold", threshold);
    nh.getParam("audio_device", audio_device);

    // 检查 frame_size 是否为 2 的幂
    if ((frame_size & (frame_size - 1)) != 0) {
        ROS_ERROR("frame_size must be a power of 2. | now: %d", frame_size);
        return 1;
    }

    // 创建发布者：话题名为 "whistle_detected"，消息类型 std_msgs::Bool
    ros::Publisher whistle_pub = nh.advertise<std_msgs::Bool>("whistle_detected", 10);

    // 配置 PulseAudio 采样规格
    pa_sample_spec ss = {
        .format = PA_SAMPLE_S16LE,
        .rate = sample_rate,
        .channels = 1
    };

    // 打开 PulseAudio 录音流
    int error;
    pa_simple* s = pa_simple_new(nullptr,
                                 "WhistleDetectorNode",
                                 PA_STREAM_RECORD,
                                 audio_device.empty() ? nullptr : audio_device.c_str(),
                                 "Microphone Input",
                                 &ss,
                                 nullptr,
                                 nullptr,
                                 &error);
    if (!s) {
        ROS_ERROR("pa_simple_new failed: %s", pa_strerror(error));
        return 1;
    }

    ROS_INFO("whistle_detector_node has launched successfully");
    ROS_INFO("Sampling rate: %d Hz, Frame length: %d, Threshold: %.2f", sample_rate, frame_size, threshold);
    ROS_INFO("listening topic: %s/whistle_detected", nh.getNamespace().c_str());

    // 缓冲区
    std::vector<int16_t> pcm_buffer(frame_size);
    std::vector<double> samples(frame_size);

    // 主循环（ROS 控制退出）
    while (ros::ok()) {
        // 从麦克风读取一帧
        int ret = pa_simple_read(s, pcm_buffer.data(),
                                 frame_size * sizeof(int16_t), &error);
        if (ret < 0) {
            ROS_ERROR("pa_simple_read failed: %s", pa_strerror(error));
            break;
        }

        // 转换为 double 并归一化
        for (int i = 0; i < frame_size; ++i) {
            samples[i] = pcm_buffer[i] / 32768.0;
        }

        // 加窗
        apply_hann_window(samples);

        // 检测哨音
        if (detect_whistle(samples, sample_rate, threshold)) {
            std_msgs::Bool msg;
            msg.data = true;
            whistle_pub.publish(msg);
            ROS_INFO("Whistle detected! Message published.");
        }

        // 处理 ROS 回调（本例无订阅者，但保持响应性）
        ros::spinOnce();
    }

    // 清理资源
    pa_simple_free(s);
    ROS_INFO("Whistle detection node has exited.");
    return 0;
}