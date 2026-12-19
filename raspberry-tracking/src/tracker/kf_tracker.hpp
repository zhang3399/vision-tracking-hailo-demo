#ifndef KF_TRACKER_HPP
#define KF_TRACKER_HPP

#include <Eigen/Dense>
#include <cmath>
#include "common/common.hpp"

// ============================================================
// 1D 匀速卡尔曼滤波（角度域），云台跟踪用
//   状态 x = [theta, omega]^T   (rad, rad/s)
//   q_ : 目标角加速度标准差 (rad/s^2)
//   r_ : 观测噪声标准差 (rad)
// 方位角 az、俯仰角 el 各用一个实例，两者独立。
// ============================================================
class KF1D
{
public:
    explicit KF1D(float q = 2.0f, float r = 0.006f);

    void init(float z);          // 用第一帧测量初始化
    void reset();                // 丢弃状态
    void predict(float dt);      // 预测到下一帧（dt 用实测帧间隔）
    void update(float z);        // 用本帧测量修正

    bool  ok()  const { return valid_; }
    float pos() const { return x_(0); }
    float vel() const { return x_(1); }

private:
    Eigen::Vector2f x_;
    Eigen::Matrix2f P_;
    float q_, r_;
    bool  valid_ = false;
};

// ============================================================
// 4 维像素域匀速卡尔曼跟踪器（原版，未引入云台时使用）
//   状态 [cx, cy, vx, vy]，观测来自检测框中心（像素）
//   保留原接口：init(bbox) / predict() / update(bbox) / getCenter()
// ============================================================
class KFTracker
{
public:
    /**
     * @param dt      帧间隔时间，单位 s
     * @param sigma   目标加速度标准差，单位 px/s²
     * @param w       检测中心抖动标准差，单位 px
     */
    KFTracker(float dt = 0.1f, float sigma = 100.0f, float w = 1.0f);

    void init(const BBox& bbox);      // 初始化状态
    void predict();                   // 预测（用构造时的 dt 或上次实测 dt）
    void predict(float dt);           // 预测（用本帧实测 dt，推荐）
    void update(const BBox& bbox);    // 用检测框中心修正
    void getCenter(float& cx, float& cy) const { cx = x(0); cy = x(1); }

private:
    void rebuild(float dt);           // 按 dt 重建 A 和 Q

    float dt_, sigma_, w_;
    // 状态向量：[cx, cy, vx, vy]
    Eigen::Vector4f x;
    // P：估计协方差
    Eigen::Matrix4f P;
    // A：状态转移矩阵（匀速）
    Eigen::Matrix4f A;
    // H：观测矩阵（取 cx, cy）
    Eigen::Matrix<float, 2, 4> H;
    // Q：过程噪声协方差
    Eigen::Matrix4f Q;
    // R：观测噪声协方差
    Eigen::Matrix2f R;
};

#endif
