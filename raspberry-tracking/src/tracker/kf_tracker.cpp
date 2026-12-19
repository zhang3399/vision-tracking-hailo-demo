#include "kf_tracker.hpp"

namespace {
constexpr float kPi = 3.14159265358979323846f;
}

// ============================================================
// KF1D（角度域）
// ============================================================
KF1D::KF1D(float q, float r) : q_(q), r_(r)
{
    x_.setZero();
    P_.setIdentity();
}

void KF1D::init(float z)
{
    x_ << z, 0.f;
    P_.setZero();
    P_(0, 0) = r_ * r_;      // 位置初始不确定度 = 观测噪声
    P_(1, 1) = q_ * q_;      // 速度初始不确定度 = 一个加速度量级
    valid_ = true;
}

void KF1D::reset()
{
    valid_ = false;
    x_.setZero();
    P_.setIdentity();
}

void KF1D::predict(float dt)
{
    if (!valid_ || dt <= 0.f) return;

    Eigen::Matrix2f A;
    A << 1.f, dt,
         0.f, 1.f;

    const float t2 = dt * dt;
    const float t3 = t2 * dt;
    const float t4 = t2 * t2;
    Eigen::Matrix2f Q;
    Q << q_ * q_ * t4 / 4.f, q_ * q_ * t3 / 2.f,
         q_ * q_ * t3 / 2.f, q_ * q_ * t2;

    x_ = A * x_;
    P_ = A * P_ * A.transpose() + Q;
}

void KF1D::update(float z)
{
    if (!valid_) { init(z); return; }

    // 角度差回绕到 (-pi, pi]，避免跨越 ±pi 时跳变
    const float y = std::remainder(z - x_(0), 2.0f * kPi);

    Eigen::Matrix<float, 1, 2> H;
    H << 1.f, 0.f;

    const float S = (H * P_ * H.transpose())(0, 0) + r_ * r_;
    const Eigen::Vector2f K = (P_ * H.transpose()) / S;

    x_ = x_ + K * y;

    // Joseph 形式，保证 P 对称正定
    const Eigen::Matrix2f I = Eigen::Matrix2f::Identity();
    const Eigen::Matrix2f IKH = I - K * H;
    P_ = IKH * P_ * IKH.transpose() + (K * K.transpose()) * (r_ * r_);
}

// ============================================================
// KFTracker（像素域，原版）
// ============================================================
KFTracker::KFTracker(float dt, float sigma, float w)
{
    dt_ = dt;
    sigma_ = sigma;
    w_ = w;

    // H：观测只取 cx、cy
    H.setZero();
    H(0, 0) = 1.0f;
    H(1, 1) = 1.0f;

    // 观测噪声 R
    R = Eigen::Matrix2f::Identity() * (w_ * w_);

    rebuild(dt_);
}

// 按 dt 重建 A、Q（每帧调一次，4x4 运算，开销可忽略）
void KFTracker::rebuild(float dt)
{
    if (dt <= 1e-4f) return;
    dt_ = dt;

    // F = A：匀速模型
    A = Eigen::Matrix4f::Identity();
    A(0, 2) = dt;
    A(1, 3) = dt;

    const float t4 = dt * dt * dt * dt;
    const float t3 = dt * dt * dt;
    const float t2 = dt * dt;
    // 过程噪声 Q（标准 WNA 模型，对称）
    Q << t4 / 4, 0,      t3 / 2, 0,
         0,      t4 / 4, 0,      t3 / 2,
         t3 / 2, 0,      t2,     0,
         0,      t3 / 2, 0,      t2;
    Q *= sigma_ * sigma_;
}

void KFTracker::init(const BBox& bbox)
{
    // 初始化状态：中心由检测框给出，初始速度为 0
    x << bbox.cx(), bbox.cy(), 0.f, 0.f;

    // 初始化协方差 P
    P = Eigen::Matrix4f::Identity();
    P.block<2, 2>(0, 0) *= 1.0f;
    P.block<2, 2>(2, 2) *= 10.0f;
}

void KFTracker::predict()
{
    x = A * x;
    P = A * P * A.transpose() + Q;
}

void KFTracker::predict(float dt)
{
    rebuild(dt);
    predict();
}

void KFTracker::update(const BBox& bbox)
{
    Eigen::Vector2f z;
    z << bbox.cx(), bbox.cy();

    const Eigen::Matrix2f S = H * P * H.transpose() + R;
    const Eigen::Matrix<float, 4, 2> K = P * H.transpose() * S.inverse();

    const Eigen::Vector2f y = z - H * x;
    x = x + K * y;

    // Joseph 形式协方差更新
    const Eigen::Matrix4f I = Eigen::Matrix4f::Identity();
    const Eigen::Matrix4f I_KH = I - K * H;
    P = I_KH * P * I_KH.transpose() + K * R * K.transpose();
}
