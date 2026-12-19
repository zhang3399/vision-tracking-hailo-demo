#ifndef CAM_MODEL_HPP
#define CAM_MODEL_HPP

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>

// 单目相机模型：像素 <-> 绝对方向（az 方位角, el 俯仰角，单位 rad）
//
// 坐标系约定（机身系，与 pan=tilt=0 时的相机系重合）：
//    x 向右, y 向下, z 向前
//    az 为正 = 目标在右； el 为正 = 目标在上
//
// 内参来自 camera_calib.json（640x480 标定，RMS 重投影误差见标定日志）
class CamModel
{
public:
    CamModel();

    // 去畸变后的相机系方向（z 归一化为 1 的射线）
    Eigen::Vector3f pixelToRay(double u, double v) const;

    // 像素 -> 相对机身的绝对方向 [az, el] (rad)
    // pan_rad / tilt_rad 是当前舵机角换算成"相机光轴朝向"的角度
    Eigen::Vector2f pixelToAzEl(double u, double v, float pan_rad, float tilt_rad) const;

    // 绝对方向 -> 像素（用于把 KF 预测画到画面上）
    cv::Point2f azElToPixel(float az, float el, float pan_rad, float tilt_rad) const;

    // 相机系 -> 机身系：R = Ry(pan) * Rx(tilt)
    static Eigen::Matrix3f RcamToBase(float pan_rad, float tilt_rad);

    cv::Point2d principalPoint() const { return {cx_, cy_}; }

private:
    double fx_, fy_, cx_, cy_;
    cv::Mat K_, dist_;
};

#endif
