#include "cam_model.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

CamModel::CamModel()
{
    // 相机在云台上逆时针歪了 90° 安装。
    // 标定（camera_calib.json）是在原始 640x480 横向图下做的：
    //   fx=803.885  fy=810.488  cx=284.908  cy=244.976
    //   k1=-0.511  k2=0.530  p1=-0.005338  p2=-0.000710  k3=-0.723
    //
    // 图像逆时针转 90° 后（640x480 -> 480x640）：
    //   u' = v,  v' = (W-1) - u,   W=640
    // 内参随之旋转：
    //   fx' = fy,  fy' = fx,  cx' = cy,  cy' = (W-1) - cx
    // 切向畸变 p1/p2 按 90° 旋转互换并变号（径向 k1,k2,k3 不变）：
    //   p1' = -p2,  p2' = p1
    fx_ = 810.4880683650767;
    fy_ = 803.8854584417629;
    cx_ = 244.97629359962724;
    cy_ = 639.0 - 284.9078408900994;      // 354.0921591

    K_ = (cv::Mat_<double>(3, 3) <<
          fx_, 0.0, cx_,
          0.0, fy_, cy_,
          0.0, 0.0, 1.0);

    dist_ = (cv::Mat_<double>(1, 5) <<
             -0.5112800415086507, 0.5304844442198315,
             0.0007103904197381227, -0.0053382560808947705,
             -0.7234731661680424);
}

Eigen::Vector3f CamModel::pixelToRay(double u, double v) const
{
    std::vector<cv::Point2d> in{cv::Point2d(u, v)};
    std::vector<cv::Point2d> out;
    cv::undistortPoints(in, out, K_, dist_);
    return Eigen::Vector3f((float)out[0].x, (float)out[0].y, 1.0f);
}

Eigen::Matrix3f CamModel::RcamToBase(float pan_rad, float tilt_rad)
{
    return (Eigen::AngleAxisf(pan_rad, Eigen::Vector3f::UnitY()) *
            Eigen::AngleAxisf(tilt_rad, Eigen::Vector3f::UnitX()))
        .toRotationMatrix();
}

Eigen::Vector2f CamModel::pixelToAzEl(double u, double v,
                                      float pan_rad, float tilt_rad) const
{
    const Eigen::Vector3f d = pixelToRay(u, v).normalized();
    const Eigen::Vector3f w = RcamToBase(pan_rad, tilt_rad) * d;

    Eigen::Vector2f out;
    out(0) = std::atan2(w.x(), w.z());                                   // 方位角，右为正
    out(1) = -std::asin(std::max(-1.0f, std::min(1.0f, w.y())));         // 俯仰角，上为正
    return out;
}

cv::Point2f CamModel::azElToPixel(float az, float el,
                                  float pan_rad, float tilt_rad) const
{
    const Eigen::Vector3f wb(std::sin(az) * std::cos(el),
                             -std::sin(el),
                             std::cos(az) * std::cos(el));
    const Eigen::Vector3f dc = RcamToBase(pan_rad, tilt_rad).transpose() * wb;

    std::vector<cv::Point3f> obj{cv::Point3f(dc.x(), dc.y(), dc.z())};
    std::vector<cv::Point2f> img;
    cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat t = cv::Mat::zeros(3, 1, CV_64F);
    cv::projectPoints(obj, R, t, K_, dist_, img);
    return img[0];
}
