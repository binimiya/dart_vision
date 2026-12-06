#ifndef DART_VISION_YAW_SOLVER_HPP
#define DART_VISION_YAW_SOLVER_HPP

#include <string>

#include <opencv2/core.hpp>

#include "dart_vision/types.hpp"

namespace dart_vision
{

struct YawSolverConfig
{
  double yaw_sign = 1.0;        // +1.0: 目标在光轴右侧为正；-1.0: 反转符号
  double smooth_alpha = 0.5;    // EMA 滤波系数 ∈ (0, 1]，1.0 表示不滤波
  int max_lost_frames = 5;      // 连续丢失超过该帧数后重置滤波器
  double jump_reset_deg = 0.8;  // 单帧跳变超过该角度（度）后重置滤波器
};

class YawSolver
{
public:
  YawSolver(const std::string & camera_yaml_path, const std::string & detector_yaml_path);

  // 对单个像素点执行去畸变并解算相对光轴中心的角度差值（未滤波）
  YawEstimate solve_pixel(const cv::Point2f & pixel) const;

  // 为整帧的引导灯与装甲板解算 Yaw，并分别对主目标做独立平滑滤波
  void process(FrameOutput & frame_output);

  cv::Point2f principal_point() const { return cv::Point2f(static_cast<float>(cx_), static_cast<float>(cy_)); }
  double fx() const { return fx_; }
  double fy() const { return fy_; }
  double yaw_sign() const { return cfg_.yaw_sign; }

private:
  struct ScalarFilter
  {
    bool initialized = false;
    double value = 0.0;
    int lost_count = 0;

    double update(double raw, double alpha, double jump_reset_deg);
    void mark_lost(int max_lost_frames);
  };

  cv::Mat camera_matrix_;
  cv::Mat dist_coeffs_;
  double fx_ = 14492.75;
  double fy_ = 14492.75;
  double cx_ = 720.0;
  double cy_ = 540.0;

  YawSolverConfig cfg_;
  ScalarFilter light_filter_;
  ScalarFilter armor_filter_;
};

}  // namespace dart_vision

#endif  // DART_VISION_YAW_SOLVER_HPP
