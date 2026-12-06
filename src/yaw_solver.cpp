#include "dart_vision/yaw_solver.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <yaml-cpp/yaml.h>

namespace dart_vision
{

namespace
{
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
}

double YawSolver::ScalarFilter::update(double raw, double alpha, double jump_reset_deg)
{
  lost_count = 0;
  if (!initialized || alpha >= 0.999 || std::abs(raw - value) > jump_reset_deg) {
    value = raw;
    initialized = true;
  } else {
    value = alpha * raw + (1.0 - alpha) * value;
  }
  return value;
}

void YawSolver::ScalarFilter::mark_lost(int max_lost_frames)
{
  if (!initialized) return;
  ++lost_count;
  if (lost_count > max_lost_frames) {
    initialized = false;
    lost_count = 0;
  }
}

YawSolver::YawSolver(const std::string & camera_yaml_path, const std::string & detector_yaml_path)
{
  // 1. 加载相机内参与畸变系数
  YAML::Node cam_root = YAML::LoadFile(camera_yaml_path);
  if (!cam_root["camera_matrix"] || cam_root["camera_matrix"].size() != 9) {
    throw std::runtime_error("[YawSolver] Invalid camera_matrix (expected 9 elements) in " + camera_yaml_path);
  }
  if (!cam_root["distort_coeffs"] || cam_root["distort_coeffs"].size() < 4) {
    throw std::runtime_error("[YawSolver] Invalid distort_coeffs (expected >=4 elements) in " + camera_yaml_path);
  }

  auto K_vec = cam_root["camera_matrix"].as<std::vector<double>>();
  auto D_vec = cam_root["distort_coeffs"].as<std::vector<double>>();

  camera_matrix_ = cv::Mat(3, 3, CV_64F);
  for (int i = 0; i < 9; ++i) {
    camera_matrix_.at<double>(i / 3, i % 3) = K_vec[i];
  }

  dist_coeffs_ = cv::Mat(1, static_cast<int>(D_vec.size()), CV_64F);
  for (size_t i = 0; i < D_vec.size(); ++i) {
    dist_coeffs_.at<double>(0, static_cast<int>(i)) = D_vec[i];
  }

  fx_ = camera_matrix_.at<double>(0, 0);
  fy_ = camera_matrix_.at<double>(1, 1);
  cx_ = camera_matrix_.at<double>(0, 2);
  cy_ = camera_matrix_.at<double>(1, 2);

  // 2. 加载 Yaw 符号与滤波参数
  YAML::Node det_root = YAML::LoadFile(detector_yaml_path);
  if (det_root["yaw_solver"]) {
    auto n = det_root["yaw_solver"];
    if (n["yaw_sign"]) cfg_.yaw_sign = (n["yaw_sign"].as<double>() >= 0.0) ? 1.0 : -1.0;
    if (n["smooth_alpha"]) cfg_.smooth_alpha = std::clamp(n["smooth_alpha"].as<double>(), 0.01, 1.0);
    if (n["max_lost_frames"]) cfg_.max_lost_frames = std::max(0, n["max_lost_frames"].as<int>());
    if (n["jump_reset_deg"]) cfg_.jump_reset_deg = std::max(0.05, n["jump_reset_deg"].as<double>());
  }

  std::cout << "[YawSolver] Loaded intrinsics: fx=" << fx_ << ", fy=" << fy_
            << ", cx=" << cx_ << ", cy=" << cy_
            << ", yaw_sign=" << cfg_.yaw_sign
            << ", alpha=" << cfg_.smooth_alpha << std::endl;
}

YawEstimate YawSolver::solve_pixel(const cv::Point2f & pixel) const
{
  std::vector<cv::Point2f> src = {pixel};
  std::vector<cv::Point2f> dst;

  // 不传入 R 和 P：直接输出归一化相机坐标系下的无畸变坐标 (x_n, y_n)
  cv::undistortPoints(src, dst, camera_matrix_, dist_coeffs_);

  const double x_n = static_cast<double>(dst[0].x);
  const double y_n = static_cast<double>(dst[0].y);

  YawEstimate est;
  est.valid = true;
  est.delta_u_px = static_cast<double>(pixel.x) - cx_;
  est.delta_v_px = static_cast<double>(pixel.y) - cy_;
  est.raw_yaw_deg = cfg_.yaw_sign * std::atan2(x_n, 1.0) * kRadToDeg;
  est.yaw_deg = est.raw_yaw_deg;
  est.pitch_deg = -std::atan2(y_n, 1.0) * kRadToDeg;  // 图像向上为正 Pitch
  return est;
}

void YawSolver::process(FrameOutput & frame_output)
{
  // 1. 解算所有引导灯，并对主目标应用独立滤波
  for (auto & light : frame_output.lights) {
    light.yaw = solve_pixel(light.center);
  }
  if (!frame_output.lights.empty()) {
    frame_output.lights[0].yaw.yaw_deg = light_filter_.update(
      frame_output.lights[0].yaw.raw_yaw_deg, cfg_.smooth_alpha, cfg_.jump_reset_deg);
  } else {
    light_filter_.mark_lost(cfg_.max_lost_frames);
  }

  // 2. 解算所有装甲板，并对主目标应用独立滤波
  for (auto & armor : frame_output.armors) {
    armor.yaw = solve_pixel(armor.center);
  }
  if (!frame_output.armors.empty()) {
    frame_output.armors[0].yaw.yaw_deg = armor_filter_.update(
      frame_output.armors[0].yaw.raw_yaw_deg, cfg_.smooth_alpha, cfg_.jump_reset_deg);
  } else {
    armor_filter_.mark_lost(cfg_.max_lost_frames);
  }
}

}  // namespace dart_vision
