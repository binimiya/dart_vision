#ifndef DART_VISION_TYPES_HPP
#define DART_VISION_TYPES_HPP

#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace dart_vision
{

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

enum class TargetKind
{
  GuideLight = 0,
  ArmorPlate = 1
};

struct YawEstimate
{
  bool valid = false;
  double raw_yaw_deg = 0.0;       // 当前帧直接解算的水平偏航角差值（度）
  double yaw_deg = 0.0;           // 滤波后的水平偏航角差值（度）
  double pitch_deg = 0.0;         // 俯仰角差值（度，上方为正，辅助调试用）
  double delta_u_px = 0.0;        // 相对标定主点 cx 的水平像素差值
  double delta_v_px = 0.0;        // 相对标定主点 cy 的垂直像素差值
};

// 引导灯结果来自哪条分支：纯 OpenCV / 纯 YOLO / 两者互认
enum class LightSource
{
  Hsv = 0,
  Yolo = 1,
  Hybrid = 2
};

struct GuideLightDetection
{
  cv::Point2f center{0.0f, 0.0f}; // 亚像素加权质心
  cv::Rect bbox;
  double area = 0.0;
  double circularity = 0.0;
  double halo_green_ratio = 0.0;
  double score = 0.0;
  YawEstimate yaw;

  LightSource source = LightSource::Hsv; // 结果来源（调试与统计用）
  float yolo_score = 0.0f;               // 对应 YOLO 框的置信度，0 表示无
};

struct ArmorDetection
{
  int class_id = -1;
  std::string color;              // "red" | "blue"
  std::string name;               // "one".."five", "sentry", "outpost", "base"
  float confidence = 0.0f;
  cv::Rect bbox;
  std::array<cv::Point2f, 4> keypoints{}; // 顺序：TL, TR, BR, BL
  std::array<float, 4> keypoint_visibility{{1.0f, 1.0f, 1.0f, 1.0f}};
  bool has_keypoint_visibility = false;
  bool center_from_fallback = false;      // 角点不可信时回退到 bbox 中心
  bool held = false;                      // 本帧未命中，沿用上一帧结果
  cv::Point2f center{0.0f, 0.0f};         // 四点对角线交点（透视几何中心）
  YawEstimate yaw;
};

// 预留给后续电控串口 / ROS 2 通信的统一输出帧结构
struct FrameOutput
{
  uint64_t frame_id = 0;
  TimePoint timestamp{};
  double fps = 0.0;
  double detect_ms = 0.0;      // 检测总耗时（HSV + 绿灯 YOLO + 装甲板 + yaw）
  double grab_ms = 0.0;        // 从相机取一帧
  double hsv_ms = 0.0;         // 其中：HSV 绿灯分割
  double draw_ms = 0.0;        // 绘制叠加层
  double show_ms = 0.0;        // 送显（含 waitKey）
  double rec_ms = 0.0;         // 素材录制写盘（视频编码 + 抽帧）
  double armor_ms = 0.0;       // 装甲板 YOLO 推理（仅在跑的那一帧）

  std::vector<GuideLightDetection> lights; // 按评分从高到低排序，[0] 为主目标
  std::vector<ArmorDetection> armors;      // 按置信度从高到低排序，[0] 为主目标
  std::optional<cv::Rect> armor_roi;       // 由绿引导灯锚定的装甲板 ROI（空表示全图）

  // 绿灯 YOLO 分支本帧状态（未启用时恒为 false/0）
  bool green_yolo_ran = false;
  double green_yolo_ms = 0.0;
  cv::Rect green_yolo_roi;

  std::optional<GuideLightDetection> primary_light() const
  {
    if (lights.empty()) return std::nullopt;
    return lights.front();
  }

  std::optional<ArmorDetection> primary_armor() const
  {
    if (armors.empty()) return std::nullopt;
    return armors.front();
  }
};

}  // namespace dart_vision

#endif  // DART_VISION_TYPES_HPP
