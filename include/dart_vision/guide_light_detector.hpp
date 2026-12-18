#ifndef DART_VISION_GUIDE_LIGHT_DETECTOR_HPP
#define DART_VISION_GUIDE_LIGHT_DETECTOR_HPP

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "dart_vision/types.hpp"

namespace dart_vision
{

struct GuideLightConfig
{
  bool enabled = true;

  int min_green_diff = 35;
  int min_green_val = 100;
  int max_blue_excess = 8;      // 允许青绿光中 B 略高于 G 的最大余量 (B - G <= max_blue_excess)，同时过滤纯蓝装甲板

  bool enable_overexposure_fusion = true;
  int bright_core_thresh = 235;
  int halo_dilate_px = 9;
  double min_halo_green_ratio = 0.12;

  int morph_close_size = 5;
  int morph_open_size = 3;
  double min_area = 15.0;
  double max_area = 80000.0;
  double min_circularity = 0.42;
  double min_solidity = 0.70;
  double max_aspect_ratio = 2.0;

  // 粗定位降采样：>1 时先在 1/downscale 图上做通道差分/阈值/形态学与轮廓，
  // 再把框乘回去、在全分辨率图上取亮度加权质心（中心精度不丢）。
  // 面积类阈值仍按原图像素理解，内部会换算；形态学核按比例缩小。
  // 只有当上一帧确认过的灯盘长边 >= small_lamp_px 时才用降采样，
  // 小灯（远距）自动走全分辨率；一帧都没找到时也会回退全分辨率重试。
  int downscale = 1;             // 1 / 2 / 4
  int full_scan_every_n = 1;     // 粗定位空手时，全分辨率兜底扫描最多每 N 帧一次（>1 省算力，检测延迟最多 1 帧）
  double downscale_small_lamp_px = 24.0;  // 灯盘小于它就走全分辨率

  // 软件 ROI：上一帧确认过灯之后，只在这个以灯为中心的窗口内做分割。
  // 像素是 1:1 裁剪（不重采样），所以远距小灯的检测能力和全图完全一致，只是算量降一个数量级。
  bool roi_follow = true;
  double roi_pad_diam = 8.0;     // 窗口边长 = 灯盘直径 × 该倍数
  int roi_min_side = 240;
  int roi_max_side = 1440;

  // 外围暗度判据：手持灯贴在黑色设备上，轮廓外一圈接近黑；
  // 墙面/海报上的绿色反光外圈仍是绿色（亮度比明显更高），据此排除墙灯。
  bool enable_dark_surround = true;
  int surround_ring_px = 6;
  double max_surround_ratio = 0.48;
  int surround_min_pixels = 30;

  // 时间一致性：同一位置连续命中 track_min_hits 帧后才输出
  int track_min_hits = 2;
  int track_max_gap = 2;
  double track_max_dist_px = 120.0;
};

class GuideLightDetector
{
public:
  explicit GuideLightDetector(const GuideLightConfig & cfg);
  explicit GuideLightDetector(const std::string & detector_yaml_path);

  std::vector<GuideLightDetection> detect(const cv::Mat & bgr_img);
  // 只处理 roi 区域（全图坐标）；窗口内部坐标在返回前已加回 offset，
  // 内部跟踪状态在窗口移动时会跟着平移，保证跨帧身份一致。
  std::vector<GuideLightDetection> detect(const cv::Mat & bgr_img, cv::Rect roi);

  const GuideLightConfig & config() const { return cfg_; }

  // 返回最近一帧的二值分割掩码（用于按 'm' 键调试阈值）
  const cv::Mat & debug_mask() const { return last_mask_; }
  bool enabled() const { return cfg_.enabled; }

private:
  static GuideLightConfig load_config(const std::string & detector_yaml_path);

  struct Track
  {
    cv::Point2f center{0.0f, 0.0f};
    uint64_t last_frame = 0;
    int hits = 0;
    double side = 0.0;   // 上一帧确认到的灯盘长边（原图像素），用于选降采样档
  };

  GuideLightConfig cfg_;
  cv::Mat last_mask_;
  cv::Rect last_roi_{};          // 上一次的 ROI（全图坐标，空表示全图）
  std::vector<Track> tracks_;
  uint64_t frame_index_ = 0;
};

}  // namespace dart_vision

#endif  // DART_VISION_GUIDE_LIGHT_DETECTOR_HPP
