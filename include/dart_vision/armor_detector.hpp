#ifndef DART_VISION_ARMOR_DETECTOR_HPP
#define DART_VISION_ARMOR_DETECTOR_HPP

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include <opencv2/core.hpp>

#include "dart_vision/types.hpp"

namespace dart_vision
{

struct ArmorConfig
{
  bool enabled = true;
  std::string model_path = "assets/yolo26.xml";
  std::string device = "CPU";
  int infer_threads = 4;
  bool bind_big_cores = true;

  std::string letterbox = "center"; // "center" | "top_left"
  int pad_value = -1;               // <0 表示读取模型元数据
  // 仅作用于装甲板推理输入的软件提亮（绿灯链路共享相机、不被提亮）
  float brightness_gain = 1.25f;

  float min_confidence = 0.45f;
  float nms_threshold = 0.45f;
  std::string nms = "auto";         // "auto" | "none" | "classwise"
  float min_keypoint_vis = 0.3f;
  std::string center_mode = "auto"; // "auto" | "diagonal" | "mean"

  // 类别（数字）时间稳定：跨帧投票窗口、最少票数帧、切换挑战者所需领先倍数
  int class_vote_window = 8;
  int class_min_frames = 3;
  float class_switch_margin = 1.25f;

  // 时序跟踪参数（与绿灯一致）：命中确认、允许丢失帧数、同目标关联最大中心位移
  int track_min_hits = 2;
  int track_max_gap = 2;
  float track_max_dist_px = 120.0f;

  std::string target_color = "any";       // "any" | "red" | "blue"
  std::vector<std::string> allowed_names; // 空表示允许全部类别

  // 诊断：命中帧原图落盘（上限 debug_save_max 张），用于离线复核数字识别
  bool debug_save_frames = false;
  std::string debug_save_dir = "captures/armor_debug";
  int debug_save_max = 30;
};

class ArmorDetector
{
public:
  explicit ArmorDetector(const ArmorConfig & cfg);
  explicit ArmorDetector(const std::string & detector_yaml_path);
  ~ArmorDetector();

  ArmorDetector(const ArmorDetector &) = delete;
  ArmorDetector & operator=(const ArmorDetector &) = delete;

  std::vector<ArmorDetection> detect(const cv::Mat & bgr_img);

  bool enabled() const { return cfg_.enabled; }
  bool ready() const;

private:
  static ArmorConfig load_config(const std::string & detector_yaml_path);

  ArmorConfig cfg_;
  std::unordered_set<std::string> allowed_name_set_;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dart_vision

#endif  // DART_VISION_ARMOR_DETECTOR_HPP