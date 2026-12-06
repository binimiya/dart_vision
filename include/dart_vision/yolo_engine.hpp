#ifndef DART_VISION_YOLO_ENGINE_HPP
#define DART_VISION_YOLO_ENGINE_HPP

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace dart_vision
{

struct YoloEngineConfig
{
  std::string model_path = "assets/yolo26.xml";
  std::string device = "CPU";       // "CPU" | "GPU" | "AUTO"
  int infer_threads = 4;            // CPU 推理线程数，<=0 表示按大核数自动分配
  bool bind_big_cores = true;       // Intel 混合架构绑定 P-Core

  std::string letterbox = "center"; // "center" | "top_left"
  int pad_value = -1;               // <0 表示读取模型 rt_info 中的 pad_value

  // 可选 ROI：在送入网络前裁剪，检测结果自动映射回原图坐标。
  // roi_width/roi_height < 0 表示从 roi_x/roi_y 延伸到图像边界。
  bool roi_enabled = false;
  int roi_x = 0;
  int roi_y = 0;
  int roi_width = -1;
  int roi_height = -1;

  float min_confidence = 0.45f;
  float nms_threshold = 0.45f;
  std::string nms = "auto";         // "auto" | "none" | "classwise"
};

struct YoloModelInfo
{
  std::string path;
  std::string device;
  int input_w = 0;
  int input_h = 0;
  int num_classes = 0;
  int num_detections = 0;   // 端到端：候选框数；原始布局：anchor 数
  int num_columns = 0;      // 端到端：每行元素数；原始布局：通道数
  bool end2end = false;
  std::string output_layout; // "end2end" | "raw_rows" | "raw_channels"
  std::vector<std::string> labels;
  int pad_value = 114;
  std::string resize_type;
  std::string letterbox;
};

struct RawDetection
{
  cv::Rect2f box;                       // 原图坐标
  float score = 0.0f;
  int class_id = -1;
  std::array<cv::Point2f, 4> keypoints{}; // 原图坐标，未排序
  std::array<float, 4> visibility{{1.0f, 1.0f, 1.0f, 1.0f}};
  bool has_visibility = false;
};

class YoloEngine
{
public:
  explicit YoloEngine(const YoloEngineConfig & cfg);
  ~YoloEngine();

  YoloEngine(const YoloEngine &) = delete;
  YoloEngine & operator=(const YoloEngine &) = delete;

  bool ready() const;
  const YoloModelInfo & info() const;

  // 最近一次 infer 实际使用的 ROI（原图坐标，空表示整图）。
  cv::Rect last_roi() const;

  // 使用配置中的静态 ROI（未启用则整图）。
  std::vector<RawDetection> infer(const cv::Mat & bgr_img);

  // 使用调用方给定的 ROI（原图坐标）；传入空矩形表示整图。
  // 检测框与角点会自动映射回原图坐标。
  std::vector<RawDetection> infer(const cv::Mat & bgr_img, const cv::Rect & roi);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dart_vision

#endif  // DART_VISION_YOLO_ENGINE_HPP