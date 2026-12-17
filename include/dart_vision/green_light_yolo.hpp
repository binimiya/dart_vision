#ifndef DART_VISION_GREEN_LIGHT_YOLO_HPP
#define DART_VISION_GREEN_LIGHT_YOLO_HPP

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "dart_vision/types.hpp"
#include "dart_vision/yolo_engine.hpp"  // RawDetection

namespace dart_vision
{

// 绿灯 YOLO 分支：不是取代 OpenCV，而是给 OpenCV 当「复核 + 兜底」。
//   1) 事件驱动：只在 HSV 缺失或低分时推理，正常跟踪时不占算力
//   2) 动态 ROI：按上一帧灯盘尺寸反算裁剪窗口，让输入里的灯稳定在 target_object_px
//   3) 融合：YOLO 只决定「是不是灯」，灯心坐标仍用框内 HSV 质心精修
struct GreenLightYoloConfig
{
  bool enabled = false;                                  // 默认关，配置里显式打开
  std::string model_path = "assets/green_light.xml";      // OpenVINO IR（xml+bin 同名）
  std::string device = "CPU";                            // "CPU" | "GPU" | "AUTO"
  int infer_threads = 4;
  bool bind_big_cores = true;
  std::string letterbox = "center";                      // "center" | "top_left"
  int pad_value = -1;                                    // <0 读取模型元数据

  int infer_every_n_frames = 3;                          // 最多每 N 帧推理一次
  float min_confidence = 0.35f;
  float nms_threshold = 0.45f;
  std::string nms = "auto";                              // "auto" | "none" | "classwise"

  // 触发策略：
  //   "always"       —— 每 N 帧必跑
  //   "on_uncertain" —— 每 N 帧，且仅当 HSV 没结果或分数低于 uncertain_score 时才跑
  std::string trigger = "on_uncertain";
  double uncertain_score = 0.55;
  // 即使 HSV 很确定，也每 N 帧让 YOLO 复核一次（0 = 关闭）。
  // 不设它的话，HSV 一旦自己能认出来，YOLO 就永远不跑，倒影/反光这类 HSV 误检没人能拦。
  int confirm_every_n_frames = 0;

  // ROI：冷启动用静态区域，进入跟踪后按灯盘尺寸反算动态窗口
  bool roi_enabled = true;
  std::string roi_mode = "dynamic";                      // "static" | "dynamic"
  cv::Rect static_roi{0, 360, 1440, 720};
  double target_object_px = 30.0;                        // 希望目标在网络输入里多大
  int min_side = 240;
  int max_side = 1440;
  double pad_ratio = 0.25;
  double expand_factor = 1.6;                            // 丢帧时 ROI 外扩倍率
  int reset_after_misses = 3;                            // 连续漏检多少帧后回退静态 ROI

  // 近距离大目标：灯盘大到一定程度后，紧裁窗口会把目标放大到脱离训练分布
  // （640 模型实测 ≥80 px 时，1:1 裁剪召回 14.3%，整帧反而 100%），
  // 所以这里切回整帧推理，用 letterbox 保持宽高比。
  bool near_full_frame = true;                           // 大目标时整帧推理
  double near_lamp_px = 60.0;                            // 灯盘边长（原图像素）超过它就切整帧

  // 融合门限
  float add_conf = 0.50f;                                // 两路互认 / 仅 YOLO 输出所需置信度
  bool allow_yolo_only = true;                           // HSV 完全丢失时允许只用 YOLO 结果
  bool reject_unconfirmed = false;                       // 用 YOLO 否决 HSV 误检（默认关，怕误杀）
  double reject_score = 0.30;                            // HSV 自身分数低于此值才允许被否决
  // YOLO 这一帧确实确认到了灯（至少一个框达到 add_conf）时，
  // 剔除它身边没框的 HSV 候选——远距倒影/反光就靠这条清掉。
  // 只在 YOLO「看到了灯」时才动手，YOLO 自己没看见就不会误杀真灯。
  bool veto_unconfirmed_when_confirmed = false;
  bool refine_center = true;                             // 框内 HSV 质心精修
  int refine_green_diff = 26;
  int refine_min_val = 55;
};

struct GreenLightYoloResult
{
  bool ready = false;                    // 模型加载成功
  bool ran = false;                      // 本帧是否真的推理了
  cv::Rect roi;                          // 本帧实际 ROI（原图坐标，空表示全图）
  double infer_ms = 0.0;
  int misses = 0;                        // 连续漏检计数
  int dets_age = -1;                     // detections 距上次真实推理的帧数（-1 = 无缓存）
  std::vector<RawDetection> detections;  // 原图坐标
};

class GreenLightYolo
{
public:
  // 从 detector.yaml 的 guide_light_yolo 段读取配置
  static GreenLightYoloConfig load(const std::string & detector_yaml_path);

  explicit GreenLightYolo(const GreenLightYoloConfig & cfg);
  explicit GreenLightYolo(const std::string & detector_yaml_path);
  ~GreenLightYolo();

  GreenLightYolo(const GreenLightYolo &) = delete;
  GreenLightYolo & operator=(const GreenLightYolo &) = delete;

  bool enabled() const;
  bool ready() const;
  const GreenLightYoloConfig & config() const;

  // 决定本帧是否推理；不推理时返回缓存的上一帧结果（ran=false）。
  GreenLightYoloResult detect(
    const cv::Mat & bgr,
    const std::optional<GuideLightDetection> & hsv_primary,
    uint64_t frame_id);

  // 融合：HSV 结果 + YOLO 结果 → 最终灯列表（按 score 降序，[0] 为主目标）
  std::vector<GuideLightDetection> fuse(
    const cv::Mat & bgr,
    std::vector<GuideLightDetection> hsv,
    const GreenLightYoloResult & yolo_result);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dart_vision

#endif  // DART_VISION_GREEN_LIGHT_YOLO_HPP