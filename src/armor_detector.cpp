#include "dart_vision/armor_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <iostream>
#include <map>
#include <utility>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

#include "dart_vision/yolo_engine.hpp"

namespace dart_vision
{

namespace
{

struct ClassMeta
{
  std::string color;
  std::string name;
};

ClassMeta make_class_meta(const std::string & label, int id)
{
  ClassMeta meta;
  std::string suffix = label;

  const auto pos = label.find('_');
  if (pos != std::string::npos) {
    meta.color = label.substr(0, pos);
    suffix = label.substr(pos + 1);
  }

  if (suffix == "1") {
    meta.name = "one";
  } else if (suffix == "2") {
    meta.name = "two";
  } else if (suffix == "3") {
    meta.name = "three";
  } else if (suffix == "4") {
    meta.name = "four";
  } else if (suffix == "5") {
    meta.name = "five";
  } else if (suffix == "6") {
    meta.name = "sentry";
  } else if (suffix == "7") {
    meta.name = "outpost";
  } else if (suffix == "8") {
    meta.name = "base";
  } else if (!suffix.empty()) {
    meta.name = suffix;
  } else {
    meta.name = "class_" + std::to_string(id);
  }

  return meta;
}

// x+y 最小/最大、x-y 最小/最大分别对应 TL/BR/BL/TR；退化时回退到按 y 排序。
std::array<cv::Point2f, 4> sort_quad_keypoints(const std::array<cv::Point2f, 4> & pts)
{
  int tl = 0;
  int tr = 0;
  int br = 0;
  int bl = 0;
  float min_sum = 1e30f;
  float max_sum = -1e30f;
  float min_diff = 1e30f;
  float max_diff = -1e30f;

  for (int i = 0; i < 4; ++i) {
    const float sum = pts[i].x + pts[i].y;
    const float diff = pts[i].x - pts[i].y;
    if (sum < min_sum) { min_sum = sum; tl = i; }
    if (sum > max_sum) { max_sum = sum; br = i; }
    if (diff > max_diff) { max_diff = diff; tr = i; }
    if (diff < min_diff) { min_diff = diff; bl = i; }
  }

  if (tl != tr && tl != br && tl != bl && tr != br && tr != bl && br != bl) {
    return {pts[tl], pts[tr], pts[br], pts[bl]};
  }

  std::array<cv::Point2f, 4> sorted = pts;
  std::sort(sorted.begin(), sorted.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.y < b.y;
  });

  cv::Point2f top_left = sorted[0];
  cv::Point2f top_right = sorted[1];
  if (top_left.x > top_right.x) std::swap(top_left, top_right);

  cv::Point2f bottom_left = sorted[2];
  cv::Point2f bottom_right = sorted[3];
  if (bottom_left.x > bottom_right.x) std::swap(bottom_left, bottom_right);

  return {top_left, top_right, bottom_right, bottom_left};
}

double polygon_area(const std::array<cv::Point2f, 4> & pts)
{
  double twice_area = 0.0;
  for (int i = 0; i < 4; ++i) {
    const auto & a = pts[i];
    const auto & b = pts[(i + 1) % 4];
    twice_area += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  return 0.5 * std::abs(twice_area);
}

cv::Point2f mean_center(
  const std::array<cv::Point2f, 4> & pts, const std::array<float, 4> & visibility,
  bool has_visibility)
{
  float sx = 0.0f;
  float sy = 0.0f;
  float sw = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const float w = has_visibility ? std::max(0.0f, visibility[i]) : 1.0f;
    sx += w * pts[i].x;
    sy += w * pts[i].y;
    sw += w;
  }
  if (sw > 1e-4f) return cv::Point2f(sx / sw, sy / sw);
  return 0.25f * (pts[0] + pts[1] + pts[2] + pts[3]);
}

// 四角点对角线交点：透视投影下即装甲板平面的几何中心
cv::Point2f diagonal_center(const std::array<cv::Point2f, 4> & pts)
{
  const cv::Point2f & p0 = pts[0];  // TL
  const cv::Point2f & p1 = pts[1];  // TR
  const cv::Point2f & p2 = pts[2];  // BR
  const cv::Point2f & p3 = pts[3];  // BL

  const double d1x = p2.x - p0.x;
  const double d1y = p2.y - p0.y;
  const double d2x = p3.x - p1.x;
  const double d2y = p3.y - p1.y;

  const double denom = d1x * d2y - d1y * d2x;
  if (std::abs(denom) > 1e-4) {
    const double t = ((p1.x - p0.x) * d2y - (p1.y - p0.y) * d2x) / denom;
    if (t > 0.05 && t < 0.95) {
      return cv::Point2f(static_cast<float>(p0.x + t * d1x), static_cast<float>(p0.y + t * d1y));
    }
  }

  return mean_center(pts, {1.0f, 1.0f, 1.0f, 1.0f}, false);
}

bool keypoints_plausible(
  const std::array<cv::Point2f, 4> & pts, const cv::Rect & bbox, int img_w, int img_h)
{
  constexpr float kImageMargin = 16.0f;
  for (const auto & p : pts) {
    if (p.x < -kImageMargin || p.x > static_cast<float>(img_w) + kImageMargin ||
        p.y < -kImageMargin || p.y > static_cast<float>(img_h) + kImageMargin) {
      return false;
    }
  }

  const float expand = 0.35f * static_cast<float>(std::max(bbox.width, bbox.height)) + 8.0f;
  for (const auto & p : pts) {
    if (p.x < bbox.x - expand || p.x > bbox.x + bbox.width + expand ||
        p.y < bbox.y - expand || p.y > bbox.y + bbox.height + expand) {
      return false;
    }
  }

  return polygon_area(pts) > 4.0;
}

float rect_iou(const cv::Rect & a, const cv::Rect & b)
{
  const int x1 = std::max(a.x, b.x);
  const int y1 = std::max(a.y, b.y);
  const int x2 = std::min(a.x + a.width, b.x + b.width);
  const int y2 = std::min(a.y + a.height, b.y + b.height);
  const int iw = std::max(0, x2 - x1);
  const int ih = std::max(0, y2 - y1);
  const float inter = static_cast<float>(iw * ih);
  const float uni = static_cast<float>(a.area() + b.area()) - inter;
  return uni > 0.0f ? inter / uni : 0.0f;
}

}  // namespace

struct ArmorDetector::Impl
{
  std::unique_ptr<YoloEngine> engine;
  std::vector<ClassMeta> classes;
  bool ready = false;

  bool has_last_det = false;
  int miss_streak = 0;
  bool has_motion = false;
  cv::Point2f motion_vel{0.0f, 0.0f};
  ArmorDetection last_det;
  std::deque<std::map<int, float>> class_history;  // 每帧：同一块板的类别加权票
  int stable_class = -1;
  int debug_saved = 0;
};

ArmorConfig ArmorDetector::load_config(const std::string & detector_yaml_path)
{
  YAML::Node root = YAML::LoadFile(detector_yaml_path);
  ArmorConfig cfg;
  const auto node = root["armor"];
  if (!node) return cfg;

  if (node["enabled"]) cfg.enabled = node["enabled"].as<bool>();
  if (node["model_path"]) cfg.model_path = node["model_path"].as<std::string>();
  if (node["device"]) cfg.device = node["device"].as<std::string>();
  if (node["infer_threads"]) cfg.infer_threads = node["infer_threads"].as<int>();
  if (node["bind_big_cores"]) cfg.bind_big_cores = node["bind_big_cores"].as<bool>();

  if (const auto pre = node["preprocess"]) {
    if (pre["letterbox"]) cfg.letterbox = pre["letterbox"].as<std::string>();
    if (pre["pad_value"]) cfg.pad_value = pre["pad_value"].as<int>();
    if (pre["brightness_gain"]) cfg.brightness_gain = pre["brightness_gain"].as<float>();
  }

  // 时序跟踪参数（与绿灯一致）：命中确认帧数、允许丢失帧数、同目标关联半径
  if (node["track_min_hits"]) cfg.track_min_hits = node["track_min_hits"].as<int>();
  if (node["track_max_gap"]) cfg.track_max_gap = node["track_max_gap"].as<int>();
  if (node["track_max_dist_px"]) cfg.track_max_dist_px = node["track_max_dist_px"].as<float>();

  if (const auto dec = node["decode"]) {
    if (dec["min_confidence"]) cfg.min_confidence = dec["min_confidence"].as<float>();
    if (dec["nms_threshold"]) cfg.nms_threshold = dec["nms_threshold"].as<float>();
    if (dec["nms"]) cfg.nms = dec["nms"].as<std::string>();
    if (dec["min_keypoint_vis"]) cfg.min_keypoint_vis = dec["min_keypoint_vis"].as<float>();
    if (dec["center_mode"]) cfg.center_mode = dec["center_mode"].as<std::string>();
    if (dec["class_vote_window"]) cfg.class_vote_window = dec["class_vote_window"].as<int>();
    if (dec["class_min_frames"]) cfg.class_min_frames = dec["class_min_frames"].as<int>();
    if (dec["class_switch_margin"]) cfg.class_switch_margin = dec["class_switch_margin"].as<float>();
  }

  if (const auto fil = node["filter"]) {
    if (fil["target_color"]) cfg.target_color = fil["target_color"].as<std::string>();
    if (fil["allowed_names"] && fil["allowed_names"].IsSequence()) {
      for (const auto & item : fil["allowed_names"]) {
        cfg.allowed_names.push_back(item.as<std::string>());
      }
    }
  }

  if (const auto dbg = node["debug"]) {
    if (dbg["save_frames"]) cfg.debug_save_frames = dbg["save_frames"].as<bool>();
    if (dbg["save_dir"]) cfg.debug_save_dir = dbg["save_dir"].as<std::string>();
    if (dbg["save_max"]) cfg.debug_save_max = dbg["save_max"].as<int>();
  }

  cfg.letterbox = (cfg.letterbox == "top_left") ? "top_left" : "center";
  cfg.nms = (cfg.nms == "none" || cfg.nms == "classwise") ? cfg.nms : "auto";
  cfg.center_mode = (cfg.center_mode == "mean" || cfg.center_mode == "diagonal")
                      ? cfg.center_mode
                      : "auto";
  cfg.track_min_hits = std::max(1, cfg.track_min_hits);
  cfg.track_max_gap = std::max(0, cfg.track_max_gap);
  cfg.track_max_dist_px = std::max(1.0f, cfg.track_max_dist_px);
  cfg.min_confidence = std::clamp(cfg.min_confidence, 0.0f, 1.0f);
  cfg.nms_threshold = std::clamp(cfg.nms_threshold, 0.0f, 1.0f);
  cfg.min_keypoint_vis = std::clamp(cfg.min_keypoint_vis, 0.0f, 1.0f);
  cfg.brightness_gain = std::clamp(cfg.brightness_gain, 0.5f, 4.0f);
  cfg.class_vote_window = std::clamp(cfg.class_vote_window, 1, 30);
  cfg.class_min_frames = std::clamp(cfg.class_min_frames, 1, cfg.class_vote_window);
  cfg.class_switch_margin = std::clamp(cfg.class_switch_margin, 1.0f, 5.0f);
  cfg.debug_save_max = std::clamp(cfg.debug_save_max, 0, 200);

  return cfg;
}

ArmorDetector::ArmorDetector(const ArmorConfig & cfg)
: cfg_(cfg), impl_(std::make_unique<Impl>())
{
  for (const auto & name : cfg_.allowed_names) {
    allowed_name_set_.insert(name);
  }

  if (!cfg_.enabled) return;

  YoloEngineConfig engine_cfg;
  engine_cfg.model_path = cfg_.model_path;
  engine_cfg.device = cfg_.device;
  engine_cfg.infer_threads = cfg_.infer_threads;
  engine_cfg.bind_big_cores = cfg_.bind_big_cores;
  engine_cfg.letterbox = cfg_.letterbox;
  engine_cfg.pad_value = cfg_.pad_value;
  engine_cfg.min_confidence = cfg_.min_confidence;
  engine_cfg.nms_threshold = cfg_.nms_threshold;
  engine_cfg.nms = cfg_.nms;

  impl_->engine = std::make_unique<YoloEngine>(engine_cfg);
  if (!impl_->engine->ready()) {
    impl_->ready = false;
    return;
  }

  const auto & info = impl_->engine->info();
  impl_->classes.reserve(info.labels.size());
  for (int i = 0; i < static_cast<int>(info.labels.size()); ++i) {
    impl_->classes.push_back(make_class_meta(info.labels[i], i));
  }
  impl_->ready = true;

  std::cout << "[ArmorDetector] classes=" << impl_->classes.size()
            << " target_color=" << cfg_.target_color
            << " center_mode=" << cfg_.center_mode
            << " min_kp_vis=" << cfg_.min_keypoint_vis
            << " gain=" << cfg_.brightness_gain
            << " full-frame track(min_hits=" << cfg_.track_min_hits
            << " max_gap=" << cfg_.track_max_gap
            << " max_dist=" << cfg_.track_max_dist_px << "px)"
            << std::endl;
}

ArmorDetector::ArmorDetector(const std::string & detector_yaml_path)
: ArmorDetector(load_config(detector_yaml_path))
{
}

ArmorDetector::~ArmorDetector() = default;

bool ArmorDetector::ready() const { return impl_ && impl_->ready; }

std::vector<ArmorDetection> ArmorDetector::detect(const cv::Mat & bgr_img)
{
  std::vector<ArmorDetection> results;
  if (!cfg_.enabled || !ready() || bgr_img.empty()) {
    return results;
  }

  // 曝光固定在绿灯标定的 16ms，装甲板所需的额外亮度只在本链路内做软件提亮，
  // 避免抬高物理曝光把绿灯打过曝（20ms 下绿灯漏检）。
  cv::Mat infer_input;
  if (std::abs(cfg_.brightness_gain - 1.0f) > 1e-3f) {
    bgr_img.convertTo(infer_input, -1, cfg_.brightness_gain, 0.0);
  } else {
    infer_input = bgr_img;
  }

  const auto raw_detections = impl_->engine->infer(infer_input);
  const int img_w = bgr_img.cols;
  const int img_h = bgr_img.rows;

  results.reserve(raw_detections.size());
  for (const auto & raw : raw_detections) {
    if (raw.class_id < 0 || raw.class_id >= static_cast<int>(impl_->classes.size())) continue;
    const auto & meta = impl_->classes[raw.class_id];

    if (cfg_.target_color != "any" && cfg_.target_color != meta.color) continue;
    if (!allowed_name_set_.empty() && allowed_name_set_.find(meta.name) == allowed_name_set_.end()) {
      continue;
    }

    const int x1 = std::clamp(static_cast<int>(std::lround(raw.box.x)), 0, img_w - 1);
    const int y1 = std::clamp(static_cast<int>(std::lround(raw.box.y)), 0, img_h - 1);
    const int x2 = std::clamp(static_cast<int>(std::lround(raw.box.x + raw.box.width)), 0, img_w);
    const int y2 = std::clamp(static_cast<int>(std::lround(raw.box.y + raw.box.height)), 0, img_h);
    if (x2 <= x1 || y2 <= y1) continue;

    ArmorDetection det;
    det.class_id = raw.class_id;
    det.color = meta.color;
    det.name = meta.name;
    det.confidence = raw.score;
    det.bbox = cv::Rect(x1, y1, x2 - x1, y2 - y1);
    det.keypoint_visibility = raw.visibility;
    det.has_keypoint_visibility = raw.has_visibility;

    bool keypoints_ok = true;
    if (raw.has_visibility) {
      for (int i = 0; i < 4; ++i) {
        if (raw.visibility[i] < cfg_.min_keypoint_vis) {
          keypoints_ok = false;
          break;
        }
      }
    }

    auto keypoints = sort_quad_keypoints(raw.keypoints);
    if (keypoints_ok && !keypoints_plausible(keypoints, det.bbox, img_w, img_h)) {
      keypoints_ok = false;
    }

    if (!keypoints_ok) {
      det.keypoints = {
        cv::Point2f(static_cast<float>(x1), static_cast<float>(y1)),
        cv::Point2f(static_cast<float>(x2), static_cast<float>(y1)),
        cv::Point2f(static_cast<float>(x2), static_cast<float>(y2)),
        cv::Point2f(static_cast<float>(x1), static_cast<float>(y2))};
      det.center = cv::Point2f(
        static_cast<float>(x1 + x2) * 0.5f, static_cast<float>(y1 + y2) * 0.5f);
      det.center_from_fallback = true;
    } else {
      det.keypoints = keypoints;
      det.center = (cfg_.center_mode == "mean")
                     ? mean_center(keypoints, {1.0f, 1.0f, 1.0f, 1.0f}, false)
                     : diagonal_center(keypoints);
      det.center_from_fallback = false;
    }

    results.push_back(std::move(det));
  }

  std::sort(results.begin(), results.end(), [](const ArmorDetection & a, const ArmorDetection & b) {
    return a.confidence > b.confidence;
  });

  const bool fresh_hit = !results.empty();
  if (fresh_hit) {
    auto & top = results.front();

    // 同一目标判定：框重叠、中心位移在跟踪关联半径内，或不超过一块装甲板尺寸
    const bool same_target =
      impl_->has_last_det &&
      (rect_iou(top.bbox, impl_->last_det.bbox) > 0.2f ||
       std::hypot(
         top.center.x - impl_->last_det.center.x,
         top.center.y - impl_->last_det.center.y) <
         std::max(
           cfg_.track_max_dist_px,
           0.75f * static_cast<float>(std::max(top.bbox.width, top.bbox.height))));

    // 端到端模型没有 NMS，同一块板可能有多个重叠输出；
    // 先合并本帧同一块板的所有类别票，再做跨帧加权投票，抑制红色数字跳变。
    std::map<int, float> frame_votes;
    for (const auto & det : results) {
      if (rect_iou(det.bbox, top.bbox) >= 0.5f) {
        frame_votes[det.class_id] += std::max(0.05f, det.confidence);
      }
    }

    if (!same_target) {
      impl_->class_history.clear();
      impl_->stable_class = -1;
    }
    impl_->class_history.push_back(frame_votes);
    while (static_cast<int>(impl_->class_history.size()) > cfg_.class_vote_window) {
      impl_->class_history.pop_front();
    }

    if (static_cast<int>(impl_->class_history.size()) >= cfg_.class_min_frames) {
      std::map<int, float> votes;
      for (const auto & frame : impl_->class_history) {
        for (const auto & vote : frame) votes[vote.first] += vote.second;
      }
      int best_class = -1;
      float best_score = 0.0f;
      for (const auto & vote : votes) {
        if (vote.second > best_score) {
          best_score = vote.second;
          best_class = vote.first;
        }
      }
      if (best_class >= 0) {
        if (impl_->stable_class < 0) {
          impl_->stable_class = best_class;
        } else if (best_class != impl_->stable_class) {
          // 挑战者需明显领先当前稳定类别才切换；若稳定类别本帧完全没出现，则立即解锁
          const auto stable_it = votes.find(impl_->stable_class);
          const float stable_score = (stable_it != votes.end()) ? stable_it->second : 0.0f;
          const bool stable_seen_now = frame_votes.count(impl_->stable_class) > 0;
          if (!stable_seen_now || best_score > stable_score * cfg_.class_switch_margin) {
            impl_->stable_class = best_class;
          }
        }
      }
    }

    const int display_class =
      (impl_->stable_class >= 0) ? impl_->stable_class : top.class_id;
    if (display_class >= 0 && display_class < static_cast<int>(impl_->classes.size())) {
      top.class_id = display_class;
      top.color = impl_->classes[display_class].color;
      top.name = impl_->classes[display_class].name;
    }

    const cv::Point2f prev_center = impl_->last_det.center;
    impl_->last_det = top;
    impl_->has_last_det = true;

    // 估计目标速度：用两次新鲜命中之间的位移除以间隔帧数，锁定时外推保持框跟手
    if (same_target) {
      const cv::Point2f inst =
        (top.center - prev_center) / static_cast<float>(impl_->miss_streak + 1);
      impl_->motion_vel = impl_->has_motion ? 0.5f * (impl_->motion_vel + inst) : inst;
      impl_->has_motion = true;
    } else {
      impl_->has_motion = false;
      impl_->motion_vel = {0.0f, 0.0f};
    }
    impl_->miss_streak = 0;
  } else if (impl_->has_last_det && ++impl_->miss_streak > cfg_.track_max_gap) {
    impl_->has_last_det = false;
    impl_->class_history.clear();
    impl_->stable_class = -1;
  }

  // 短暂漏检时沿用上一帧框并按估计速度外推，避免逐帧闪烁且跟手
  if (!fresh_hit && impl_->has_last_det) {
    ArmorDetection held = impl_->last_det;
    held.held = true;
    if (impl_->has_motion && impl_->miss_streak > 0) {
      cv::Point2f shift = impl_->motion_vel * static_cast<float>(impl_->miss_streak);
      const float max_shift =
        0.5f * static_cast<float>(std::max(held.bbox.width, held.bbox.height));
      const float len = std::hypot(shift.x, shift.y);
      if (len > max_shift && len > 1e-3f) shift *= max_shift / len;
      held.center += shift;
      held.bbox.x += static_cast<int>(std::lround(shift.x));
      held.bbox.y += static_cast<int>(std::lround(shift.y));
      for (auto & kp : held.keypoints) kp += shift;
    }
    results.push_back(std::move(held));
  }

  // 诊断：把命中帧原图落盘，便于离线复核数字识别（仅前 debug_save_max 帧）
  if (cfg_.debug_save_frames && fresh_hit && !results.empty() &&
      impl_->debug_saved < cfg_.debug_save_max) {
    if (impl_->debug_saved == 0) {
      std::error_code ec;
      std::filesystem::create_directories(cfg_.debug_save_dir, ec);
    }
    const auto & top = results.front();
    char name[512];
    std::snprintf(
      name, sizeof(name), "%s/%04d_%s_%s_%02d.jpg", cfg_.debug_save_dir.c_str(),
      impl_->debug_saved, top.color.c_str(), top.name.c_str(),
      static_cast<int>(std::lround(top.confidence * 100.0f)));
    if (cv::imwrite(name, bgr_img)) ++impl_->debug_saved;
  }

  return results;
}

}  // namespace dart_vision