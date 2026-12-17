#include "dart_vision/green_light_yolo.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <utility>

#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "dart_vision/yolo_engine.hpp"

namespace dart_vision
{
namespace
{

// 融合时 HSV 候选与 YOLO 框的关联半径（取几何下限与「2 倍灯盘」的较大者）
constexpr float kAssocMinRadiusPx = 40.0f;
constexpr float kAssocSideGain = 2.0f;

int box_side_int(const cv::Rect & b) { return std::max(b.width, b.height); }

cv::Rect clip_rect(const cv::Rect & r, const cv::Size & size)
{
  if (size.width <= 0 || size.height <= 0) return cv::Rect();
  const cv::Rect frame_rect(0, 0, size.width, size.height);
  return r & frame_rect;
}

// 把 float 框转成整数框并夹到图像内
cv::Rect to_int_rect(const cv::Rect2f & b, const cv::Size & size)
{
  const int x = static_cast<int>(std::lround(b.x));
  const int y = static_cast<int>(std::lround(b.y));
  const int w = static_cast<int>(std::lround(b.width));
  const int h = static_cast<int>(std::lround(b.height));
  return clip_rect(cv::Rect(x, y, std::max(1, w), std::max(1, h)), size);
}

// 框内亚像素质心：与 GuideLightDetector 的绿色判据同源，但只在框内算，抗干扰
std::optional<cv::Point2f> refine_center_in_box(
  const cv::Mat & bgr, const cv::Rect & box, int green_diff, int min_val)
{
  if (bgr.empty()) return std::nullopt;
  const cv::Rect roi = clip_rect(box, bgr.size());
  if (roi.width < 3 || roi.height < 3) return std::nullopt;

  const cv::Mat patch = bgr(roi);
  std::vector<cv::Mat> channels;
  cv::split(patch, channels);  // B, G, R
  const cv::Mat & b = channels[0];
  const cv::Mat & g = channels[1];
  const cv::Mat & r = channels[2];

  cv::Mat rb;
  cv::max(r, b, rb);
  cv::Mat diff;
  cv::subtract(g, rb, diff);  // 8U 饱和：G <= max(R,B) 时为 0

  cv::Mat mask_diff;
  cv::threshold(diff, mask_diff, green_diff, 255, cv::THRESH_BINARY);
  cv::Mat mask_val;
  cv::threshold(g, mask_val, min_val, 255, cv::THRESH_BINARY);
  cv::Mat mask;
  cv::bitwise_and(mask_diff, mask_val, mask);

  const cv::Moments m = cv::moments(mask, true);
  if (m.m00 < 3.0) return std::nullopt;

  return cv::Point2f(
    static_cast<float>(m.m10 / m.m00) + static_cast<float>(roi.x),
    static_cast<float>(m.m01 / m.m00) + static_cast<float>(roi.y));
}

}  // namespace

struct GreenLightYolo::Impl
{
  GreenLightYoloConfig cfg;
  std::unique_ptr<YoloEngine> engine;
  bool ready = false;

  cv::Rect last_roi;                       // 原图坐标，空表示全图
  std::vector<RawDetection> last_dets;     // 缓存上一帧推理结果
  int miss_streak = 0;
  // 最近一次确认到的绿灯位置（HSV 或 YOLO 都算），HSV 掉帧时 ROI 仍跟着灯走
  uint64_t last_dets_frame = 0;            // 上次真实推理的帧号
  cv::Point2f last_center{0.0f, 0.0f};
  bool has_last_center = false;
  double last_lamp_side = 0.0;             // 最近一次确认的灯盘长边
};

GreenLightYoloConfig GreenLightYolo::load(const std::string & detector_yaml_path)
{
  GreenLightYoloConfig cfg;
  YAML::Node root;
  try {
    root = YAML::LoadFile(detector_yaml_path);
  } catch (const std::exception & e) {
    std::cerr << "[GreenLightYolo] 读取配置失败，使用默认值（关闭）: " << e.what() << std::endl;
    cfg.enabled = false;
    return cfg;
  }

  const auto node = root["guide_light_yolo"];
  if (!node) return cfg;  // 没有该段 → 保持默认（关闭），完全不影响原有流程

  if (node["enabled"]) cfg.enabled = node["enabled"].as<bool>();
  if (node["model_path"]) cfg.model_path = node["model_path"].as<std::string>();
  if (node["device"]) cfg.device = node["device"].as<std::string>();
  if (node["infer_threads"]) cfg.infer_threads = node["infer_threads"].as<int>();
  if (node["bind_big_cores"]) cfg.bind_big_cores = node["bind_big_cores"].as<bool>();
  if (node["infer_every_n_frames"]) cfg.infer_every_n_frames = node["infer_every_n_frames"].as<int>();
  if (node["trigger"]) cfg.trigger = node["trigger"].as<std::string>();
  if (node["uncertain_score"]) cfg.uncertain_score = node["uncertain_score"].as<double>();
    if (node["confirm_every_n_frames"]) cfg.confirm_every_n_frames = node["confirm_every_n_frames"].as<int>();

  if (const auto pre = node["preprocess"]) {
    if (pre["letterbox"]) cfg.letterbox = pre["letterbox"].as<std::string>();
    if (pre["pad_value"]) cfg.pad_value = pre["pad_value"].as<int>();
  }

  if (const auto dec = node["decode"]) {
    if (dec["min_confidence"]) cfg.min_confidence = dec["min_confidence"].as<float>();
    if (dec["nms_threshold"]) cfg.nms_threshold = dec["nms_threshold"].as<float>();
    if (dec["nms"]) cfg.nms = dec["nms"].as<std::string>();
  }

  if (const auto roi = node["roi"]) {
    if (roi["enabled"]) cfg.roi_enabled = roi["enabled"].as<bool>();
    if (roi["mode"]) cfg.roi_mode = roi["mode"].as<std::string>();
    if (roi["target_object_px"]) cfg.target_object_px = roi["target_object_px"].as<double>();
    if (roi["min_side"]) cfg.min_side = roi["min_side"].as<int>();
    if (roi["max_side"]) cfg.max_side = roi["max_side"].as<int>();
    if (roi["pad_ratio"]) cfg.pad_ratio = roi["pad_ratio"].as<double>();
    if (roi["expand_factor"]) cfg.expand_factor = roi["expand_factor"].as<double>();
    if (roi["reset_after_misses"]) cfg.reset_after_misses = roi["reset_after_misses"].as<int>();
    if (roi["near_full_frame"]) cfg.near_full_frame = roi["near_full_frame"].as<bool>();
    if (roi["near_lamp_px"]) cfg.near_lamp_px = roi["near_lamp_px"].as<double>();
    if (roi["static_x"]) cfg.static_roi.x = roi["static_x"].as<int>();
    if (roi["static_y"]) cfg.static_roi.y = roi["static_y"].as<int>();
    if (roi["static_w"]) cfg.static_roi.width = roi["static_w"].as<int>();
    if (roi["static_h"]) cfg.static_roi.height = roi["static_h"].as<int>();
  }

  if (const auto fus = node["fuse"]) {
    if (fus["add_conf"]) cfg.add_conf = fus["add_conf"].as<float>();
    if (fus["allow_yolo_only"]) cfg.allow_yolo_only = fus["allow_yolo_only"].as<bool>();
    if (fus["reject_unconfirmed"]) cfg.reject_unconfirmed = fus["reject_unconfirmed"].as<bool>();
    if (fus["reject_score"]) cfg.reject_score = fus["reject_score"].as<double>();
    if (fus["veto_unconfirmed_when_confirmed"]) cfg.veto_unconfirmed_when_confirmed = fus["veto_unconfirmed_when_confirmed"].as<bool>();
    if (fus["refine_center"]) cfg.refine_center = fus["refine_center"].as<bool>();
    if (fus["refine_green_diff"]) cfg.refine_green_diff = fus["refine_green_diff"].as<int>();
    if (fus["refine_min_val"]) cfg.refine_min_val = fus["refine_min_val"].as<int>();
  }

  // 归一化 + 兜底
  cfg.infer_every_n_frames = std::max(1, cfg.infer_every_n_frames);
  cfg.infer_threads = std::max(0, cfg.infer_threads);
  cfg.min_confidence = std::clamp(cfg.min_confidence, 0.0f, 1.0f);
  cfg.nms_threshold = std::clamp(cfg.nms_threshold, 0.0f, 1.0f);
  cfg.add_conf = std::clamp(cfg.add_conf, 0.0f, 1.0f);
  cfg.uncertain_score = std::clamp(cfg.uncertain_score, 0.0, 1.0);
  cfg.target_object_px = std::max(4.0, cfg.target_object_px);
  cfg.pad_ratio = std::clamp(cfg.pad_ratio, 0.0, 2.0);
  cfg.expand_factor = std::clamp(cfg.expand_factor, 1.0, 4.0);
  cfg.reset_after_misses = std::max(1, cfg.reset_after_misses);
  cfg.min_side = std::max(64, cfg.min_side);
  cfg.max_side = std::max(cfg.min_side, cfg.max_side);
  cfg.near_lamp_px = std::clamp(cfg.near_lamp_px, 8.0, 4000.0);
  cfg.letterbox = (cfg.letterbox == "top_left") ? "top_left" : "center";
  cfg.nms = (cfg.nms == "none" || cfg.nms == "classwise") ? cfg.nms : "auto";
  cfg.trigger = (cfg.trigger == "always") ? "always" : "on_uncertain";
  cfg.roi_mode = (cfg.roi_mode == "static") ? "static" : "dynamic";
  cfg.reject_score = std::clamp(cfg.reject_score, 0.0, 1.0);

  return cfg;
}

GreenLightYolo::GreenLightYolo(const std::string & detector_yaml_path)
: GreenLightYolo(GreenLightYolo::load(detector_yaml_path))
{
}

GreenLightYolo::GreenLightYolo(const GreenLightYoloConfig & cfg)
: impl_(std::make_unique<Impl>())
{
  impl_->cfg = cfg;
  if (!cfg.enabled) return;

  YoloEngineConfig engine_cfg;
  engine_cfg.model_path = cfg.model_path;
  engine_cfg.device = cfg.device;
  engine_cfg.infer_threads = cfg.infer_threads;
  engine_cfg.bind_big_cores = cfg.bind_big_cores;
  engine_cfg.letterbox = cfg.letterbox;
  engine_cfg.pad_value = cfg.pad_value;
  engine_cfg.min_confidence = cfg.min_confidence;
  engine_cfg.nms_threshold = cfg.nms_threshold;
  engine_cfg.nms = cfg.nms;
  engine_cfg.roi_enabled = false;  // ROI 由本模块逐帧计算后显式传入

  try {
    impl_->engine = std::make_unique<YoloEngine>(engine_cfg);
  } catch (const std::exception & e) {
    std::cerr << "[GreenLightYolo] 引擎初始化失败: " << e.what() << std::endl;
    impl_->ready = false;
    return;
  }

  impl_->ready = impl_->engine && impl_->engine->ready();
  if (!impl_->ready) {
    std::cerr << "[GreenLightYolo] 模型未就绪: " << cfg.model_path
              << "（检查 OpenVINO 是否安装、IR 版本是否匹配）" << std::endl;
    return;
  }

  const auto & info = impl_->engine->info();
  std::cout << "[GreenLightYolo] model=" << cfg.model_path
            << " input=" << info.input_w << "x" << info.input_h
            << " layout=" << info.output_layout
            << " trigger=" << cfg.trigger
            << " every=" << cfg.infer_every_n_frames
            << " conf=" << cfg.min_confidence
            << " roi=" << (cfg.roi_enabled ? cfg.roi_mode : std::string("off"))
            << " target_px=" << cfg.target_object_px
            << " near_full>=" << (cfg.near_full_frame ? cfg.near_lamp_px : 0.0) << "px"
            << std::endl;
}

GreenLightYolo::~GreenLightYolo() = default;

bool GreenLightYolo::enabled() const { return impl_ && impl_->cfg.enabled; }

bool GreenLightYolo::ready() const { return impl_ && impl_->ready; }

const GreenLightYoloConfig & GreenLightYolo::config() const
{
  static const GreenLightYoloConfig kDefault{};
  return impl_ ? impl_->cfg : kDefault;
}

GreenLightYoloResult GreenLightYolo::detect(
  const cv::Mat & bgr,
  const std::optional<GuideLightDetection> & hsv_primary,
  uint64_t frame_id)
{
  GreenLightYoloResult out;
  if (!impl_ || !impl_->cfg.enabled) return out;

  out.ready = impl_->ready;
  if (!impl_->ready || !impl_->engine || bgr.empty()) return out;

  Impl & s = *impl_;
  const auto & cfg = s.cfg;

  // 1) 频率门控
  const int n = std::max(1, cfg.infer_every_n_frames);
  bool wanted = (n <= 1) || (frame_id % static_cast<uint64_t>(n) == 0U);

  // 2) 事件门控：HSV 稳的时候不花算力，但仍周期性复核
  if (wanted && cfg.trigger == "on_uncertain") {
    const bool uncertain = (!hsv_primary) || (hsv_primary->score < cfg.uncertain_score);
    if (uncertain) {
      wanted = true;                     // HSV 不确定 → 交给 YOLO 复核
    } else {
      // HSV 自己很确定：仍然每 confirm_every_n_frames 帧复核一次。
      // 否则 YOLO 永不运行，倒影/反光这类 HSV 误检没人拦得住。
      const int period = std::max(1, cfg.confirm_every_n_frames);
      wanted = (cfg.confirm_every_n_frames > 0) &&
               (frame_id % static_cast<uint64_t>(period) == 0U);
    }
  }

  if (!wanted) {
    out.ran = false;
    out.roi = s.last_roi;
    out.detections = s.last_dets;  // 复用上一次结果，供融合判断「该处确实没有灯」
    // 缓存结果的有效期：YOLO 不是每帧都跑，最近这次确认在几帧内仍然算数，
    // 否则否决逻辑只在推理帧生效，倒影框会一闪一闪。
    out.dets_age = (s.last_dets_frame > 0)
                     ? static_cast<int>(frame_id - s.last_dets_frame)
                     : -1;
    out.misses = s.miss_streak;
    return out;
  }

  // 3) 计算 ROI：始终以绿灯为主体。窗口大小由“已知灯盘尺寸”反算，
  //    HSV 有结果就用它的灯心/尺寸，HSV 这一帧没结果就用最近一次确认的灯心/尺寸，
  //    两者都没有（冷启动）才退回静态区域。
  const double net_side = static_cast<double>(std::max(
    1, std::min(impl_->engine->info().input_w, impl_->engine->info().input_h)));
  const auto lamp_roi = [&](cv::Point2f center, double side_px, int misses) {
    double want = side_px * net_side / cfg.target_object_px * (1.0 + cfg.pad_ratio);
    want *= std::pow(cfg.expand_factor, std::min(misses, 3));
    want = std::clamp(want, static_cast<double>(cfg.min_side), static_cast<double>(cfg.max_side));
    const double side = std::min(want, static_cast<double>(std::min(bgr.cols, bgr.rows)));
    const int s_px = std::max(2, static_cast<int>(std::lround(side)));
    // 贴边时「平移窗口」而不是「裁掉一条」：否则窗口被压成长方形，灯就不在框中心了
    // （画面底部的大灯以前就出现这种现象）。
    int x = static_cast<int>(std::lround(center.x)) - s_px / 2;
    int y = static_cast<int>(std::lround(center.y)) - s_px / 2;
    x = std::clamp(x, 0, std::max(0, bgr.cols - s_px));
    y = std::clamp(y, 0, std::max(0, bgr.rows - s_px));
    return cv::Rect(x, y, s_px, s_px);
  };

  cv::Rect roi;
  bool near_full = false;
  if (cfg.roi_enabled) {
    if (cfg.roi_mode != "dynamic") {
      roi = clip_rect(cfg.static_roi, bgr.size());
    } else if (hsv_primary) {
      const double side_px = static_cast<double>(
        std::max(hsv_primary->bbox.width, hsv_primary->bbox.height));
      // 近距大目标：紧裁会把灯放大到脱离训练分布，改走整帧 + letterbox
      if (cfg.near_full_frame && side_px >= cfg.near_lamp_px) {
        near_full = true;
        roi = cv::Rect();
      } else {
        roi = lamp_roi(hsv_primary->center, side_px, s.miss_streak);
      }
    } else if (s.has_last_center && s.last_lamp_side > 0.0 &&
               s.miss_streak < std::max(1, cfg.reset_after_misses)) {
      // HSV 这一帧没结果：继续围着上次确认的灯裁，尺寸仍按灯盘反算（不会越滚越大）
      roi = lamp_roi(s.last_center, s.last_lamp_side, s.miss_streak);
    } else {
      roi = clip_rect(cfg.static_roi, bgr.size());
    }
    // 模型输入小于 ROI 时，放大 ROI 只会带来无意义的插值，这里不额外处理
    const int min_input = std::min(
      impl_->engine->info().input_w, impl_->engine->info().input_h);
    if (min_input > 0 && box_side_int(roi) > 0) {
      // ROI 过小（< 1/8 输入）时给个下限，避免极端插值放大
      const int floor_side = std::max(32, min_input / 8);
      if (box_side_int(roi) < floor_side) {
        const double half = floor_side * 0.5;
        roi = clip_rect(cv::Rect(
          static_cast<int>(std::lround(roi.x + roi.width * 0.5 - half)),
          static_cast<int>(std::lround(roi.y + roi.height * 0.5 - half)),
          floor_side, floor_side), bgr.size());
      }
    }
  }

  // 4) 推理
  const auto t0 = Clock::now();
  std::vector<RawDetection> dets = impl_->engine->infer(bgr, roi);
  const auto t1 = Clock::now();

  out.ready = true;
  out.ran = true;
  out.roi = roi;
  out.infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  out.detections = std::move(dets);

  // 记录最近一次确认到的绿灯位置：HSV 优先，其次用 YOLO 得分最高的框。
  // 下一帧即使 HSV 没结果，ROI 也会围着这个位置裁，而不是退回整块静态区域。
  if (hsv_primary) {
    s.last_center = hsv_primary->center;
    s.last_lamp_side = std::max(hsv_primary->bbox.width, hsv_primary->bbox.height);
    s.has_last_center = true;
  } else if (!out.detections.empty()) {
    const RawDetection * best = &out.detections.front();
    for (const auto & d : out.detections) {
      if (d.score > best->score) best = &d;
    }
    s.last_center = cv::Point2f(best->box.x + best->box.width * 0.5f,
                                best->box.y + best->box.height * 0.5f);
    s.last_lamp_side = std::max<double>(best->box.width, best->box.height);
    s.has_last_center = true;
  }

  // 调试：DART_GL_DEBUG=1 时打印本帧走的哪条 ROI 路径，便于现场核对
  if (const char * dbg = std::getenv("DART_GL_DEBUG"); dbg != nullptr && *dbg == '1') {
    std::cerr << "[GreenLightYolo] frame=" << frame_id
              << " mode=" << (near_full ? "full" : (roi.empty() ? "static" : "crop"))
              << " roi=" << roi.x << "," << roi.y << " " << roi.width << "x" << roi.height
              << " dets=" << out.detections.size()
              << " ms=" << out.infer_ms << std::endl;
  }

  // 5) 丢失处理：连续漏检到阈值就退回静态/全域搜索
  if (out.detections.empty()) {
    ++s.miss_streak;
    if (s.miss_streak >= cfg.reset_after_misses) {
      s.last_roi = cv::Rect();
    } else {
      s.last_roi = roi;
    }
  } else {
    s.miss_streak = 0;
    s.last_roi = roi;
  }
  out.misses = s.miss_streak;
  s.last_dets = out.detections;
  s.last_dets_frame = frame_id;
  return out;
}

std::vector<GuideLightDetection> GreenLightYolo::fuse(
  const cv::Mat & bgr,
  std::vector<GuideLightDetection> hsv,
  const GreenLightYoloResult & yolo_result)
{
  if (!impl_ || !impl_->cfg.enabled || !yolo_result.ready) return hsv;

  const auto & cfg = impl_->cfg;
  const auto & dets = yolo_result.detections;
  std::vector<bool> consumed(dets.size(), false);
  std::vector<GuideLightDetection> fused;
  fused.reserve(hsv.size() + dets.size());

  // 这一帧 YOLO 是否真的确认到了灯（至少一个框达到互认置信度）。
  // 只有确认到了才允许否决 HSV 候选，避免 YOLO 自己漏检时把真灯杀掉。
  // 缓存结果在多少帧内仍然算数：必须覆盖「两次真实推理的间隔」，
  // 否则中间那几帧没有有效确认，倒影会周期性冒出来。
  const int kDetsValidFrames = std::max(
    8, cfg.confirm_every_n_frames + std::max(1, cfg.infer_every_n_frames));
  const bool dets_valid = yolo_result.ran ||
    (yolo_result.dets_age >= 0 && yolo_result.dets_age <= kDetsValidFrames);
  const bool yolo_confirmed = [&]() {
    if (!dets_valid) return false;
    for (const auto & d : dets) {
      if (d.score >= cfg.add_conf) return true;
    }
    return false;
  }();

  // R1/R3：逐条 HSV 结果找最近的 YOLO 框
  // 先做一对一分配：一个 YOLO 框只能认领一个 HSV 斑。
  // 否则灯下方紧贴的倒影会「蹭」到同一个框上被当成已确认，否决逻辑就失效了。
  std::vector<int> det_of(hsv.size(), -1);
  if (dets_valid) {
    struct Pair { float dist; int li; int di; };
    std::vector<Pair> pairs;
    for (size_t li = 0; li < hsv.size(); ++li) {
      const auto & light = hsv[li];
      const float radius = std::max(
        kAssocMinRadiusPx,
        static_cast<float>(kAssocSideGain * std::max(light.bbox.width, light.bbox.height)));
      for (size_t di = 0; di < dets.size(); ++di) {
        const auto & d = dets[di];
        const cv::Point2f c(d.box.x + d.box.width * 0.5f, d.box.y + d.box.height * 0.5f);
        const float dist = static_cast<float>(cv::norm(c - light.center));
        if (dist <= radius) pairs.push_back(Pair{dist, static_cast<int>(li), static_cast<int>(di)});
      }
    }
    // 距离近的先配对，配到就锁定（一对一），剩下的候选再走否决逻辑
    std::sort(pairs.begin(), pairs.end(),
      [](const Pair & a, const Pair & b) { return a.dist < b.dist; });
    for (const auto & p : pairs) {
      if (det_of[static_cast<size_t>(p.li)] >= 0) continue;
      if (consumed[static_cast<size_t>(p.di)]) continue;
      det_of[static_cast<size_t>(p.li)] = p.di;
      consumed[static_cast<size_t>(p.di)] = true;
    }
  }

  for (auto & light : hsv) {
    const size_t li = static_cast<size_t>(&light - hsv.data());
    const int best = det_of[li];

    if (best >= 0) {
      const auto & d = dets[static_cast<size_t>(best)];
      light.yolo_score = d.score;
      if (d.score >= cfg.add_conf) {
        // R1：两路互认 → 用 YOLO 定范围，用 HSV 质心定坐标
        light.source = LightSource::Hybrid;
        light.score = std::max(light.score, static_cast<double>(d.score));
        if (cfg.refine_center) {
          const cv::Rect box = to_int_rect(d.box, bgr.size());
          if (const auto refined =
                refine_center_in_box(bgr, box, cfg.refine_green_diff, cfg.refine_min_val)) {
            light.center = *refined;
          }
        }
      }
      fused.push_back(std::move(light));
      continue;
    }

    // R3：YOLO 跑了、该处没有任何框、且 HSV 自己分数也低 → 判为干扰（默认关闭）
    if (dets_valid && cfg.reject_unconfirmed && light.score < cfg.reject_score) {
      continue;
    }
    // R3b：YOLO 这一帧确实看到了灯，但这个 HSV 候选身边没有它的框 →
    //      判为倒影/反光之类的干扰（远距 24 m 的倒影就是靠这条清掉）。
    if (cfg.veto_unconfirmed_when_confirmed && yolo_confirmed) {
      continue;
    }
    fused.push_back(std::move(light));
  }

  // R2：HSV 没找到但 YOLO 找到了（过曝/偏色导致 HSV 丢灯时的兜底）
  if (cfg.allow_yolo_only && dets_valid) {
    for (size_t i = 0; i < dets.size(); ++i) {
      if (consumed[i]) continue;
      const auto & d = dets[i];
      if (d.score < cfg.add_conf) continue;

      GuideLightDetection light;
      light.bbox = to_int_rect(d.box, bgr.size());
      light.center = cv::Point2f(
        d.box.x + d.box.width * 0.5f, d.box.y + d.box.height * 0.5f);
      light.area = static_cast<double>(light.bbox.area());
      light.score = static_cast<double>(d.score);
      light.source = LightSource::Yolo;
      light.yolo_score = d.score;
      if (cfg.refine_center) {
        if (const auto refined =
              refine_center_in_box(bgr, light.bbox, cfg.refine_green_diff, cfg.refine_min_val)) {
          light.center = *refined;
        }
      }
      fused.push_back(std::move(light));
    }
  }

  std::sort(fused.begin(), fused.end(),
    [](const GuideLightDetection & a, const GuideLightDetection & b) { return a.score > b.score; });

  // 单帧最多输出 5 个候选，防止异常帧淹没下游
  if (fused.size() > 5) fused.resize(5);
  return fused;
}

}  // namespace dart_vision