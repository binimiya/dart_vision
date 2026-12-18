#include "dart_vision/guide_light_detector.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

namespace dart_vision
{

namespace
{
constexpr double kPi = 3.14159265358979323846;

int make_odd_positive(int v)
{
  if (v <= 0) return 0;
  return (v % 2 == 0) ? (v + 1) : v;
}
}  // namespace

GuideLightConfig GuideLightDetector::load_config(const std::string & detector_yaml_path)
{
  YAML::Node root = YAML::LoadFile(detector_yaml_path);
  GuideLightConfig cfg;
  if (root["guide_light"]) {
    auto n = root["guide_light"];
    if (n["enabled"]) cfg.enabled = n["enabled"].as<bool>();
    if (n["min_green_diff"]) cfg.min_green_diff = n["min_green_diff"].as<int>();
    if (n["min_green_val"]) cfg.min_green_val = n["min_green_val"].as<int>();
    if (n["max_blue_excess"]) cfg.max_blue_excess = n["max_blue_excess"].as<int>();
    if (n["enable_overexposure_fusion"]) cfg.enable_overexposure_fusion = n["enable_overexposure_fusion"].as<bool>();
    if (n["bright_core_thresh"]) cfg.bright_core_thresh = n["bright_core_thresh"].as<int>();
    if (n["halo_dilate_px"]) cfg.halo_dilate_px = n["halo_dilate_px"].as<int>();
    if (n["min_halo_green_ratio"]) cfg.min_halo_green_ratio = n["min_halo_green_ratio"].as<double>();
    if (n["morph_close_size"]) cfg.morph_close_size = n["morph_close_size"].as<int>();
    if (n["morph_open_size"]) cfg.morph_open_size = n["morph_open_size"].as<int>();
    if (n["min_area"]) cfg.min_area = n["min_area"].as<double>();
    if (n["max_area"]) cfg.max_area = n["max_area"].as<double>();
    if (n["min_circularity"]) cfg.min_circularity = n["min_circularity"].as<double>();
    if (n["min_solidity"]) cfg.min_solidity = n["min_solidity"].as<double>();
    if (n["max_aspect_ratio"]) cfg.max_aspect_ratio = n["max_aspect_ratio"].as<double>();
    if (n["enable_dark_surround"]) cfg.enable_dark_surround = n["enable_dark_surround"].as<bool>();
    if (n["surround_ring_px"]) cfg.surround_ring_px = n["surround_ring_px"].as<int>();
    if (n["max_surround_ratio"]) cfg.max_surround_ratio = n["max_surround_ratio"].as<double>();
    if (n["surround_min_pixels"]) cfg.surround_min_pixels = n["surround_min_pixels"].as<int>();
    if (n["track_min_hits"]) cfg.track_min_hits = n["track_min_hits"].as<int>();
    if (n["track_max_gap"]) cfg.track_max_gap = n["track_max_gap"].as<int>();
    if (n["track_max_dist_px"]) cfg.track_max_dist_px = n["track_max_dist_px"].as<double>();
    if (n["downscale"]) cfg.downscale = n["downscale"].as<int>();
  if (n["full_scan_every_n"]) cfg.full_scan_every_n = std::max(1, n["full_scan_every_n"].as<int>());
    if (n["downscale_small_lamp_px"]) cfg.downscale_small_lamp_px = n["downscale_small_lamp_px"].as<double>();
  if (n["roi_follow"]) cfg.roi_follow = n["roi_follow"].as<bool>();
  if (n["roi_pad_diam"]) cfg.roi_pad_diam = n["roi_pad_diam"].as<double>();
  if (n["roi_min_side"]) cfg.roi_min_side = n["roi_min_side"].as<int>();
  if (n["roi_max_side"]) cfg.roi_max_side = n["roi_max_side"].as<int>();
  }
  return cfg;
}

GuideLightDetector::GuideLightDetector(const GuideLightConfig & cfg) : cfg_(cfg) {}

GuideLightDetector::GuideLightDetector(const std::string & detector_yaml_path)
: cfg_(load_config(detector_yaml_path))
{
}

std::vector<GuideLightDetection> GuideLightDetector::detect(const cv::Mat & bgr_img)
{
  std::vector<GuideLightDetection> results;
  if (!cfg_.enabled || bgr_img.empty() || bgr_img.channels() != 3) {
    last_mask_.release();
    return results;
  }

  // 0. 粗定位在 1/ds 图上做（可回退全分辨率），输出坐标再乘回原图。
  //    面积阈值按原图像素理解（内部按 ds² 换算），形态学核与光晕半径同步缩小。
  auto detect_raw = [&](int ds) -> std::vector<GuideLightDetection> {
  cv::Mat reduced;
  if (ds > 1) {
    cv::pyrDown(bgr_img, reduced);
    if (ds >= 4) {
      cv::Mat twice;
      cv::pyrDown(reduced, twice);
      reduced = twice;
    }
  }
  const cv::Mat & img = (ds > 1 && !reduced.empty()) ? reduced : bgr_img;
  const double area_scale = static_cast<double>(ds) * static_cast<double>(ds);
  const auto scale_px = [ds](int v) { return std::max(1, static_cast<int>(std::lround(v / static_cast<double>(ds)))); };

  // 1. 分离 BGR 通道：RM 飞镖引导灯偏青绿 (~510-525nm)，B 与 G 往往接近而 R 显著偏低
  //    使用 (G - R >= min_green_diff) 剔除白光/红光，用 (B - G <= max_blue_excess) 剔除纯蓝装甲板灯条
  std::vector<cv::Mat> ch(3);
  cv::split(img, ch);
  const cv::Mat & B = ch[0];
  const cv::Mat & G = ch[1];
  const cv::Mat & R = ch[2];

  cv::Mat g_minus_r, b_minus_g;
  cv::subtract(G, R, g_minus_r);  // uint8 饱和减法: max(0, G - R)
  cv::subtract(B, G, b_minus_g);  // uint8 饱和减法: max(0, B - G)

  cv::Mat green_mask = (g_minus_r >= cfg_.min_green_diff) &
                       (b_minus_g <= cfg_.max_blue_excess) &
                       (G >= cfg_.min_green_val);

  // 2. 抗过曝融合：高曝光下绿灯中心呈白芯或青白芯 (G >= bright_core_thresh 且不偏纯蓝)
  //    仅融合被绿色/青绿光晕包围的过曝核心，消除原 R>=thresh-25 造成的青白过渡带空洞，同时拒绝纯白日光灯
  cv::Mat candidate_mask = green_mask.clone();
  if (cfg_.enable_overexposure_fusion) {
    cv::Mat bright_core = (G >= cfg_.bright_core_thresh) & (b_minus_g <= cfg_.max_blue_excess);

    const int k = make_odd_positive(scale_px(cfg_.halo_dilate_px) * 2 + 1);
    cv::Mat green_halo;
    if (k > 1) {
      cv::Mat halo_kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
      cv::dilate(green_mask, green_halo, halo_kernel);
    } else {
      green_halo = green_mask;
    }

    // 仅融合被绿色光晕包围的过曝白芯，避免把纯白日光灯误合并进来
    cv::Mat valid_core;
    cv::bitwise_and(bright_core, green_halo, valid_core);
    cv::bitwise_or(candidate_mask, valid_core, candidate_mask);
  }

  // 3. 形态学滤波：闭运算填补过曝内核空洞，开运算去除孤立噪点
  if (int close_k = make_odd_positive(scale_px(cfg_.morph_close_size)); close_k > 1) {
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(close_k, close_k));
    cv::morphologyEx(candidate_mask, candidate_mask, cv::MORPH_CLOSE, kernel);
  }
  if (int open_k = make_odd_positive(scale_px(cfg_.morph_open_size)); open_k > 1) {
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(open_k, open_k));
    cv::morphologyEx(candidate_mask, candidate_mask, cv::MORPH_OPEN, kernel);
  }

  last_mask_ = candidate_mask;

  // 4. 轮廓提取 + 几何/绿色支撑约束 + 亮度加权亚像素质心
  const cv::Rect img_bounds(0, 0, img.cols, img.rows);
  const int pad = std::max(2, scale_px(cfg_.halo_dilate_px));

  auto halo_ratio_of = [&](const cv::Rect & bbox) -> double {
    cv::Rect halo_rect(bbox.x - pad, bbox.y - pad, bbox.width + 2 * pad, bbox.height + 2 * pad);
    halo_rect &= img_bounds;
    if (halo_rect.width <= 0 || halo_rect.height <= 0) return 0.0;
    const double green_pixels = static_cast<double>(cv::countNonZero(green_mask(halo_rect)));
    return green_pixels / static_cast<double>(halo_rect.area());
  };

  // 轮廓外环 G 均值 / 轮廓内 G 均值。手持灯外周是黑色设备，墙灯外周仍是绿色海报。
  // 外环像素不足（贴近图像边缘）时返回 false，视为不可判定、不拒绝。
  auto surround_ratio_of = [&](const std::vector<cv::Point> & contour, const cv::Rect & bbox,
                               double & ratio) -> bool {
    const int ring = std::max(1, scale_px(cfg_.surround_ring_px));
    cv::Rect roi(bbox.x - ring - 2, bbox.y - ring - 2,
                 bbox.width + 2 * ring + 4, bbox.height + 2 * ring + 4);
    roi &= img_bounds;
    if (roi.width <= 0 || roi.height <= 0) return false;

    cv::Mat roi_mask = cv::Mat::zeros(roi.size(), CV_8UC1);
    std::vector<std::vector<cv::Point>> shifted(1);
    shifted[0].reserve(contour.size());
    for (const auto & pt : contour) {
      shifted[0].emplace_back(pt.x - roi.x, pt.y - roi.y);
    }
    cv::drawContours(roi_mask, shifted, 0, cv::Scalar(255), cv::FILLED);

    cv::Mat dilated;
    cv::dilate(roi_mask, dilated,
               cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * ring + 1, 2 * ring + 1)));
    cv::Mat inv_mask;
    cv::bitwise_not(roi_mask, inv_mask);
    cv::Mat band;
    cv::bitwise_and(dilated, inv_mask, band);
    if (cv::countNonZero(band) < std::max(4, static_cast<int>(cfg_.surround_min_pixels / area_scale))) return false;

    const double inside = cv::mean(G(roi), roi_mask)[0];
    const double outer = cv::mean(G(roi), band)[0];
    ratio = outer / std::max(1.0, inside);
    return true;
  };

  auto make_detection = [&](const std::vector<cv::Point> & contour, const cv::Rect & bbox,
                            double area, double circularity, double halo_green_ratio,
                            double shape_weight) {
    cv::Mat roi_mask = cv::Mat::zeros(bbox.size(), CV_8UC1);
    std::vector<std::vector<cv::Point>> shifted_contours(1);
    shifted_contours[0].reserve(contour.size());
    for (const auto & pt : contour) {
      shifted_contours[0].emplace_back(pt.x - bbox.x, pt.y - bbox.y);
    }
    cv::drawContours(roi_mask, shifted_contours, 0, cv::Scalar(255), cv::FILLED);

    cv::Mat weighted_roi = cv::Mat::zeros(bbox.size(), CV_8UC1);
    G(bbox).copyTo(weighted_roi, roi_mask);

    GuideLightDetection det;
    cv::Moments m = cv::moments(weighted_roi, false);
    if (m.m00 > 1e-5) {
      det.center.x = static_cast<float>(bbox.x + m.m10 / m.m00);
      det.center.y = static_cast<float>(bbox.y + m.m01 / m.m00);
    } else {
      det.center.x = bbox.x + 0.5f * bbox.width;
      det.center.y = bbox.y + 0.5f * bbox.height;
    }

    const double mean_g = cv::mean(G(bbox), roi_mask)[0];
    // bbox 当前在降采样坐标系里，输出前乘回原图
    if (ds > 1) {
      det.center.x *= static_cast<float>(ds);
      det.center.y *= static_cast<float>(ds);
      det.bbox = cv::Rect(bbox.x * ds, bbox.y * ds, bbox.width * ds, bbox.height * ds);
    } else {
      det.bbox = bbox;
    }
    det.area = area;
    det.circularity = circularity;
    det.halo_green_ratio = halo_green_ratio;
    det.score = mean_g * shape_weight * (0.5 + halo_green_ratio);
    return det;
  };

  std::vector<GuideLightDetection> detections;

  // 4a. 严格通道：完整圆形灯斑（主要覆盖远距离小目标）
  std::vector<std::vector<cv::Point>> contours;  cv::findContours(candidate_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  for (const auto & contour : contours) {
    const double area = cv::contourArea(contour);
    if (area < cfg_.min_area || area > cfg_.max_area) continue;

    const double perimeter = cv::arcLength(contour, true);
    if (perimeter <= 1e-3) continue;

    const double circularity = 4.0 * kPi * area / (perimeter * perimeter);
    if (circularity < cfg_.min_circularity) continue;

    const cv::Rect bbox = cv::boundingRect(contour);
    const double aspect = static_cast<double>(std::max(bbox.width, bbox.height)) /
                          static_cast<double>(std::max(1, std::min(bbox.width, bbox.height)));
    if (aspect > cfg_.max_aspect_ratio) continue;

    std::vector<cv::Point> hull;
    cv::convexHull(contour, hull);
    const double hull_area = cv::contourArea(hull);
    const double solidity = (hull_area > 1e-3) ? (area / hull_area) : 0.0;
    if (solidity < cfg_.min_solidity) continue;

    const double halo_green_ratio = halo_ratio_of(bbox);
    if (halo_green_ratio < cfg_.min_halo_green_ratio) continue;

    if (cfg_.enable_dark_surround) {
      double surround_ratio = 0.0;
      if (surround_ratio_of(contour, bbox, surround_ratio) &&
          surround_ratio > cfg_.max_surround_ratio) continue;
    }

    detections.push_back(
      make_detection(contour, bbox, area, circularity, halo_green_ratio, std::min(1.0, circularity)));
  }
  return detections;
  };

  // 粗定位先在降采样图上跑；一张都没找到时回退全分辨率，
  // 保证远距小灯的能力与不降采样时完全一致（只在小灯/空场景多花一次全分辨率时间）。
  int work_ds = std::max(1, std::min(4, cfg_.downscale));
  if (work_ds > 1 && !tracks_.empty()) {
    double known_side = 0.0;
    for (const auto & t : tracks_) known_side = std::max(known_side, t.side);
    // 已知灯盘很小（远距）时用全分辨率，保证和小灯检测能力一致
    if (known_side > 0.0 && known_side < cfg_.downscale_small_lamp_px) work_ds = 1;
  }

  std::vector<GuideLightDetection> detections = detect_raw(work_ds);
  if (detections.empty() && work_ds > 1) {
    // 粗定位空手而归 → 回退全分辨率。这一步很贵（1440×1080 约 18ms），
    // 允许降频：最坏只是晚一帧发现新出现的灯，但能把搜索帧的成本摊薄。
    const int every = std::max(1, cfg_.full_scan_every_n);
    if (every <= 1 || (frame_index_ % static_cast<uint64_t>(every)) == 0U) {
      detections = detect_raw(1);
    }
  }

  // 5. 时间一致性：同一位置连续命中 track_min_hits 帧才输出，抑制单帧误检
  ++frame_index_;
  std::vector<GuideLightDetection> confirmed;
  std::vector<Track> next_tracks;
  std::vector<char> used(tracks_.size(), 0);
  const double max_dist2 = cfg_.track_max_dist_px * cfg_.track_max_dist_px;
  const uint64_t max_gap = static_cast<uint64_t>(std::max(0, cfg_.track_max_gap));

  for (const auto & det : detections) {
    int best = -1;
    double best_d2 = max_dist2;
    for (size_t i = 0; i < tracks_.size(); ++i) {
      if (used[i]) continue;
      if (frame_index_ - tracks_[i].last_frame > max_gap) continue;
      const double dx = tracks_[i].center.x - det.center.x;
      const double dy = tracks_[i].center.y - det.center.y;
      const double d2 = dx * dx + dy * dy;
      if (d2 < best_d2) {
        best = static_cast<int>(i);
        best_d2 = d2;
      }
    }

    Track track;
    if (best >= 0) {
      used[best] = 1;
      track = tracks_[best];
      track.hits += 1;
    } else {
      track.hits = 1;
    }
    track.center = det.center;
    track.side = std::max(det.bbox.width, det.bbox.height);
    track.last_frame = frame_index_;
    next_tracks.push_back(track);

    if (track.hits >= std::max(1, cfg_.track_min_hits)) confirmed.push_back(det);
  }

  // 本帧未命中的旧轨迹若还在允许丢失帧数内则保留，等待下一帧重新匹配
  for (size_t i = 0; i < tracks_.size(); ++i) {
    if (!used[i] && frame_index_ - tracks_[i].last_frame <= max_gap) {
      next_tracks.push_back(tracks_[i]);
    }
  }
  tracks_.swap(next_tracks);

  std::sort(confirmed.begin(), confirmed.end(), [](const GuideLightDetection & a, const GuideLightDetection & b) {
    return a.score > b.score;
  });

  return confirmed;
}

// 软件 ROI：只在以灯为中心的窗口里做分割。
// 裁剪是 1:1 的（不重采样），所以远距小灯的像素分辨率与全图完全一样，
// 只是把要扫的像素从 1440×1080 降到 240~640 见方。
std::vector<GuideLightDetection> GuideLightDetector::detect(
  const cv::Mat & bgr_img, cv::Rect roi)
{
  if (!cfg_.enabled || bgr_img.empty() || bgr_img.channels() != 3) {
    return detect(bgr_img);
  }
  roi &= cv::Rect(0, 0, bgr_img.cols, bgr_img.rows);
  if (roi.width < 64 || roi.height < 64) {
    last_roi_ = cv::Rect();
    return detect(bgr_img);           // ROI 退化（还没见过灯/太小）→ 全图
  }

  // 窗口移动时把已有轨迹一起平移，保证跨帧身份一致（否则会重新起一条新轨迹）
  if (roi != last_roi_) {
    const cv::Point d = roi.tl() - last_roi_.tl();
    if (last_roi_.width > 0 && (d.x != 0 || d.y != 0)) {
      for (auto & t : tracks_) {
        t.center.x += static_cast<float>(d.x);
        t.center.y += static_cast<float>(d.y);
      }
    }
    last_roi_ = roi;
  }

  std::vector<GuideLightDetection> res = detect(bgr_img(roi));
  const float ox = static_cast<float>(roi.x);
  const float oy = static_cast<float>(roi.y);
  for (auto & d : res) {
    d.center.x += ox;
    d.center.y += oy;
    d.bbox.x += roi.x;
    d.bbox.y += roi.y;
  }

  // 掩码贴回全图尺寸，'m' 键看到的仍是整画面
  // 上一帧的掩码要贴回整幅画面。ROI 尺寸在「整幅 <-> 裁剪」之间切换时
  // 会和旧掩码对不上，而子矩阵在 OpenCV 里是 fixedSize，尺寸不符会直接抛异常，
  // 所以这里按较小的那个尺寸贴，多出来的部分放弃。
  if (!last_mask_.empty() && last_mask_.size() != bgr_img.size()) {
    cv::Mat full = cv::Mat::zeros(bgr_img.size(), last_mask_.type());
    const int w = std::min(last_mask_.cols, roi.width);
    const int h = std::min(last_mask_.rows, roi.height);
    if (w > 0 && h > 0) {
      last_mask_(cv::Rect(0, 0, w, h)).copyTo(full(cv::Rect(roi.x, roi.y, w, h)));
    }
    last_mask_ = full;
  }
  return res;
}

}  // namespace dart_vision
