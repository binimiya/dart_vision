#include "dart_vision/visualizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

namespace dart_vision
{

namespace
{
std::string make_timestamp_tag()
{
  auto now = std::chrono::system_clock::now();
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
  std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
#ifdef _WIN32
  localtime_s(&tm_buf, &t);
#else
  localtime_r(&t, &tm_buf);
#endif
  std::ostringstream oss;
  oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S") << "_" << std::setw(3) << std::setfill('0') << ms.count();
  return oss.str();
}

std::string fmt_signed(double v, int precision = 3)
{
  std::ostringstream oss;
  oss << std::showpos << std::fixed << std::setprecision(precision) << v;
  return oss.str();
}

// 虚线矩形：用于标出绿灯 YOLO 本帧实际推理的 ROI
void draw_dashed_rect(
  cv::Mat & img, const cv::Rect & r, const cv::Scalar & color, int thickness = 1, int dash = 10)
{
  const int x2 = r.x + r.width - 1;
  const int y2 = r.y + r.height - 1;
  for (int x = r.x; x < x2; x += dash * 2) {
    cv::line(img, cv::Point(x, r.y), cv::Point(std::min(x + dash, x2), r.y), color, thickness);
    cv::line(img, cv::Point(x, y2), cv::Point(std::min(x + dash, x2), y2), color, thickness);
  }
  for (int y = r.y; y < y2; y += dash * 2) {
    cv::line(img, cv::Point(r.x, y), cv::Point(r.x, std::min(y + dash, y2)), color, thickness);
    cv::line(img, cv::Point(x2, y), cv::Point(x2, std::min(y + dash, y2)), color, thickness);
  }
}

// 光源标签：只用 ASCII，Hershey 字体不支持中文与「·」
const char * light_source_tag(LightSource s)
{
  switch (s) {
    case LightSource::Yolo: return "green Y";
    case LightSource::Hybrid: return "green HY";
    default: return "green H";
  }
}

cv::Scalar light_source_color(LightSource s)
{
  switch (s) {
    case LightSource::Yolo: return cv::Scalar(0, 165, 255);   // 橙：只有 YOLO 认出来
    case LightSource::Hybrid: return cv::Scalar(255, 230, 0); // 青：两路互认（最可信）
    default: return cv::Scalar(0, 220, 80);                   // 绿：只有 OpenCV
  }
}

}  // namespace

Visualizer::Visualizer(const std::string & detector_yaml_path)
{
  YAML::Node root = YAML::LoadFile(detector_yaml_path);
  if (root["display"]) {
    auto n = root["display"];
    if (n["show_window"]) cfg_.show_window = n["show_window"].as<bool>();
    if (n["window_scale"]) cfg_.window_scale = n["window_scale"].as<double>();
  if (n["display_every_n"]) cfg_.display_every_n = std::max(1, n["display_every_n"].as<int>());
    if (n["show_light_mask"]) cfg_.show_light_mask = n["show_light_mask"].as<bool>();
    if (n["terminal_print_hz"]) cfg_.terminal_print_hz = n["terminal_print_hz"].as<double>();
    if (n["save_dir"]) cfg_.save_dir = n["save_dir"].as<std::string>();
  }
}

Visualizer::~Visualizer()
{
  if (recording_ && writer_.isOpened()) {
    writer_.release();
    std::cout << "[Visualizer] Saved video: " << current_video_path_ << std::endl;
  }
  if (cfg_.show_window) {
    cv::destroyAllWindows();
  }
}

void Visualizer::print_terminal(const FrameOutput & out, double exposure_ms)
{
  const auto now = Clock::now();
  if (!first_print_ && cfg_.terminal_print_hz > 0.0) {
    const double min_dt_ms = 1000.0 / cfg_.terminal_print_hz;
    const double elapsed_ms =
      std::chrono::duration<double, std::milli>(now - last_print_time_).count();
    if (elapsed_ms < min_dt_ms) return;
  }
  first_print_ = false;
  last_print_time_ = now;

  std::ostringstream oss;
  oss << "[#" << std::setw(6) << out.frame_id
      << " | FPS:" << std::fixed << std::setprecision(1) << std::setw(5) << out.fps
      << " | " << std::setw(4) << out.detect_ms << "ms";
  if (exposure_ms > 0.0) {
    oss << " | exp:" << std::setprecision(2) << exposure_ms << "ms";
  }
  // 分阶段耗时：grab(取帧) hsv(绿灯分割) draw(绘制) show(送显) —— 定位帧率到底被谁吃掉
  oss << " | grab:" << std::setprecision(1) << out.grab_ms
      << " hsv:" << out.hsv_ms
      << " draw:" << out.draw_ms
      << " show:" << out.show_ms
      << " rec:" << out.rec_ms
      << " y:" << out.green_yolo_ms << " a:" << out.armor_ms;
  oss << "]  LIGHT: ";

  if (auto light = out.primary_light()) {
    oss << "FOUND (yaw=" << fmt_signed(light->yaw.yaw_deg, 3) << " deg"
        << ", du=" << fmt_signed(light->yaw.delta_u_px, 1) << " px)";
  } else {
    oss << "NONE";
  }

  oss << "  |  ARMOR: ";
  if (auto armor = out.primary_armor()) {
    oss << "FOUND[" << armor->color << "_" << armor->name
        << " " << std::fixed << std::setprecision(2) << armor->confidence << "]";
    if (armor->held) oss << "(held)";
    oss << " (yaw=" << fmt_signed(armor->yaw.yaw_deg, 3) << " deg"
        << ", du=" << fmt_signed(armor->yaw.delta_u_px, 1) << " px)";
  } else {
    oss << "NONE";
  }

  std::cout << oss.str() << std::endl;
}

cv::Mat Visualizer::render(
  const cv::Mat & raw_bgr,
  const FrameOutput & out,
  const cv::Point2f & principal_point,
  double exposure_ms,
  const std::string & source_name)
{
  cv::Mat canvas = raw_bgr.clone();
  const int cx = static_cast<int>(std::round(principal_point.x));
  const int cy = static_cast<int>(std::round(principal_point.y));

  // 1. 绘制相机标定光轴主点十字准星与水平基准中线
  cv::line(canvas, cv::Point(cx, 0), cv::Point(cx, canvas.rows - 1), cv::Scalar(160, 160, 160), 1, cv::LINE_AA);
  cv::line(canvas, cv::Point(cx - 24, cy), cv::Point(cx + 24, cy), cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  cv::line(canvas, cv::Point(cx, cy - 24), cv::Point(cx, cy + 24), cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  cv::circle(canvas, cv::Point(cx, cy), 4, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

  // 2. 绘制引导灯检测结果（框色区分主次，文字颜色区分来源：H=OpenCV / Y=YOLO / HY=互认）
  for (size_t i = 0; i < out.lights.size(); ++i) {
    const auto & l = out.lights[i];
    const bool is_primary = (i == 0);
    const cv::Scalar color = is_primary ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 160, 0);
    const cv::Scalar tag_col = light_source_color(l.source);
    const int thickness = is_primary ? 2 : 1;

    cv::rectangle(canvas, l.bbox, color, thickness);
    cv::drawMarker(canvas, l.center, color, cv::MARKER_CROSS, 18, thickness);

    if (is_primary) {
      cv::line(
        canvas,
        cv::Point(cx, static_cast<int>(std::round(l.center.y))),
        cv::Point(static_cast<int>(std::round(l.center.x)), static_cast<int>(std::round(l.center.y))),
        color, 2, cv::LINE_AA);
    }

    std::ostringstream tag;
    tag << light_source_tag(l.source);
    if (l.yolo_score > 0.0f) tag << " " << std::fixed << std::setprecision(2) << l.yolo_score;
    cv::Point text_pos(l.bbox.x, std::max(24, l.bbox.y - 8));
    cv::putText(canvas, tag.str(), text_pos, cv::FONT_HERSHEY_SIMPLEX, 0.65, tag_col, 2, cv::LINE_AA);
  }

  // 2b. 绿灯 YOLO 本帧实际推理的 ROI（虚线紫框），用于确认动态 ROI 是否真的在缩
  if (out.green_yolo_roi.width > 0 && out.green_yolo_roi.height > 0) {
    const cv::Rect & roi = out.green_yolo_roi;
    const bool full = (roi.x == 0 && roi.y == 0 && roi.width == canvas.cols && roi.height == canvas.rows);
    if (!full) {
      draw_dashed_rect(canvas, roi, cv::Scalar(255, 0, 255), 1, 12);
      std::ostringstream rtag;
      rtag << "YOLO ROI " << std::max(roi.width, roi.height) << "px";
      cv::putText(canvas, rtag.str(), cv::Point(roi.x + 4, std::min(canvas.rows - 8, roi.y + roi.height - 6)),
                  cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 0, 255), 1, cv::LINE_AA);
    }
  }

  // 3. 绿引导灯锚定的装甲板 ROI（仅门控与可视化，不裁剪推理输入）
  if (out.armor_roi) {
    const cv::Rect & roi = *out.armor_roi;
    const cv::Scalar roi_col(0, 200, 120);
    cv::rectangle(canvas, roi, roi_col, 1, cv::LINE_AA);
    cv::putText(
      canvas, "ARMOR ROI", cv::Point(roi.x + 4, std::max(16, roi.y - 6)),
      cv::FONT_HERSHEY_SIMPLEX, 0.5, roi_col, 1, cv::LINE_AA);
  }

  // 4. 绘制装甲板检测结果（橙黄/红蓝区分）
  for (size_t i = 0; i < out.armors.size(); ++i) {
    const auto & a = out.armors[i];
    const bool is_primary = (i == 0);
    const cv::Scalar color = (a.color == "red")
      ? (is_primary ? cv::Scalar(0, 140, 255) : cv::Scalar(0, 80, 180))
      : (is_primary ? cv::Scalar(255, 180, 0) : cv::Scalar(180, 120, 0));
    const int thickness = is_primary ? 2 : 1;

    // 绘制 4 角点多边形与角点圆点
    for (int k = 0; k < 4; ++k) {
      cv::line(canvas, a.keypoints[k], a.keypoints[(k + 1) % 4], color, thickness, cv::LINE_AA);
      cv::circle(canvas, a.keypoints[k], 4, cv::Scalar(0, 255, 255), cv::FILLED);
    }
    cv::drawMarker(canvas, a.center, cv::Scalar(0, 255, 255), cv::MARKER_TILTED_CROSS, 16, thickness);

    if (is_primary) {
      cv::line(
        canvas,
        cv::Point(cx, static_cast<int>(std::round(a.center.y))),
        cv::Point(static_cast<int>(std::round(a.center.x)), static_cast<int>(std::round(a.center.y))),
        color, 2, cv::LINE_AA);
    }

    std::ostringstream oss;
    oss << "ARMOR[" << a.color << "_" << a.name << " "
        << std::fixed << std::setprecision(2) << a.confidence
        << "] yaw:" << fmt_signed(a.yaw.yaw_deg, 3) << "deg";
    if (a.held) oss << " held";
    cv::Point text_pos(a.bbox.x, std::min(canvas.rows - 15, a.bbox.y + a.bbox.height + 24));
    cv::putText(canvas, oss.str(), text_pos, cv::FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv::LINE_AA);
  }

  // 4. 顶部半透明 HUD 信息栏（清晰区分两类目标的实时 Yaw 差值）
  const int hud_h = 148;
  cv::Mat roi = canvas(cv::Rect(0, 0, canvas.cols, std::min(hud_h, canvas.rows)));
  cv::Mat dark_bg(roi.size(), roi.type(), cv::Scalar(20, 20, 20));
  cv::addWeighted(roi, 0.45, dark_bg, 0.55, 0.0, roi);

  std::ostringstream header;
  header << source_name
         << " | FPS: " << std::fixed << std::setprecision(1) << out.fps
         << " | Detect: " << std::setprecision(1) << out.detect_ms << " ms";
  if (exposure_ms > 0.0) {
    header << " | Exp: " << std::setprecision(2) << exposure_ms << " ms";
  }
  // 分阶段耗时直接画在画面上，接物理屏时不用回终端
  header << " | g" << std::setprecision(1) << out.grab_ms
         << " h" << out.hsv_ms << " d" << out.draw_ms
         << " s" << out.show_ms << " r" << out.rec_ms;
  if (recording_) {
    header << " | [REC]";
  }
  cv::putText(canvas, header.str(), cv::Point(16, 28), cv::FONT_HERSHEY_SIMPLEX, 0.68, cv::Scalar(240, 240, 240), 2, cv::LINE_AA);

  std::string light_line = "LIGHT : NOT FOUND";
  cv::Scalar light_col(150, 150, 150);
  if (auto l = out.primary_light()) {
    light_line = "LIGHT : yaw = " + fmt_signed(l->yaw.yaw_deg, 3) + " deg"
               + "  (raw " + fmt_signed(l->yaw.raw_yaw_deg, 3) + ")"
               + "  |  du = " + fmt_signed(l->yaw.delta_u_px, 1) + " px";
    light_col = cv::Scalar(0, 255, 120);
  }
  cv::putText(canvas, light_line, cv::Point(16, 62), cv::FONT_HERSHEY_SIMPLEX, 0.72, light_col, 2, cv::LINE_AA);

  std::string armor_line = "ARMOR : NOT FOUND";
  cv::Scalar armor_col(150, 150, 150);
  if (auto a = out.primary_armor()) {
    std::ostringstream aoss;
    aoss << "ARMOR : [" << a->color << "_" << a->name << " "
         << std::fixed << std::setprecision(2) << a->confidence << "]";
    if (a->held) aoss << " (held)";
    aoss << "  yaw = " << fmt_signed(a->yaw.yaw_deg, 3) << " deg"
         << "  (raw " << fmt_signed(a->yaw.raw_yaw_deg, 3) << ")"
         << "  |  du = " << fmt_signed(a->yaw.delta_u_px, 1) << " px";
    armor_line = aoss.str();
    armor_col = cv::Scalar(0, 200, 255);
  }
  cv::putText(canvas, armor_line, cv::Point(16, 94), cv::FONT_HERSHEY_SIMPLEX, 0.72, armor_col, 2, cv::LINE_AA);

  // HUD 第四行：绿灯 YOLO 本帧状态（是否推理、耗时、ROI 边长）
  std::ostringstream gyoss;
  gyoss << "GreenYOLO : " << (out.green_yolo_ran ? "RUN " : "idle")
        << "  " << std::fixed << std::setprecision(1) << out.green_yolo_ms << " ms";
  if (out.green_yolo_roi.width > 0 && out.green_yolo_roi.height > 0) {
    gyoss << "  roi=" << std::max(out.green_yolo_roi.width, out.green_yolo_roi.height) << "px";
  } else {
    gyoss << "  roi=full";
  }
  cv::putText(canvas, gyoss.str(), cv::Point(16, 126), cv::FONT_HERSHEY_SIMPLEX, 0.66,
              out.green_yolo_ran ? cv::Scalar(255, 120, 255) : cv::Scalar(150, 150, 150), 2, cv::LINE_AA);

  // 底部快捷键提示
  cv::putText(
    canvas,
    "[q]Quit  [s]Save  [r]Rec  [R]Dataset  [m]LightMask  [Up]/[Down]Exp  [Space]Pause",
    cv::Point(16, canvas.rows - 14),
    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(210, 210, 210), 1, cv::LINE_AA);

  return canvas;
}

int Visualizer::pump()
{
  return cv::waitKeyEx(1);
}

int Visualizer::show(const cv::Mat & canvas, const cv::Mat & light_mask)
{
  if (!cfg_.show_window) return -1;

  cv::Mat disp;
  if (std::abs(cfg_.window_scale - 1.0) > 1e-2) {
    cv::resize(canvas, disp, cv::Size(), cfg_.window_scale, cfg_.window_scale, cv::INTER_AREA);
  } else {
    disp = canvas;
  }
  cv::imshow("Dart Vision (Light + Armor Yaw)", disp);

  if (cfg_.show_light_mask && !light_mask.empty()) {
    cv::Mat mask_disp;
    cv::resize(light_mask, mask_disp, cv::Size(), cfg_.window_scale * 0.7, cfg_.window_scale * 0.7, cv::INTER_NEAREST);
    cv::imshow("Guide Light Mask", mask_disp);
    mask_window_open_ = true;
  } else if (mask_window_open_) {
    cv::destroyWindow("Guide Light Mask");
    mask_window_open_ = false;
  }

  return cv::waitKeyEx(1);
}

void Visualizer::save_snapshot(const cv::Mat & raw_bgr)
{
  if (raw_bgr.empty()) return;
  std::filesystem::create_directories(cfg_.save_dir);
  std::string path = cfg_.save_dir + "/frame_" + make_timestamp_tag() + ".jpg";
  if (cv::imwrite(path, raw_bgr)) {
    std::cout << "[Visualizer] Saved snapshot: " << path << std::endl;
  }
}

void Visualizer::toggle_recording(const cv::Size & frame_size, double fps)
{
  if (recording_) {
    recording_ = false;
    if (writer_.isOpened()) writer_.release();
    std::cout << "[Visualizer] Stopped recording: " << current_video_path_ << std::endl;
    return;
  }

  std::filesystem::create_directories(cfg_.save_dir);
  current_video_path_ = cfg_.save_dir + "/record_" + make_timestamp_tag() + ".mp4";
  double rec_fps = (fps >= 5.0 && fps <= 120.0) ? fps : 30.0;
  int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
  if (writer_.open(current_video_path_, fourcc, rec_fps, frame_size, true)) {
    recording_ = true;
    std::cout << "[Visualizer] Started recording: " << current_video_path_ << std::endl;
  } else {
    std::cerr << "[Visualizer] Failed to open VideoWriter: " << current_video_path_ << std::endl;
  }
}

void Visualizer::write_record_frame(const cv::Mat & raw_bgr)
{
  if (recording_ && writer_.isOpened() && !raw_bgr.empty()) {
    writer_.write(raw_bgr);
  }
}

}  // namespace dart_vision
