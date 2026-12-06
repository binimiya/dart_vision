#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iostream>
#include <optional>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>

#include "dart_vision/armor_detector.hpp"
#include "dart_vision/camera_source.hpp"
#include "dart_vision/guide_light_detector.hpp"
#include "dart_vision/types.hpp"
#include "dart_vision/visualizer.hpp"
#include "dart_vision/yaw_solver.hpp"

namespace
{
std::atomic<bool> g_stop_requested{false};

void handle_signal(int)
{
  g_stop_requested.store(true);
}

// 装甲板 ROI：以绿引导灯为锚点，灯心左右各 1 个灯直径（总宽 2 直径）、向上 2 个灯直径。
// 灯静止时用死区 + 平滑保持 ROI 静止，灯移动时 ROI 跟随；丢灯后短暂保持再回到全图。
constexpr float kRoiHalfWidthDiam = 1.0f;
constexpr float kRoiHeightDiam = 2.0f;
constexpr int kRoiHoldLostFrames = 5;
constexpr double kRoiSmoothAlpha = 0.5;
constexpr float kRoiDeadbandRatio = 0.05f;

cv::Rect roi_from_light(const dart_vision::GuideLightDetection & light)
{
  const float d = std::max(
    1.0f,
    std::max(static_cast<float>(light.bbox.width), static_cast<float>(light.bbox.height)));
  const int w = static_cast<int>(std::lround(2.0f * kRoiHalfWidthDiam * d));
  const int h = static_cast<int>(std::lround(kRoiHeightDiam * d));
  return cv::Rect(
    static_cast<int>(std::lround(light.center.x)) - w / 2,
    static_cast<int>(std::lround(light.center.y)) - h,
    w, h);
}

void smooth_roi(cv::Rect & roi, const cv::Rect & target, float deadband)
{
  if (std::abs(target.x - roi.x) <= deadband &&
      std::abs(target.y - roi.y) <= deadband &&
      std::abs(target.width - roi.width) <= deadband &&
      std::abs(target.height - roi.height) <= deadband) {
    return;
  }
  auto blend = [](int cur, int dst) {
    return static_cast<int>(std::lround(kRoiSmoothAlpha * dst + (1.0 - kRoiSmoothAlpha) * cur));
  };
  roi.x = blend(roi.x, target.x);
  roi.y = blend(roi.y, target.y);
  roi.width = blend(roi.width, target.width);
  roi.height = blend(roi.height, target.height);
}

void print_usage(const char * prog)
{
  std::cout
    << "Usage: " << prog << " [options]\n"
    << "Options:\n"
    << "  --camera-config <path>    相机与内参配置文件 (默认: config/camera.yaml)\n"
    << "  --detector-config <path>  检测与解算配置文件 (默认: config/detector.yaml)\n"
    << "  --video <path>            使用本地视频文件替代海康相机\n"
    << "  --image <path>            使用单张图片循环测试替代海康相机\n"
    << "  --no-gui                  关闭 OpenCV 窗口，仅终端实时输出 Yaw 差值\n"
    << "  -h, --help                显示帮助\n";
}
}  // namespace

int main(int argc, char ** argv)
{
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  std::string camera_yaml = "config/camera.yaml";
  std::string detector_yaml = "config/detector.yaml";
  std::string override_source;
  std::string override_path;
  bool force_no_gui = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--camera-config" && i + 1 < argc) {
      camera_yaml = argv[++i];
    } else if (arg == "--detector-config" && i + 1 < argc) {
      detector_yaml = argv[++i];
    } else if (arg == "--video" && i + 1 < argc) {
      override_source = "video";
      override_path = argv[++i];
    } else if (arg == "--image" && i + 1 < argc) {
      override_source = "image";
      override_path = argv[++i];
    } else if (arg == "--no-gui") {
      force_no_gui = true;
    } else {
      std::cerr << "Unknown argument: " << arg << std::endl;
      print_usage(argv[0]);
      return 1;
    }
  }

  try {
    // 禁用 OpenCV 内部过多线程，避免与 OpenVINO 抢占 Intel CPU 核
    cv::setNumThreads(1);

    auto cam_cfg = dart_vision::load_camera_config(camera_yaml);
    if (!override_source.empty()) {
      cam_cfg.source = override_source;
      cam_cfg.video_path = override_path;
    }

    auto camera = dart_vision::create_camera_source(cam_cfg);
    dart_vision::GuideLightDetector light_detector(detector_yaml);
    dart_vision::ArmorDetector armor_detector(detector_yaml);
    dart_vision::YawSolver yaw_solver(camera_yaml, detector_yaml);
    dart_vision::Visualizer visualizer(detector_yaml);

    if (force_no_gui) {
      visualizer.set_show_window(false);
    }

    std::cout << "=== Dart Vision started ===\n"
              << "  Camera   : " << camera->name() << "\n"
              << "  LightDet : " << (light_detector.enabled() ? "ON" : "OFF") << "\n"
              << "  ArmorDet : " << (armor_detector.enabled() && armor_detector.ready() ? "ON (YOLO26)" : "OFF") << "\n"
              << "  Press 'q' or Ctrl+C to quit." << std::endl;

    uint64_t frame_id = 0;
    bool paused = false;
    double smoothed_fps = 0.0;
    auto last_loop_time = dart_vision::Clock::now();
    std::optional<cv::Rect> armor_roi;
    int roi_lost_frames = 0;

    cv::Mat frame;
    dart_vision::TimePoint ts{};

    while (!g_stop_requested.load()) {
      if (!paused) {
        if (!camera->read(frame, ts, 1000)) {
          if (cam_cfg.source == "video" && !cam_cfg.loop_video) {
            std::cout << "[Main] Video ended." << std::endl;
            break;
          }
          std::cerr << "[Main] Waiting for camera frame..." << std::endl;
          continue;
        }
        ++frame_id;
      }

      if (frame.empty()) continue;

      auto t0 = dart_vision::Clock::now();

      dart_vision::FrameOutput output;
      output.frame_id = frame_id;
      output.timestamp = ts;

      // 双目标独立同时检测，互不干扰
      output.lights = light_detector.detect(frame);
      output.armors = armor_detector.detect(frame);

      // 绿引导灯联动 ROI：灯心左右各 1 个灯直径、向上 2 个灯直径；
      // 灯静止时 ROI 保持静止（死区 + 平滑），灯移动时跟随。
      // 装甲板推理仍走全图（裁剪会破坏数字识别），ROI 只做输出门控与可视化。
      if (const auto light = output.primary_light()) {
        roi_lost_frames = 0;
        const float d = std::max(
          1.0f,
          std::max(
            static_cast<float>(light->bbox.width),
            static_cast<float>(light->bbox.height)));
        const cv::Rect desired = roi_from_light(*light);
        if (!armor_roi) {
          armor_roi = desired;
        } else {
          smooth_roi(*armor_roi, desired, std::max(2.0f, kRoiDeadbandRatio * d));
        }
        const cv::Rect clipped = *armor_roi & cv::Rect(0, 0, frame.cols, frame.rows);
        if (clipped.width > 0 && clipped.height > 0) {
          armor_roi = clipped;
        } else {
          armor_roi.reset();
        }
      } else if (armor_roi && ++roi_lost_frames > kRoiHoldLostFrames) {
        armor_roi.reset();
      }

      // 识别到引导灯（或刚丢失的前几帧）时，ROI 外的装甲板不输出；
      // ROI 为空（长时间无灯）时保持全图输出，避免丢灯时装甲板一起消失。
      if (armor_roi) {
        auto & armors = output.armors;
        armors.erase(
          std::remove_if(
            armors.begin(), armors.end(),
            [&armor_roi](const dart_vision::ArmorDetection & a) {
              return !armor_roi->contains(a.center);
            }),
          armors.end());
      }
      output.armor_roi = armor_roi;

      // 统一去畸变与 Yaw 差值解算（带独立平滑滤波）
      yaw_solver.process(output);

      auto t1 = dart_vision::Clock::now();
      output.detect_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

      const double loop_dt = std::chrono::duration<double>(t1 - last_loop_time).count();
      last_loop_time = t1;
      if (loop_dt > 1e-5) {
        const double inst_fps = 1.0 / loop_dt;
        smoothed_fps = (smoothed_fps <= 0.1) ? inst_fps : (0.15 * inst_fps + 0.85 * smoothed_fps);
      }
      output.fps = smoothed_fps;

      // 终端实时打印双目标 Yaw 差值
      visualizer.print_terminal(output, camera->exposure_ms());

      // 若手动开启了录屏，写入原始帧
      visualizer.write_record_frame(frame);

      // 屏幕可视化与按键控制
      if (visualizer.show_window()) {
        cv::Mat canvas = visualizer.render(
          frame, output, yaw_solver.principal_point(), camera->exposure_ms(), camera->name());
        int key = visualizer.show(canvas, light_detector.debug_mask());
        if (key == 'q' || key == 'Q' || key == 27) {
          break;
        } else if (key == 's' || key == 'S') {
          visualizer.save_snapshot(frame);
        } else if (key == 'r' || key == 'R') {
          visualizer.toggle_recording(frame.size(), smoothed_fps);
        } else if (key == 'm' || key == 'M') {
          visualizer.toggle_light_mask();
        } else if (key == 65362 || key == 0x01000013 || key == 0x260000) {  // ↑
          camera->adjust_exposure(+0.5);
        } else if (key == 65364 || key == 0x01000015 || key == 0x280000) {  // ↓
          camera->adjust_exposure(-0.5);
        } else if (key == ' ') {
          paused = !paused;
          std::cout << "[Main] " << (paused ? "Paused" : "Resumed") << std::endl;
        }
      }
    }
  } catch (const std::exception & e) {
    std::cerr << "[Fatal] " << e.what() << std::endl;
    return 1;
  }

  std::cout << "=== Dart Vision exited cleanly ===" << std::endl;
  return 0;
}
