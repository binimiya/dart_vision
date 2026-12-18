#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <cmath>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <yaml-cpp/yaml.h>

#include "dart_vision/armor_detector.hpp"
#include "dart_vision/camera_source.hpp"
#include "dart_vision/capture_recorder.hpp"
#include "dart_vision/green_light_yolo.hpp"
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
// 注意：当前只测绿灯引导，装甲板识别已停用（armor.enabled: false），此段代码保留待用。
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
    << "  --tag <name>              素材录制场次标签（如 15m / 24m / night），进目录名\n"
    << "  --reset-budget            清零素材录制的累计时长额度（到上限后用）\n"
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
  std::string session_tag;
  bool force_no_gui = false;
  bool reset_budget = false;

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
    } else if (arg == "--tag" && i + 1 < argc) {
      session_tag = argv[++i];
    } else if (arg == "--reset-budget") {
      reset_budget = true;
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
    dart_vision::GreenLightYolo green_light_yolo(detector_yaml);
    dart_vision::ArmorDetector armor_detector(detector_yaml);

    // 素材录制：默认按 'R' 手动开始/结束一场；--tag 用来标距离/条件
    dart_vision::RecordConfig record_cfg = dart_vision::RecordConfig::load(detector_yaml);
    record_cfg.session_tag = session_tag;
    dart_vision::CaptureRecorder recorder(record_cfg);
    if (reset_budget) recorder.reset_budget();
    if (record_cfg.auto_start) recorder.start_session();
    dart_vision::YawSolver yaw_solver(camera_yaml, detector_yaml);
    dart_vision::Visualizer visualizer(detector_yaml);

    // 装甲板 YOLO 降频：单帧推理 17~26 ms，在 18 ms 曝光（≈55 fps）下每帧都跑会把
    // 主循环拖回 35 fps 左右。绿引导灯仍逐帧检测（≈3 ms），装甲板按此间隔推理，
    // 间隔帧沿用上一帧结果（held=true），ROI 门控、Yaw 平滑与可视化行为不变。
    int armor_interval = 1;
    try {
      YAML::Node detector_root = YAML::LoadFile(detector_yaml);
      if (detector_root["armor"] && detector_root["armor"]["infer_every_n_frames"]) {
        armor_interval = std::max(1, detector_root["armor"]["infer_every_n_frames"].as<int>());
      }
    } catch (const std::exception & e) {
      std::cerr << "[Main] armor.infer_every_n_frames 读取失败，按 1（逐帧推理）处理: "
                << e.what() << std::endl;
    }

    if (force_no_gui) {
      visualizer.set_show_window(false);
    }

    std::cout << "=== Dart Vision started ===\n"
              << "  Camera   : " << camera->name() << "\n"
              << "  LightDet : " << (light_detector.enabled() ? "ON" : "OFF") << "\n"
              << "  GreenYOLO: "
              << (green_light_yolo.enabled()
                    ? (green_light_yolo.ready() ? "ON" : "ENABLED but model NOT ready (check OpenVINO / IR)")
                    : "OFF")
              << "\n"
              << "  Recorder : " << (recorder.enabled() ? "READY (press 'R' to start a session)" : "OFF")
              << "\n"
              << "  RecBudget: " << [&recorder] {
                   std::ostringstream oss;
                   oss << std::fixed << std::setprecision(1) << recorder.recorded_minutes() << " / ";
                   if (recorder.budget_minutes() > 0.0) oss << recorder.budget_minutes() << " min";
                   else oss << "unlimited";
                   return oss.str();
                 }()
              << "\n"
              << "  ArmorDet : " << (armor_detector.enabled() && armor_detector.ready() ? "ON (YOLO26)" : "OFF")
              << ", infer every " << armor_interval << " frame(s)\n"
              << "  Press 'q' or Ctrl+C to quit." << std::endl;

    uint64_t frame_id = 0;
    bool paused = false;
    double smoothed_fps = 0.0;
    std::deque<dart_vision::TimePoint> fps_window;
    std::optional<cv::Rect> armor_roi;
    int roi_lost_frames = 0;
    std::vector<dart_vision::ArmorDetection> last_armors;

    // HSV 软件 ROI：以上一帧确认到的灯为中心，只在该窗口内做分割。
    // 连续丢失时窗口逐帧放大，丢太久就回退全图重新搜。
    cv::Point2f hsv_roi_center{0.0f, 0.0f};
    double hsv_roi_side = 0.0;
    int hsv_miss_frames = 0;

    cv::Mat frame;
    dart_vision::TimePoint ts{};

    while (!g_stop_requested.load()) {
      double grab_ms = 0.0;
      if (!paused) {
        const auto tg0 = dart_vision::Clock::now();
        const bool got = camera->read(frame, ts, 1000);
        grab_ms = std::chrono::duration<double, std::milli>(
          dart_vision::Clock::now() - tg0).count();
        if (!got) {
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
      output.grab_ms = grab_ms;

      // 双目标独立检测，互不干扰：绿灯逐帧（轻量），装甲板 YOLO 按 infer_every_n_frames 降频
      // HSV 只在「以灯为中心」的窗口里扫：像素 1:1 裁剪，远距小灯分辨率不降，算量却掉一个数量级
      const auto & hsv_cfg = light_detector.config();
      cv::Rect hsv_roi;
      if (hsv_cfg.roi_follow && hsv_roi_side > 0.0 && hsv_miss_frames < 6) {
        double side = hsv_roi_side * hsv_cfg.roi_pad_diam *
                      std::pow(1.5, std::min(hsv_miss_frames, 3));
        side = std::clamp(side, static_cast<double>(hsv_cfg.roi_min_side),
                          static_cast<double>(hsv_cfg.roi_max_side));
        side = std::min(side, static_cast<double>(std::min(frame.cols, frame.rows)));
        const int s_px = std::max(64, static_cast<int>(std::lround(side)));
        int rx = static_cast<int>(std::lround(hsv_roi_center.x)) - s_px / 2;
        int ry = static_cast<int>(std::lround(hsv_roi_center.y)) - s_px / 2;
        rx = std::clamp(rx, 0, std::max(0, frame.cols - s_px));
        ry = std::clamp(ry, 0, std::max(0, frame.rows - s_px));
        hsv_roi = cv::Rect(rx, ry, s_px, s_px);
      }

      const auto th0 = dart_vision::Clock::now();
      output.lights = light_detector.detect(frame, hsv_roi);
      output.hsv_ms = std::chrono::duration<double, std::milli>(
        dart_vision::Clock::now() - th0).count();
      if (std::getenv("DART_HSV_DEBUG") != nullptr) {
        std::fprintf(stderr, "[hsvroi] roi=%dx%d@%d,%d side=%.1f miss=%d hsv=%.1fms\n",
          hsv_roi.width, hsv_roi.height, hsv_roi.x, hsv_roi.y,
          hsv_roi_side, hsv_miss_frames, output.hsv_ms);
      }

      if (auto primary = output.primary_light()) {
        hsv_roi_center = primary->center;
        hsv_roi_side = std::max(primary->bbox.width, primary->bbox.height);
        hsv_miss_frames = 0;
      } else if (hsv_roi_side > 0.0) {
        ++hsv_miss_frames;              // 丢灯 → 下一帧窗口放大，找不到就回全图
      }

      // 绿灯 YOLO 分支：事件驱动触发 + 动态 ROI，只负责判断「是不是灯」，
      // 灯心坐标仍由框内 HSV 质心精修给出（详见 green_light_yolo.hpp）。
      const auto hsv_primary = output.primary_light();
      const auto light_yolo_res = green_light_yolo.detect(frame, hsv_primary, frame_id);
      if (green_light_yolo.enabled()) {
        output.lights = green_light_yolo.fuse(frame, output.lights, light_yolo_res);
      }
      output.green_yolo_ran = light_yolo_res.ran;
      output.green_yolo_ms = light_yolo_res.infer_ms;
      output.green_yolo_roi = light_yolo_res.roi;

      const bool run_armor =
        armor_interval <= 1 || (frame_id % static_cast<uint64_t>(armor_interval) == 0U);
      if (run_armor) {
        const auto ta0 = dart_vision::Clock::now();
        last_armors = armor_detector.detect(frame);
        output.armor_ms = std::chrono::duration<double, std::milli>(
          dart_vision::Clock::now() - ta0).count();
        output.armors = last_armors;
      } else {
        // 间隔帧沿用上一轮推理结果，标记 held，避免框闪烁、ROI 门控抖断
        output.armors = last_armors;
        for (auto & armor : output.armors) armor.held = true;
      }

      // 绿引导灯联动 ROI：灯心左右各 1 个灯直径、向上 2 个灯直径；
      // 灯静止时 ROI 保持静止（死区 + 平滑），灯移动时跟随。
      // 装甲板推理仍走全图（裁剪会破坏数字识别），ROI 只做输出门控与可视化。
      // 装甲板停用时不计算也不画这个框，画面里只留绿灯本身。
      if (armor_detector.enabled()) {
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

      // 真实出帧率：按相机时间戳统计最近 1 秒收到的帧数。
      // 不用 1/loop_dt 的 EMA —— 装甲板降频后每帧耗时呈「轻/重」双峰，
      // EMA 会被短帧拉高（实测虚报 75 fps，实际只有 ~50 fps）。
      fps_window.push_back(ts);
      while (fps_window.size() > 2 &&
        std::chrono::duration<double>(ts - fps_window.front()).count() > 1.0) {
        fps_window.pop_front();
      }
      if (fps_window.size() >= 2) {
        const double span = std::chrono::duration<double>(ts - fps_window.front()).count();
        if (span > 1e-6) smoothed_fps = static_cast<double>(fps_window.size() - 1) / span;
      }
      output.fps = smoothed_fps;

      // 素材录制：每帧都喂给 recorder，由它自己决定是否开录
      // （auto_on_light 时看到绿灯自动开始、连续 10 秒没灯自动收尾、单段最长 5 分钟）
      const auto tr0 = dart_vision::Clock::now();
      recorder.on_frame(frame, output, camera->exposure_ms(), green_light_yolo.config().model_path);
      output.rec_ms = std::chrono::duration<double, std::milli>(
        dart_vision::Clock::now() - tr0).count();

      // 若手动开启了录屏，写入原始帧
      visualizer.write_record_frame(frame);

      // 屏幕可视化与按键控制
      // display_every_n > 1 时只在部分帧上真正绘制/送显，其余帧只泵一次窗口事件。
      // NoMachine 远程传输一帧 1080×810 要十几毫秒，跳帧能把这部分从处理循环里让出来。
      if (visualizer.show_window()) {
        const int display_every = std::max(1, visualizer.config().display_every_n);
        const bool display_due = (display_every <= 1) ||
          (frame_id % static_cast<uint64_t>(display_every) == 0U);
        int key = 0;
        if (display_due) {
          const auto td0 = dart_vision::Clock::now();
          cv::Mat canvas = visualizer.render(
            frame, output, yaw_solver.principal_point(), camera->exposure_ms(), camera->name());
          output.draw_ms = std::chrono::duration<double, std::milli>(
            dart_vision::Clock::now() - td0).count();
          const auto tsh0 = dart_vision::Clock::now();
          key = visualizer.show(canvas, light_detector.debug_mask());
          output.show_ms = std::chrono::duration<double, std::milli>(
            dart_vision::Clock::now() - tsh0).count();
        } else {
          key = visualizer.pump();
        }
        if (key == 'q' || key == 'Q' || key == 27) {
          break;
        } else if (key == 's' || key == 'S') {
          visualizer.save_snapshot(frame);
        } else if (key == 'r') {
          visualizer.toggle_recording(frame.size(), smoothed_fps);
        } else if (key == 'R') {
          recorder.toggle_session();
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

      // 终端实时打印：必须放在绘制/送显之后，否则 draw_ms / show_ms 这一帧还没算出来
      visualizer.print_terminal(output, camera->exposure_ms());
    }
  } catch (const std::exception & e) {
    std::cerr << "[Fatal] " << e.what() << std::endl;
    return 1;
  }

  std::cout << "=== Dart Vision exited cleanly ===" << std::endl;
  return 0;
}
