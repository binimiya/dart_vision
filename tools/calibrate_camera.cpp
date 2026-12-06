#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "dart_vision/camera_source.hpp"

namespace
{
void print_usage(const char * prog)
{
  std::cout
    << "棋盘格相机内参标定工具 (适配 50mm 长焦镜头 + 海康 MV-CS016-10UC)\n"
    << "用法:\n"
    << "  1) 实时采集棋盘格图片:\n"
    << "     " << prog << " --capture --camera-config config/camera.yaml --dir calib_imgs\n"
    << "     (按 Space / 's' 抓拍，按 'q' 结束采集)\n\n"
    << "  2) 对目录内图片执行内参标定:\n"
    << "     " << prog << " --calibrate --camera-config config/camera.yaml --dir calib_imgs\n";
}

int run_capture(const std::string & camera_yaml, const std::string & save_dir, cv::Size board_size)
{
  auto cam_cfg = dart_vision::load_camera_config(camera_yaml);
  auto camera = dart_vision::create_camera_source(cam_cfg);
  std::filesystem::create_directories(save_dir);

  std::cout << "[Capture] Board inner corners: " << board_size.width << "x" << board_size.height
            << "\n[Capture] Press Space/'s' to save when corners are detected, '+'/'-' for exposure, 'q' to finish."
            << std::endl;

  int saved_count = 0;
  cv::Mat frame;
  dart_vision::TimePoint ts{};

  while (true) {
    if (!camera->read(frame, ts, 1000) || frame.empty()) continue;

    cv::Mat gray, vis = frame.clone();
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    std::vector<cv::Point2f> corners;
    bool found = cv::findChessboardCorners(
      gray, board_size, corners,
      cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE | cv::CALIB_CB_FAST_CHECK);

    if (found) {
      cv::drawChessboardCorners(vis, board_size, corners, found);
    }

    std::string status = "Saved: " + std::to_string(saved_count)
                       + " | Corners: " + (found ? "FOUND" : "NONE")
                       + " | Exp: " + std::to_string(camera->exposure_ms()) + "ms";
    cv::putText(vis, status, cv::Point(16, 36), cv::FONT_HERSHEY_SIMPLEX, 0.85,
                found ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 140, 255), 2);

    cv::Mat disp;
    cv::resize(vis, disp, cv::Size(), 0.75, 0.75);
    cv::imshow("Calibration Capture", disp);

    int key = cv::waitKey(1);
    if (key == 'q' || key == 'Q' || key == 27) {
      break;
    } else if (key == ' ' || key == 's' || key == 'S') {
      std::string out_path = save_dir + "/calib_" + std::to_string(saved_count++) + ".png";
      cv::imwrite(out_path, frame);
      std::cout << "[Capture] Saved (" << saved_count << "): " << out_path
                << (found ? " [corners OK]" : " [WARNING: corners not found]") << std::endl;
    } else if (key == '+' || key == '=') {
      camera->adjust_exposure(+0.5);
    } else if (key == '-' || key == '_') {
      camera->adjust_exposure(-0.5);
    }
  }

  cv::destroyAllWindows();
  return 0;
}

int run_calibrate(const std::string & img_dir, cv::Size board_size, double square_size_mm)
{
  std::vector<std::string> files;
  for (const auto & entry : std::filesystem::directory_iterator(img_dir)) {
    if (!entry.is_regular_file()) continue;
    auto ext = entry.path().extension().string();
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp") {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());

  if (files.size() < 8) {
    std::cerr << "[Calibrate] Need at least 8 images in " << img_dir << ", found " << files.size() << std::endl;
    return 1;
  }

  std::vector<cv::Point3f> obj_template;
  for (int r = 0; r < board_size.height; ++r) {
    for (int c = 0; c < board_size.width; ++c) {
      obj_template.emplace_back(
        static_cast<float>(c * square_size_mm),
        static_cast<float>(r * square_size_mm),
        0.0f);
    }
  }

  std::vector<std::vector<cv::Point3f>> obj_points;
  std::vector<std::vector<cv::Point2f>> img_points;
  cv::Size image_size;

  for (const auto & path : files) {
    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    if (img.empty()) continue;
    image_size = img.size();

    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

    std::vector<cv::Point2f> corners;
    bool found = cv::findChessboardCorners(
      gray, board_size, corners,
      cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);

    if (!found) {
      std::cout << "  [SKIP] No corners: " << path << std::endl;
      continue;
    }

    cv::cornerSubPix(
      gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
      cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 40, 1e-4));

    obj_points.push_back(obj_template);
    img_points.push_back(corners);
    std::cout << "  [OK]   " << path << std::endl;
  }

  if (img_points.size() < 8) {
    std::cerr << "[Calibrate] Valid chessboard images < 8 (" << img_points.size() << ")." << std::endl;
    return 1;
  }

  cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat D = cv::Mat::zeros(1, 5, CV_64F);
  std::vector<cv::Mat> rvecs, tvecs;

  double rms = cv::calibrateCamera(obj_points, img_points, image_size, K, D, rvecs, tvecs);

  std::cout << "\n================ 标定结果（直接复制回填 config/camera.yaml） ================\n";
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "# 有效图片数: " << img_points.size() << ", 分辨率: " << image_size.width << "x" << image_size.height
            << ", 重投影误差 RMS: " << rms << " px\n";

  std::cout << "camera_matrix: [";
  for (int i = 0; i < 9; ++i) {
    std::cout << K.at<double>(i / 3, i % 3) << (i < 8 ? ", " : "");
  }
  std::cout << "]\n";

  std::cout << "distort_coeffs: [";
  for (int i = 0; i < D.cols; ++i) {
    std::cout << D.at<double>(0, i) << (i + 1 < D.cols ? ", " : "");
  }
  std::cout << "]\n";
  std::cout << "=============================================================================\n";

  return 0;
}
}  // namespace

int main(int argc, char ** argv)
{
  bool do_capture = false;
  bool do_calibrate = false;
  std::string camera_yaml = "config/camera.yaml";
  std::string dir = "calib_imgs";

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--capture") {
      do_capture = true;
    } else if (arg == "--calibrate") {
      do_calibrate = true;
    } else if (arg == "--camera-config" && i + 1 < argc) {
      camera_yaml = argv[++i];
    } else if (arg == "--dir" && i + 1 < argc) {
      dir = argv[++i];
    } else if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }
  }

  if (!do_capture && !do_calibrate) {
    print_usage(argv[0]);
    return 1;
  }

  YAML::Node root = YAML::LoadFile(camera_yaml);
  int cols = 9;
  int rows = 6;
  double square_mm = 30.0;
  if (root["calibration"]) {
    auto c = root["calibration"];
    if (c["pattern_cols"]) cols = c["pattern_cols"].as<int>();
    if (c["pattern_rows"]) rows = c["pattern_rows"].as<int>();
    if (c["square_size_mm"]) square_mm = c["square_size_mm"].as<double>();
  }

  try {
    if (do_capture) {
      return run_capture(camera_yaml, dir, cv::Size(cols, rows));
    }
    return run_calibrate(dir, cv::Size(cols, rows), square_mm);
  } catch (const std::exception & e) {
    std::cerr << "[Error] " << e.what() << std::endl;
    return 1;
  }
}
