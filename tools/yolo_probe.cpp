#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "dart_vision/yolo_engine.hpp"

namespace
{

using dart_vision::RawDetection;
using dart_vision::YoloEngine;
using dart_vision::YoloEngineConfig;

YoloEngineConfig make_config(
  const std::string & model, const std::string & device, int threads, bool bind,
  const std::string & letterbox, int pad, float conf, const std::string & nms, float nms_threshold,
  const cv::Rect & roi)
{
  YoloEngineConfig cfg;
  cfg.model_path = model;
  cfg.device = device;
  cfg.infer_threads = threads;
  cfg.bind_big_cores = bind;
  cfg.letterbox = letterbox;
  cfg.pad_value = pad;
  cfg.min_confidence = conf;
  cfg.nms = nms;
  cfg.nms_threshold = nms_threshold;
  if (roi.width > 0 && roi.height > 0) {
    cfg.roi_enabled = true;
    cfg.roi_x = roi.x;
    cfg.roi_y = roi.y;
    cfg.roi_width = roi.width;
    cfg.roi_height = roi.height;
  }
  return cfg;
}

bool parse_roi(const std::string & text, cv::Rect & roi)
{
  std::string norm = text;
  std::replace(norm.begin(), norm.end(), ',', ' ');
  std::istringstream iss(norm);
  int x = 0, y = 0, w = 0, h = 0;
  if (!(iss >> x >> y >> w >> h)) return false;
  if (w <= 0 || h <= 0) return false;
  roi = cv::Rect(x, y, w, h);
  return true;
}

void print_info(const YoloEngine & engine)
{
  const auto & info = engine.info();
  std::cout << "[Probe] model=" << info.path << "\n"
            << "[Probe] device=" << info.device
            << " input=" << info.input_w << "x" << info.input_h
            << " labels=" << info.num_classes
            << " layout=" << info.output_layout
            << " dets=" << info.num_detections
            << " cols=" << info.num_columns
            << " end2end=" << (info.end2end ? "yes" : "no") << "\n"
            << "[Probe] letterbox=" << info.letterbox
            << " pad=" << info.pad_value
            << " resize_type=" << info.resize_type << "\n"
            << "[Probe] labels:";
  for (const auto & label : info.labels) std::cout << " " << label;
  std::cout << std::endl;
}

std::string class_name(const RawDetection & det, const std::vector<std::string> & labels)
{
  if (det.class_id >= 0 && det.class_id < static_cast<int>(labels.size())) {
    return labels[det.class_id];
  }
  return "class_" + std::to_string(det.class_id);
}

cv::Point2f mean_keypoint(const RawDetection & det)
{
  cv::Point2f center(0.0f, 0.0f);
  for (const auto & p : det.keypoints) center += p;
  return 0.25f * center;
}

std::string format_det(
  const RawDetection & det, const std::vector<std::string> & labels, bool verbose)
{
  std::ostringstream oss;
  oss << class_name(det, labels) << " " << std::fixed << std::setprecision(3) << det.score;
  if (verbose) {
    const cv::Point2f c = mean_keypoint(det);
    oss << " box=(" << std::setprecision(1) << det.box.x << "," << det.box.y << ","
        << det.box.width << "," << det.box.height << ")"
        << " kp_mean=(" << c.x << "," << c.y << ") kpts=[";
    for (int i = 0; i < 4; ++i) {
      if (i) oss << " ";
      oss << "(" << det.keypoints[i].x << "," << det.keypoints[i].y << ")";
    }
    oss << "]";
    if (det.has_visibility) {
      oss << " vis=[";
      for (int i = 0; i < 4; ++i) {
        if (i) oss << " ";
        oss << std::setprecision(2) << det.visibility[i];
      }
      oss << "]";
    }
  }
  return oss.str();
}

cv::Scalar class_color(const std::string & name)
{
  if (name.rfind("red", 0) == 0) return cv::Scalar(0, 0, 255);
  if (name.rfind("blue", 0) == 0) return cv::Scalar(255, 0, 0);
  return cv::Scalar(0, 200, 0);
}

cv::Mat draw(
  const cv::Mat & src, const std::vector<RawDetection> & dets,
  const std::vector<std::string> & labels, const std::string & title, int topk)
{
  cv::Mat canvas = src.clone();
  const int draw_count = std::min<int>(topk, static_cast<int>(dets.size()));
  for (int i = 0; i < draw_count; ++i) {
    const auto & det = dets[i];
    const cv::Scalar color = class_color(class_name(det, labels));
    cv::rectangle(canvas, det.box, color, 2);
    for (const auto & kp : det.keypoints) {
      cv::circle(canvas, kp, 3, cv::Scalar(0, 255, 255), cv::FILLED);
    }
    const std::string text = class_name(det, labels) + " " +
                             cv::format("%.2f", det.score);
    const int ty = std::max(16, static_cast<int>(det.box.y) - 6);
    cv::putText(
      canvas, text, cv::Point(static_cast<int>(det.box.x), ty),
      cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv::LINE_AA);
  }
  cv::putText(
    canvas, title, cv::Point(16, 28), cv::FONT_HERSHEY_SIMPLEX, 0.8,
    cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  return canvas;
}

std::string join_suffix(const std::string & base, const std::string & suffix, const std::string & ext)
{
  if (base.empty()) return {};
  const auto dot = base.find_last_of('.');
  const auto slash = base.find_last_of("/\\");
  const bool has_ext =
    dot != std::string::npos && (slash == std::string::npos || dot > slash);
  if (has_ext) {
    return base.substr(0, dot) + suffix + base.substr(dot);
  }
  return base + suffix + ext;
}

void run_bench(YoloEngine & engine, const cv::Mat & frame, int iterations, const std::string & tag)
{
  if (iterations <= 0 || frame.empty()) return;
  for (int i = 0; i < 3; ++i) engine.infer(frame);

  double total_ms = 0.0;
  double min_ms = 1e30;
  double max_ms = 0.0;
  for (int i = 0; i < iterations; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    engine.infer(frame);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    total_ms += ms;
    min_ms = std::min(min_ms, ms);
    max_ms = std::max(max_ms, ms);
  }
  std::cout << "[Bench " << tag << "] avg=" << std::fixed << std::setprecision(2)
            << total_ms / iterations << " ms"
            << " min=" << min_ms << " ms"
            << " max=" << max_ms << " ms"
            << " (" << iterations << " runs, " << frame.cols << "x" << frame.rows << ")" << std::endl;
}

}  // namespace

int main(int argc, char ** argv)
{
  cv::CommandLineParser cli(
    argc, argv,
    "{help h usage ? | | 输出帮助}"
    "{model m | assets/yolo26.xml | 模型路径}"
    "{source s | | 图片或视频路径（留空只打印模型信息）}"
    "{device d | CPU | CPU|GPU|AUTO}"
    "{threads t | 4 | CPU 推理线程数}"
    "{no_bind | | 关闭 Intel P-Core 绑定，用于对比线程调优效果}"
    "{roi | | 静态 ROI：x,y,w,h（如 650,450,500,350）}"
    "{letterbox l | center | center|top_left}"
    "{pad p | -1 | letterbox 填充值，-1=读取模型元数据}"
    "{conf c | 0.45 | 最低置信度}"
    "{nms n | auto | auto|none|classwise}"
    "{nms_thr | 0.45 | NMS IoU 阈值}"
    "{topk k | 10 | 每帧最多打印/绘制多少个}"
    "{max_frames f | 60 | 视频最多处理帧数，0=全部}"
    "{bench b | 0 | 基准推理次数，0=不跑}"
    "{out o | | 标注结果输出路径（图片/视频）}"
    "{compare | | 同时对比 center 与 top_left 两种 letterbox}");

  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }

  const std::string model = cli.get<std::string>("model");
  const std::string source = cli.get<std::string>("source");
  const std::string device = cli.get<std::string>("device");
  const int threads = cli.get<int>("threads");
  const bool bind = !cli.has("no_bind");
  const std::string roi_text = cli.get<std::string>("roi");
  cv::Rect roi;
  if (!roi_text.empty() && !parse_roi(roi_text, roi)) {
    std::cerr << "[Probe] Invalid --roi, expected x,y,w,h (positive w/h)." << std::endl;
    return 1;
  }
  const std::string letterbox = cli.get<std::string>("letterbox");
  const int pad = cli.get<int>("pad");
  const float conf = static_cast<float>(cli.get<double>("conf"));
  const std::string nms = cli.get<std::string>("nms");
  const float nms_threshold = static_cast<float>(cli.get<double>("nms_thr"));
  const int topk = std::max(1, cli.get<int>("topk"));
  const int max_frames = std::max(0, cli.get<int>("max_frames"));
  const int bench = std::max(0, cli.get<int>("bench"));
  const std::string out = cli.get<std::string>("out");
  const bool compare = cli.has("compare");

  YoloEngine engine_center(make_config(
    model, device, threads, bind, compare ? "center" : letterbox, pad, conf, nms, nms_threshold, roi));
  if (!engine_center.ready()) {
    std::cerr << "[Probe] Failed to load model: " << model << std::endl;
    return 1;
  }
  print_info(engine_center);

  std::unique_ptr<YoloEngine> engine_top_left;
  if (compare) {
    engine_top_left = std::make_unique<YoloEngine>(make_config(
      model, device, threads, bind, "top_left", pad, conf, nms, nms_threshold, roi));
    if (!engine_top_left->ready()) {
      std::cerr << "[Probe] Failed to load top_left engine." << std::endl;
      return 1;
    }
    print_info(*engine_top_left);
  }

  cv::Mat image;
  cv::VideoCapture cap;
  bool is_video = false;

  if (source.empty()) {
    image = cv::Mat(1080, 1440, CV_8UC3, cv::Scalar(40, 40, 40));
  } else {
    image = cv::imread(source, cv::IMREAD_COLOR);
    if (image.empty()) {
      cap.open(source);
      if (!cap.isOpened()) {
        std::cerr << "[Probe] Cannot open source: " << source << std::endl;
        return 1;
      }
      is_video = true;
    }
  }

  if (bench > 0) {
    if (!image.empty()) {
      run_bench(engine_center, image, bench, engine_center.info().letterbox);
      if (engine_top_left) run_bench(*engine_top_left, image, bench, "top_left");
    } else if (is_video) {
      cv::Mat first;
      cap >> first;
      if (!first.empty()) {
        run_bench(engine_center, first, bench, engine_center.info().letterbox);
        if (engine_top_left) run_bench(*engine_top_left, first, bench, "top_left");
      }
      cap.release();
      cap.open(source);
    }
  }

  if (source.empty() || (image.empty() && !is_video)) {
    return 0;
  }

  cv::VideoWriter writer_center;
  cv::VideoWriter writer_top_left;
  if (!out.empty() && is_video) {
    const double fps = cap.get(cv::CAP_PROP_FPS) > 1.0 ? cap.get(cv::CAP_PROP_FPS) : 30.0;
    const cv::Size size = image.empty() ? cv::Size(
      static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)),
      static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT))) : image.size();
    const std::string path = join_suffix(out, "_" + engine_center.info().letterbox, ".mp4");
    writer_center.open(path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, size);
    if (engine_top_left) {
      const std::string path2 = join_suffix(out, "_top_left", ".mp4");
      writer_top_left.open(path2, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, size);
    }
  }

  int frame_index = 0;
  int processed = 0;
  while (true) {
    cv::Mat frame;
    if (is_video) {
      if (max_frames > 0 && processed >= max_frames) break;
      cap >> frame;
      if (frame.empty()) break;
    } else {
      if (processed > 0) break;
      frame = image;
    }
    ++processed;

    if (compare) {
      const auto dets_center = engine_center.infer(frame);
      const auto dets_top = engine_top_left->infer(frame);

      const std::string center_top = dets_center.empty()
                                       ? "none"
                                       : format_det(dets_center.front(), engine_center.info().labels, false);
      const std::string top_top = dets_top.empty()
                                    ? "none"
                                    : format_det(dets_top.front(), engine_top_left->info().labels, false);
      std::cout << "[frame " << frame_index << "]"
                << " center(" << dets_center.size() << "): " << center_top
                << " | top_left(" << dets_top.size() << "): " << top_top << std::endl;

      if (!out.empty()) {
        const cv::Mat canvas_center = draw(
          frame, dets_center, engine_center.info().labels,
          "letterbox=center " + std::to_string(frame_index), topk);
        const cv::Mat canvas_top = draw(
          frame, dets_top, engine_top_left->info().labels,
          "letterbox=top_left " + std::to_string(frame_index), topk);
        if (is_video) {
          if (writer_center.isOpened()) writer_center.write(canvas_center);
          if (writer_top_left.isOpened()) writer_top_left.write(canvas_top);
        } else {
          cv::imwrite(join_suffix(out, "_center", ".jpg"), canvas_center);
          cv::imwrite(join_suffix(out, "_top_left", ".jpg"), canvas_top);
        }
      }
    } else {
      const auto dets = engine_center.infer(frame);
      std::cout << "[frame " << frame_index << "] dets=" << dets.size() << std::endl;
      const int print_count = std::min<int>(topk, static_cast<int>(dets.size()));
      for (int i = 0; i < print_count; ++i) {
        std::cout << "  #" << i << " " << format_det(dets[i], engine_center.info().labels, true)
                  << std::endl;
      }

      if (!out.empty()) {
        const std::string mode = engine_center.info().letterbox;
        const cv::Mat canvas = draw(
          frame, dets, engine_center.info().labels,
          "letterbox=" + mode + " " + std::to_string(frame_index), topk);
        if (is_video) {
          if (writer_center.isOpened()) writer_center.write(canvas);
        } else {
          cv::imwrite(join_suffix(out, "_" + mode, ".jpg"), canvas);
        }
      }
    }

    ++frame_index;
  }

  if (writer_center.isOpened()) writer_center.release();
  if (writer_top_left.isOpened()) writer_top_left.release();

  std::cout << "[Probe] processed " << processed << " frame(s)." << std::endl;
  return 0;
}