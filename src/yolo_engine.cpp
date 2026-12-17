#include "dart_vision/yolo_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

#include <opencv2/imgproc.hpp>

#ifdef DART_HAS_OPENVINO
#include <openvino/openvino.hpp>
#endif

namespace dart_vision
{

namespace
{

#ifdef __linux__
std::vector<int> detect_big_cores()
{
  std::vector<int> big_cores;
  const unsigned int cpu_count = std::thread::hardware_concurrency();
  bool has_core_type = false;

  for (unsigned int cpu = 0; cpu < cpu_count; ++cpu) {
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_type");
    int core_type = -1;
    if (f.good() && (f >> core_type)) {
      has_core_type = true;
      if (core_type != 0) big_cores.push_back(static_cast<int>(cpu));
    }
  }

  if (!has_core_type) {
    long max_freq = -1;
    std::vector<long> freqs(cpu_count, -1);
    for (unsigned int cpu = 0; cpu < cpu_count; ++cpu) {
      std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq");
      long freq = -1;
      if (f.good() && (f >> freq)) {
        freqs[cpu] = freq;
        max_freq = std::max(max_freq, freq);
      }
    }
    if (max_freq > 0) {
      for (unsigned int cpu = 0; cpu < cpu_count; ++cpu) {
        if (freqs[cpu] == max_freq) big_cores.push_back(static_cast<int>(cpu));
      }
    }
  }

  return big_cores;
}

void bind_to_cores(const std::vector<int> & cores)
{
  if (cores.empty()) return;
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  for (int cpu : cores) CPU_SET(cpu, &cpuset);
  sched_setaffinity(0, sizeof(cpuset), &cpuset);
}
#endif

std::string to_upper(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::toupper(c));
  });
  return s;
}

float iou(const cv::Rect2f & a, const cv::Rect2f & b)
{
  const float x1 = std::max(a.x, b.x);
  const float y1 = std::max(a.y, b.y);
  const float x2 = std::min(a.x + a.width, b.x + b.width);
  const float y2 = std::min(a.y + a.height, b.y + b.height);
  const float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
  const float uni = a.width * a.height + b.width * b.height - inter;
  return (uni > 1e-6f) ? (inter / uni) : 0.0f;
}

void nms_inplace(std::vector<RawDetection> & dets, float iou_threshold)
{
  std::sort(dets.begin(), dets.end(), [](const RawDetection & a, const RawDetection & b) {
    return a.score > b.score;
  });

  std::vector<RawDetection> kept;
  kept.reserve(dets.size());
  for (const auto & det : dets) {
    bool suppressed = false;
    for (const auto & keep : kept) {
      if (keep.class_id == det.class_id && iou(keep.box, det.box) > iou_threshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) kept.push_back(det);
  }
  dets.swap(kept);
}

#ifdef DART_HAS_OPENVINO
std::string any_to_string(const ov::Any & value)
{
  if (value.is<std::string>()) return value.as<std::string>();
  try {
    return value.as<std::string>();
  } catch (...) {
  }
  if (value.is<int64_t>()) return std::to_string(value.as<int64_t>());
  if (value.is<int>()) return std::to_string(value.as<int>());
  if (value.is<float>()) return std::to_string(value.as<float>());
  return {};
}

bool find_rt_value(const ov::AnyMap & map, const std::string & key, std::string & out)
{
  auto it = map.find(key);
  if (it != map.end()) {
    const std::string value = any_to_string(it->second);
    if (!value.empty()) {
      out = value;
      return true;
    }
  }

  for (const auto & kv : map) {
    if (kv.second.is<ov::AnyMap>()) {
      const ov::AnyMap child = kv.second.as<ov::AnyMap>();
      if (find_rt_value(child, key, out)) return true;
    }
  }
  return false;
}

bool read_model_info_string(const ov::Model & model, const std::string & key, std::string & out)
{
  try {
    if (model.has_rt_info("model_info", key)) {
      out = model.get_rt_info<std::string>("model_info", key);
      return !out.empty();
    }
  } catch (...) {
  }
  return false;
}

// 旧版 OpenVINO 运行时可能不暴露嵌套 rt_info，直接读 Ultralytics 导出的 IR 文本兜底
struct XmlModelMeta
{
  std::string labels;
  std::string pad_value;
  std::string resize_type;
};

XmlModelMeta read_xml_model_meta(const std::string & path)
{
  XmlModelMeta meta;
  if (path.size() < 4 || path.compare(path.size() - 4, 4, ".xml") != 0) return meta;

  std::ifstream file(path);
  if (!file.good()) return meta;

  std::stringstream buffer;
  buffer << file.rdbuf();
  const std::string text = buffer.str();

  const auto start = text.find("<model_info>");
  if (start == std::string::npos) return meta;
  const auto end = text.find("</model_info>", start);
  if (end == std::string::npos) return meta;

  const std::string block = text.substr(start, end - start);
  auto attr = [&](const std::string & key) -> std::string {
    const std::string needle = key + " value=\"";
    const auto pos = block.find(needle);
    if (pos == std::string::npos) return {};
    const auto value_start = pos + needle.size();
    const auto value_end = block.find('"', value_start);
    if (value_end == std::string::npos) return {};
    return block.substr(value_start, value_end - value_start);
  };

  meta.labels = attr("labels");
  meta.pad_value = attr("pad_value");
  meta.resize_type = attr("resize_type");
  return meta;
}

std::vector<std::string> split_labels(const std::string & text)
{
  std::string normalized = text;
  std::replace(normalized.begin(), normalized.end(), ',', ' ');
  std::istringstream iss(normalized);
  std::vector<std::string> labels;
  std::string token;
  while (iss >> token) labels.push_back(token);
  return labels;
}

bool is_raw_layout(int cols, int num_classes)
{
  // 带关键点的装甲板模型（4/5 + nc + 8/12）
  if (cols == 4 + num_classes + 8 || cols == 4 + num_classes + 12 ||
      cols == 5 + num_classes + 8 || cols == 5 + num_classes + 12) {
    return true;
  }
  // 纯检测模型（如绿灯 [1,5,42525]：4 box + 1 class，无关键点）
  return cols == 4 + num_classes || cols == 5 + num_classes;
}

// 纯检测模型没有关键点：用框的四角占位，保证下游访问 keypoints 时不会读到垃圾值
void fill_box_corner_keypoints(RawDetection & det)
{
  det.keypoints[0] = cv::Point2f(det.box.x, det.box.y);
  det.keypoints[1] = cv::Point2f(det.box.x + det.box.width, det.box.y);
  det.keypoints[2] = cv::Point2f(det.box.x + det.box.width, det.box.y + det.box.height);
  det.keypoints[3] = cv::Point2f(det.box.x, det.box.y + det.box.height);
  det.visibility = {{1.0f, 1.0f, 1.0f, 1.0f}};
}

cv::Rect resolve_roi(const cv::Size & size, const YoloEngineConfig & cfg)
{
  if (!cfg.roi_enabled || size.width <= 0 || size.height <= 0) return {};

  const int x = std::clamp(cfg.roi_x, 0, size.width - 1);
  const int y = std::clamp(cfg.roi_y, 0, size.height - 1);
  int w = cfg.roi_width < 0 ? size.width - x : cfg.roi_width;
  int h = cfg.roi_height < 0 ? size.height - y : cfg.roi_height;
  w = std::min(w, size.width - x);
  h = std::min(h, size.height - y);
  if (w <= 0 || h <= 0) return {};
  return {x, y, w, h};
}

cv::Rect clamp_roi(const cv::Size & size, const cv::Rect & rect)
{
  if (size.width <= 0 || size.height <= 0) return {};
  if (rect.width <= 0 || rect.height <= 0) return {};
  const int x = std::clamp(rect.x, 0, size.width - 1);
  const int y = std::clamp(rect.y, 0, size.height - 1);
  const int w = std::min(rect.width, size.width - x);
  const int h = std::min(rect.height, size.height - y);
  if (w <= 0 || h <= 0) return {};
  return {x, y, w, h};
}
#endif

}  // namespace

struct YoloEngine::Impl
{
  YoloEngineConfig cfg;
  YoloModelInfo info;
  bool ready = false;
  cv::Rect last_roi;

#ifdef DART_HAS_OPENVINO
  ov::Core core;
  ov::CompiledModel compiled_model;
  ov::InferRequest infer_request;
  cv::Mat input_canvas;
  ov::Tensor input_tensor;

  bool channels_first = false;
  bool has_objectness = false;
  bool has_visibility = false;
  int kpt_stride = 2;
#endif
};

YoloEngine::YoloEngine(const YoloEngineConfig & cfg)
: impl_(std::make_unique<Impl>())
{
  impl_->cfg = cfg;
  impl_->info.path = cfg.model_path;
  impl_->info.device = to_upper(cfg.device);
  impl_->info.letterbox = cfg.letterbox;

#ifdef DART_HAS_OPENVINO
  try {
    int threads = cfg.infer_threads;
#ifdef __linux__
    if (cfg.bind_big_cores && impl_->info.device == "CPU") {
      const auto big_cores = detect_big_cores();
      if (!big_cores.empty()) {
        bind_to_cores(big_cores);
        if (threads <= 0) {
          threads = std::min(4, static_cast<int>(big_cores.size()));
        }
        std::cout << "[YoloEngine] Bound to " << big_cores.size() << " Intel P-cores." << std::endl;
      }
    }
#endif
    if (threads <= 0) threads = 4;

    auto model = impl_->core.read_model(cfg.model_path);

    // 读取模型导出时写入的元数据（Ultralytics/OpenVINO 会保存 labels / pad_value）
    const auto & model_rt = model->get_rt_info();
    const ov::AnyMap rt_info(model_rt.begin(), model_rt.end());
    const XmlModelMeta xml_meta = read_xml_model_meta(cfg.model_path);

    std::string labels_str;
    if (!read_model_info_string(*model, "labels", labels_str)) {
      find_rt_value(rt_info, "labels", labels_str);
    }
    if (labels_str.empty()) labels_str = xml_meta.labels;
    impl_->info.labels = split_labels(labels_str);
    if (impl_->info.labels.empty()) {
      throw std::runtime_error(
        "model has no labels metadata; cannot map class ids to armor colors/names");
    }
    impl_->info.num_classes = static_cast<int>(impl_->info.labels.size());

    int pad_value = cfg.pad_value;
    if (pad_value < 0) {
      std::string pad_str;
      if (!read_model_info_string(*model, "pad_value", pad_str)) {
        find_rt_value(rt_info, "pad_value", pad_str);
      }
      if (pad_str.empty()) pad_str = xml_meta.pad_value;
      if (!pad_str.empty()) {
        try {
          pad_value = std::stoi(pad_str);
        } catch (...) {
          pad_value = -1;
        }
      }
    }
    impl_->info.pad_value = std::clamp(pad_value < 0 ? 114 : pad_value, 0, 255);
    if (!read_model_info_string(*model, "resize_type", impl_->info.resize_type)) {
      find_rt_value(rt_info, "resize_type", impl_->info.resize_type);
    }
    if (impl_->info.resize_type.empty()) impl_->info.resize_type = xml_meta.resize_type;

    // 输入必须是静态 NCHW 三通道
    const auto input_pshape = model->input().get_partial_shape();
    if (input_pshape.is_dynamic() || input_pshape.rank().get_length() != 4) {
      throw std::runtime_error("model input must be a static 4-D NCHW tensor");
    }
    const auto input_shape = input_pshape.to_shape();
    if (input_shape[1] != 3) {
      throw std::runtime_error("model input channel must be 3 (NCHW)");
    }
    impl_->info.input_h = static_cast<int>(input_shape[2]);
    impl_->info.input_w = static_cast<int>(input_shape[3]);

    ov::preprocess::PrePostProcessor ppp(model);
    auto & input = ppp.input();
    const ov::PartialShape tensor_shape{
      1, impl_->info.input_h, impl_->info.input_w, 3};
    input.tensor()
      .set_element_type(ov::element::u8)
      .set_shape(tensor_shape)
      .set_layout("NHWC")
      .set_color_format(ov::preprocess::ColorFormat::BGR);
    input.model().set_layout("NCHW");
    input.preprocess()
      .convert_color(ov::preprocess::ColorFormat::RGB)
      .convert_element_type(ov::element::f32)
      .scale(255.0f);
    model = ppp.build();

    auto compile_cpu = [&]() {
      impl_->compiled_model = impl_->core.compile_model(
        model, "CPU",
        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
        ov::streams::num(1),
        ov::hint::num_requests(1),
        ov::inference_num_threads(threads));
    };
    if (impl_->info.device == "CPU") {
      compile_cpu();
    } else {
      try {
        impl_->compiled_model = impl_->core.compile_model(
          model, impl_->info.device,
          ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
      } catch (const std::exception & e) {
        std::cerr << "[YoloEngine] " << impl_->info.device
                  << " is unavailable (" << e.what() << "), falling back to CPU." << std::endl;
        impl_->info.device = "CPU";
        compile_cpu();
      }
    }

    // 识别端到端 [1,N,18/14] 与原始 [1,N,C]/[1,C,N] 两种布局
    if (model->outputs().size() != 1) {
      throw std::runtime_error("model must have exactly one output tensor");
    }
    const auto output_pshape = model->output().get_partial_shape();
    if (output_pshape.is_dynamic() || output_pshape.rank().get_length() != 3) {
      throw std::runtime_error("model output must be a static 3-D tensor");
    }
    const auto output_shape = output_pshape.to_shape();
    const int d1 = static_cast<int>(output_shape[1]);
    const int d2 = static_cast<int>(output_shape[2]);
    const int nc = impl_->info.num_classes;

    const bool d2_end2end = (d2 == 14 || d2 == 18);
    const bool d1_end2end = (d1 == 14 || d1 == 18);

    int anchors = 0;
    int columns = 0;
    if (d2_end2end && d1 > 50) {
      impl_->info.end2end = true;
      impl_->info.output_layout = "end2end";
      anchors = d1;
      columns = d2;
      impl_->channels_first = false;
      impl_->kpt_stride = (columns == 18) ? 3 : 2;
      impl_->has_visibility = (impl_->kpt_stride == 3);
    } else if (d1_end2end && d2 > 50) {
      impl_->info.end2end = true;
      impl_->info.output_layout = "end2end";
      anchors = d2;
      columns = d1;
      impl_->channels_first = true;
      impl_->kpt_stride = (columns == 18) ? 3 : 2;
      impl_->has_visibility = (impl_->kpt_stride == 3);
    } else if (is_raw_layout(d2, nc)) {
      impl_->info.end2end = false;
      impl_->info.output_layout = "raw_rows";
      impl_->channels_first = false;
      anchors = d1;
      columns = d2;
    } else if (is_raw_layout(d1, nc)) {
      impl_->info.end2end = false;
      impl_->info.output_layout = "raw_channels";
      impl_->channels_first = true;
      anchors = d2;
      columns = d1;
    } else {
      std::ostringstream oss;
      oss << "unsupported YOLO output layout [" << d1 << "," << d2
          << "] for " << nc << " classes";
      throw std::runtime_error(oss.str());
    }

    if (!impl_->info.end2end) {
      int kpt_fields = columns - 4 - nc;
      impl_->has_objectness = false;
      if (kpt_fields != 8 && kpt_fields != 12 && kpt_fields != 0) {
        kpt_fields = columns - 5 - nc;
        impl_->has_objectness = true;
      }
      // 纯检测模型（绿灯）没有关键点：kpt_fields == 0，按无关键点解码
      if (kpt_fields != 8 && kpt_fields != 12 && kpt_fields != 0) {
        throw std::runtime_error("raw YOLO output has unsupported keypoint field count");
      }
      impl_->kpt_stride = (kpt_fields == 12) ? 3 : (kpt_fields == 8 ? 2 : 0);
      impl_->has_visibility = (impl_->kpt_stride == 3);
    }

    impl_->info.num_detections = anchors;
    impl_->info.num_columns = columns;

    impl_->input_canvas = cv::Mat(
      impl_->info.input_h, impl_->info.input_w, CV_8UC3,
      cv::Scalar(impl_->info.pad_value, impl_->info.pad_value, impl_->info.pad_value));
    impl_->input_tensor = ov::Tensor(
      ov::element::u8,
      {1, static_cast<size_t>(impl_->info.input_h),
       static_cast<size_t>(impl_->info.input_w), 3},
      impl_->input_canvas.data);
    impl_->infer_request = impl_->compiled_model.create_infer_request();
    impl_->infer_request.set_input_tensor(impl_->input_tensor);

    impl_->ready = true;

    std::cout << "[YoloEngine] model=" << cfg.model_path
              << " device=" << impl_->info.device
              << " threads=" << threads << "\n"
              << "[YoloEngine] input=" << impl_->info.input_w << "x" << impl_->info.input_h
              << " labels=" << impl_->info.num_classes
              << " layout=" << impl_->info.output_layout
              << " dets=" << impl_->info.num_detections
              << " cols=" << impl_->info.num_columns
              << " letterbox=" << impl_->info.letterbox
              << " pad=" << impl_->info.pad_value << std::endl;
    if (cfg.roi_enabled) {
      std::cout << "[YoloEngine] roi=" << cfg.roi_x << "," << cfg.roi_y
                << " size=" << (cfg.roi_width < 0 ? "full" : std::to_string(cfg.roi_width))
                << "x" << (cfg.roi_height < 0 ? "full" : std::to_string(cfg.roi_height))
                << std::endl;
    }
  } catch (const std::exception & e) {
    std::cerr << "[YoloEngine] Failed to initialize model " << cfg.model_path
              << ": " << e.what() << std::endl;
    impl_->ready = false;
  }
#else
  std::cerr << "[YoloEngine] Built without OpenVINO! Inference is disabled." << std::endl;
#endif
}

YoloEngine::~YoloEngine() = default;

bool YoloEngine::ready() const { return impl_ && impl_->ready; }

const YoloModelInfo & YoloEngine::info() const { return impl_->info; }

cv::Rect YoloEngine::last_roi() const { return impl_ ? impl_->last_roi : cv::Rect{}; }

std::vector<RawDetection> YoloEngine::infer(const cv::Mat & bgr_img)
{
#ifdef DART_HAS_OPENVINO
  if (bgr_img.empty()) return {};
  return infer(bgr_img, resolve_roi(bgr_img.size(), impl_->cfg));
#else
  (void)bgr_img;
  return {};
#endif
}

std::vector<RawDetection> YoloEngine::infer(const cv::Mat & bgr_img, const cv::Rect & requested_roi)
{
  std::vector<RawDetection> results;
  if (!ready() || bgr_img.empty()) return results;

#ifdef DART_HAS_OPENVINO
  Impl & s = *impl_;
  const cv::Rect roi = clamp_roi(bgr_img.size(), requested_roi);
  s.last_roi = roi;
  cv::Mat view = bgr_img;
  if (roi.width > 0 && roi.height > 0) view = bgr_img(roi);

  const int in_w = s.info.input_w;
  const int in_h = s.info.input_h;
  const int src_w = view.cols;
  const int src_h = view.rows;

  const float scale = std::min(
    static_cast<float>(in_w) / static_cast<float>(src_w),
    static_cast<float>(in_h) / static_cast<float>(src_h));
  const int new_w = std::max(1, static_cast<int>(std::round(src_w * scale)));
  const int new_h = std::max(1, static_cast<int>(std::round(src_h * scale)));

  int pad_x = 0;
  int pad_y = 0;
  if (s.cfg.letterbox != "top_left") {
    pad_x = static_cast<int>(std::round((in_w - new_w) * 0.5f));
    pad_y = static_cast<int>(std::round((in_h - new_h) * 0.5f));
  }

  s.input_canvas.setTo(
    cv::Scalar(s.info.pad_value, s.info.pad_value, s.info.pad_value));
  cv::Mat dst = s.input_canvas(cv::Rect(pad_x, pad_y, new_w, new_h));
  if (new_w == src_w && new_h == src_h) {
    view.copyTo(dst);
  } else {
    cv::resize(view, dst, dst.size(), 0, 0, cv::INTER_LINEAR);
  }

  s.infer_request.infer();
  const auto output = s.infer_request.get_output_tensor();
  if (output.get_element_type() != ov::element::f32) {
    std::cerr << "[YoloEngine] model output must be FP32, got other element type" << std::endl;
    return results;
  }

  const float * data = output.data<float>();
  const int n = s.info.num_detections;
  const int c = s.info.num_columns;
  const bool channels_first = s.channels_first;
  auto at = [&](int row, int col) -> float {
    return channels_first ? data[static_cast<size_t>(col) * n + row]
                          : data[static_cast<size_t>(row) * c + col];
  };

  const float inv_scale = 1.0f / scale;
  const int cs = static_cast<int>(s.info.labels.size());
  auto clamped_box = [&](float x1, float y1, float x2, float y2) {
    const float fx1 = std::clamp(x1, 0.0f, static_cast<float>(src_w));
    const float fy1 = std::clamp(y1, 0.0f, static_cast<float>(src_h));
    const float fx2 = std::clamp(x2, 0.0f, static_cast<float>(src_w));
    const float fy2 = std::clamp(y2, 0.0f, static_cast<float>(src_h));
    return cv::Rect2f(fx1, fy1, std::max(0.0f, fx2 - fx1), std::max(0.0f, fy2 - fy1));
  };

  if (s.info.end2end) {
    for (int r = 0; r < n; ++r) {
      const float conf = at(r, 4);
      if (conf < s.cfg.min_confidence) continue;

      const int cls = static_cast<int>(std::round(at(r, 5)));
      if (cls < 0 || cls >= cs) continue;

      const float x1 = (at(r, 0) - pad_x) * inv_scale;
      const float y1 = (at(r, 1) - pad_y) * inv_scale;
      const float x2 = (at(r, 2) - pad_x) * inv_scale;
      const float y2 = (at(r, 3) - pad_y) * inv_scale;
      if (x2 <= x1 || y2 <= y1) continue;

      RawDetection det;
      det.box = clamped_box(x1, y1, x2, y2);
      if (det.box.width <= 0.0f || det.box.height <= 0.0f) continue;
      det.score = conf;
      det.class_id = cls;
      det.has_visibility = s.has_visibility;
      if (s.kpt_stride > 0) {
        for (int i = 0; i < 4; ++i) {
          const int offset = 6 + i * s.kpt_stride;
          det.keypoints[i].x = (at(r, offset) - pad_x) * inv_scale;
          det.keypoints[i].y = (at(r, offset + 1) - pad_y) * inv_scale;
          det.visibility[i] = s.has_visibility ? at(r, offset + 2) : 1.0f;
        }
      } else {
        fill_box_corner_keypoints(det);
      }
      results.push_back(det);
    }
  } else {
    const int base = s.has_objectness ? 5 : 4;
    for (int r = 0; r < n; ++r) {
      const float objectness = s.has_objectness ? at(r, 4) : 1.0f;
      float best_score = 0.0f;
      int best_class = -1;
      for (int k = 0; k < cs; ++k) {
        const float score = at(r, base + k);
        if (score > best_score) {
          best_score = score;
          best_class = k;
        }
      }
      const float conf = objectness * best_score;
      if (conf < s.cfg.min_confidence || best_class < 0) continue;

      const float cx = (at(r, 0) - pad_x) * inv_scale;
      const float cy = (at(r, 1) - pad_y) * inv_scale;
      const float bw = at(r, 2) * inv_scale;
      const float bh = at(r, 3) * inv_scale;
      const float x1 = cx - 0.5f * bw;
      const float y1 = cy - 0.5f * bh;
      if (bw <= 0.0f || bh <= 0.0f) continue;

      RawDetection det;
      det.box = clamped_box(x1, y1, x1 + bw, y1 + bh);
      if (det.box.width <= 0.0f || det.box.height <= 0.0f) continue;
      det.score = conf;
      det.class_id = best_class;
      det.has_visibility = s.has_visibility;
      if (s.kpt_stride > 0) {
        for (int i = 0; i < 4; ++i) {
          const int offset = base + cs + i * s.kpt_stride;
          det.keypoints[i].x = (at(r, offset) - pad_x) * inv_scale;
          det.keypoints[i].y = (at(r, offset + 1) - pad_y) * inv_scale;
          det.visibility[i] = s.has_visibility ? at(r, offset + 2) : 1.0f;
        }
      } else {
        fill_box_corner_keypoints(det);
      }
      results.push_back(det);
    }
  }

  if (roi.width > 0 && roi.height > 0) {
    const float dx = static_cast<float>(roi.x);
    const float dy = static_cast<float>(roi.y);
    for (auto & det : results) {
      det.box.x += dx;
      det.box.y += dy;
      for (auto & kp : det.keypoints) {
        kp.x += dx;
        kp.y += dy;
      }
    }
  }

  const bool apply_nms = (!s.info.end2end && s.cfg.nms != "none") ||
                         (s.info.end2end && s.cfg.nms == "classwise");
  if (apply_nms) {
    nms_inplace(results, s.cfg.nms_threshold);
  } else {
    std::sort(results.begin(), results.end(), [](const RawDetection & a, const RawDetection & b) {
      return a.score > b.score;
    });
  }
#endif

  return results;
}

}  // namespace dart_vision