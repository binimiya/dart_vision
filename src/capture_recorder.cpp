#include "dart_vision/capture_recorder.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

namespace dart_vision
{
namespace
{

std::string now_stamp()
{
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
#ifdef _WIN32
  localtime_s(&tm_buf, &t);
#else
  localtime_r(&t, &tm_buf);
#endif
  std::ostringstream oss;
  oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
  return oss.str();
}

std::string json_escape(const std::string & s)
{
  std::string out;
  out.reserve(s.size() + 8);
  for (const char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out += c; break;
    }
  }
  return out;
}

const char * source_name(LightSource s)
{
  switch (s) {
    case LightSource::Yolo: return "yolo";
    case LightSource::Hybrid: return "hybrid";
    default: return "hsv";
  }
}

}  // namespace

struct CaptureRecorder::Impl
{
  RecordConfig cfg;
  bool active = false;
  std::string session_dir;
  std::string model_note;
  cv::VideoWriter writer;
  std::ofstream index;
  RecordStats st;

  int frame_count = 0;
  int frames_written = 0;
  int mine_written = 0;
  int miss_streak = 0;
  int last_mine_frame = -1000000;
  bool has_prev = false;
  cv::Point2f prev_center{0.0f, 0.0f};
  std::chrono::steady_clock::time_point t_start{};
  std::vector<int> jpeg_params;

  // ---- 累计录制额度（跨场次、跨进程持久化）----
  // ---- 自动录制状态 ----
  double no_light_s = 0.0;    // 连续没看到灯的秒数
  std::chrono::steady_clock::time_point last_ts{};
  bool has_last_ts = false;

  double base_total_s = 0.0;  // 本次启动之前已经录掉的秒数
  double fps_locked = 0.0;    // 本场实测并锁定的帧率（video.fps=0 时用）
  bool writer_failed = false;

  std::string budget_path() const { return cfg.dir + "/.record_budget_seconds"; }

  double session_seconds() const
  {
    // 口径：与 mp4 实际长度一致 = 录像帧数 / 实际帧率。
    // 注意必须用 frame_count（每帧都进 mp4），不能用 frames_written（那是 1/N 抽图计数）。
    return static_cast<double>(frame_count) / session_fps();
  }

  // 实际帧率：auto 模式下用实测值并锁定；都没有时退回 60（宁可估粗，不噪声除零）
  double session_fps() const
  {
    if (fps_locked > 0.0) return fps_locked;
    if (cfg.video_fps > 0) return static_cast<double>(cfg.video_fps);
    return 60.0;
  }

  void load_budget()
  {
    std::ifstream in(budget_path());
    double v = 0.0;
    if (in >> v && v >= 0.0) base_total_s = v;
  }

  void save_budget(double total_s) const
  {
    std::error_code ec;
    std::filesystem::create_directories(cfg.dir, ec);
    std::ofstream out(budget_path(), std::ios::out | std::ios::trunc);
    if (out.is_open()) out << std::fixed << std::setprecision(1) << total_s;
  }

  // ---- 后台写盘 ----
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::pair<std::string, cv::Mat>> queue;
  std::thread worker;
  bool quit = false;
  int dropped = 0;
  std::atomic<double> bytes_written{0.0};

  void worker_loop()
  {
    for (;;) {
      std::pair<std::string, cv::Mat> job;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this] { return quit || !queue.empty(); });
        if (queue.empty()) {
          if (quit) return;
          continue;
        }
        job = std::move(queue.front());
        queue.pop_front();
      }
      if (!job.second.empty()) {
        if (cv::imwrite(job.first, job.second, jpeg_params)) {
          std::error_code ec;
          const auto sz = std::filesystem::file_size(job.first, ec);
          if (!ec) {
            bytes_written.store(bytes_written.load() + static_cast<double>(sz));
          }
        }
      }
    }
  }

  bool enqueue_jpeg(const std::string & path, const cv::Mat & img)
  {
    if (!cfg.async_write) {
      if (cv::imwrite(path, img, jpeg_params)) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        if (!ec) {
          bytes_written.store(bytes_written.load() + static_cast<double>(sz));
        }
        return true;
      }
      return false;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      if (static_cast<int>(queue.size()) >= cfg.queue_max) {
        ++dropped;
        return false;
      }
      queue.emplace_back(path, img.clone());  // 原图会被下一帧覆盖，必须拷贝
    }
    // 必须唤醒写盘线程：这里以前漏了 notify，线程一直睡到停止时才醒，
    // 结果队列塞满 12 张后全部被丢弃，整场只落下十几张图。
    cv.notify_one();
    return true;
  }

  void join_worker()
  {
    {
      std::lock_guard<std::mutex> lk(mu);
      quit = true;
    }
    cv.notify_all();
    if (worker.joinable()) worker.join();
  }

  void write_index_line(const FrameOutput & out, double exposure_ms)
  {
    if (!index.is_open()) return;
    const auto light = out.primary_light();

    std::ostringstream oss;
    oss << "{\"i\":" << frame_count
        << ",\"exp\":" << std::fixed << std::setprecision(2) << exposure_ms
        << ",\"ms\":" << std::setprecision(1) << out.detect_ms
        << ",\"yolo\":{\"ran\":" << (out.green_yolo_ran ? 1 : 0)
        << ",\"ms\":" << std::setprecision(1) << out.green_yolo_ms
        << ",\"roi\":[" << out.green_yolo_roi.x << "," << out.green_yolo_roi.y
        << "," << out.green_yolo_roi.width << "," << out.green_yolo_roi.height << "]}";
    oss << ",\"light\":";
    if (light) {
      oss << "{\"cx\":" << std::setprecision(2) << light->center.x
          << ",\"cy\":" << light->center.y
          << ",\"score\":" << std::setprecision(3) << light->score
          << ",\"src\":\"" << source_name(light->source) << "\""
          << ",\"ys\":" << light->yolo_score
          << ",\"yaw\":" << std::setprecision(3) << light->yaw.yaw_deg << "}";
    } else {
      oss << "null";
    }
    oss << ",\"n_lights\":" << out.lights.size()
        << ",\"n_armors\":" << out.armors.size()
        << "}\n";
    index << oss.str();
  }

  void stop_with_reason(const std::string & reason)
  {
    if (!active) return;
    st.stop_reason = reason;

    // 结算真实数据（st.* 里的字段是周期性抽样，这里必须用实时计数）
    const double sess_s = session_seconds();
    const double bytes = bytes_written.load();
    const double total_s = base_total_s + sess_s;

    std::cout << "[Recorder] 停止录制（" << reason << "）："
              << frame_count << " 帧, " << mine_written << " 挖矿帧, "
              << frames_written << " 抽帧, "
              << std::fixed << std::setprecision(1) << (bytes / 1e6) << " MB"
              << (dropped > 0 ? ", 丢弃 " + std::to_string(dropped) : std::string())
              << std::endl;

    join_worker();
    if (writer.isOpened()) writer.release();
    if (index.is_open()) index.close();

    // 结算累计额度（跨场次/跨进程）
    base_total_s = total_s;
    save_budget(total_s);
    if (cfg.max_total_minutes > 0.0) {
      std::cout << "[Recorder] 累计录制 " << std::fixed << std::setprecision(1)
                << (total_s / 60.0) << " / " << cfg.max_total_minutes << " 分钟"
                << "（本场 " << (sess_s / 60.0) << " 分钟）" << std::endl;
    }

    // 场次元信息
    std::ostringstream js;
    js << "{\n  \"tag\": \"" << json_escape(cfg.session_tag) << "\",\n"
       << "  \"model\": \"" << json_escape(model_note) << "\",\n"
       << "  \"frames\": " << frame_count << ",\n"
       << "  \"mine\": " << mine_written << ",\n"
       << "  \"frames_saved\": " << frames_written << ",\n"
       << "  \"dropped\": " << dropped << ",\n"
       << "  \"seconds\": " << std::fixed << std::setprecision(1) << sess_s << ",\n"
       << "  \"bytes\": " << static_cast<long long>(bytes) << ",\n"
       << "  \"stop_reason\": \"" << json_escape(reason) << "\"\n}\n";
    std::ofstream sj(session_dir + "/session.json", std::ios::out | std::ios::trunc);
    if (sj.is_open()) sj << js.str();

    // 回填统计，供 stats() 使用
    st.frames_total = frame_count;
    st.mine_saved = mine_written;
    st.frames_saved = frames_written;
    st.bytes = bytes;
    st.seconds = sess_s;
    st.dropped = dropped;

    active = false;
    st.active = false;
  }

  void check_budget()
  {
    st.bytes = bytes_written.load() + dir_bytes_pending();
    st.dropped = dropped;

    // 累计时长上限优先：到点直接停，避免把配额录完还不自知
    if (cfg.max_total_minutes > 0.0) {
      const double total_min = (base_total_s + session_seconds()) / 60.0;
      if (total_min >= cfg.max_total_minutes) {
        stop_with_reason("total_limit");
        return;
      }
    }
    if (cfg.max_session_mb > 0.0 && st.bytes > cfg.max_session_mb * 1e6) {
      stop_with_reason("max_mb");
      return;
    }
    if (cfg.min_free_mb > 0) {
      std::error_code ec;
      const auto space = std::filesystem::space(session_dir, ec);
      if (!ec && static_cast<double>(space.available) < cfg.min_free_mb * 1e6) {
        stop_with_reason("disk_low");
      }
    }
  }

  // 队列里还没落盘的估计体积（按 JPEG 压缩比粗略折算），避免大小检查失真
  double dir_bytes_pending() const
  {
    return static_cast<double>(queue.size()) * 0.30e6;
  }
};

RecordConfig RecordConfig::load(const std::string & detector_yaml_path)
{
  RecordConfig cfg;
  YAML::Node root;
  try {
    root = YAML::LoadFile(detector_yaml_path);
  } catch (const std::exception & e) {
    std::cerr << "[Recorder] 配置读取失败，使用默认值: " << e.what() << std::endl;
    return cfg;
  }
  const auto node = root["record"];
  if (!node) return cfg;

  if (node["enabled"]) cfg.enabled = node["enabled"].as<bool>();
  if (node["auto_start"]) cfg.auto_start = node["auto_start"].as<bool>();
  if (node["auto_on_light"]) cfg.auto_on_light = node["auto_on_light"].as<bool>();
  if (node["stop_after_no_light_s"]) {
    cfg.stop_after_no_light_s = node["stop_after_no_light_s"].as<double>();
  }
  if (node["max_clip_seconds"]) cfg.max_clip_seconds = node["max_clip_seconds"].as<double>();
  if (node["dir"]) cfg.dir = node["dir"].as<std::string>();
  if (node["video"]) {
    if (node["video"]["enabled"]) cfg.record_video = node["video"]["enabled"].as<bool>();
    if (node["video"]["fps"]) cfg.video_fps = node["video"]["fps"].as<int>();
    if (node["video"]["target_fps"]) cfg.video_target_fps = node["video"]["target_fps"].as<int>();
    if (node["video"]["stride"]) cfg.video_stride = node["video"]["stride"].as<int>();
    if (node["video"]["scale"]) cfg.video_scale = node["video"]["scale"].as<double>();
  }
  if (node["frames"]) {
    if (node["frames"]["every_n"]) cfg.frames_every_n = node["frames"]["every_n"].as<int>();
    if (node["frames"]["only_when_light"]) cfg.frames_only_when_light = node["frames"]["only_when_light"].as<bool>();
    if (node["frames"]["jpeg_quality"]) cfg.jpeg_quality = node["frames"]["jpeg_quality"].as<int>();
    if (node["frames"]["max"]) cfg.max_frames = node["frames"]["max"].as<int>();
  }
  if (node["mine"]) {
    if (node["mine"]["gray_low"]) cfg.gray_low = node["mine"]["gray_low"].as<double>();
    if (node["mine"]["gray_high"]) cfg.gray_high = node["mine"]["gray_high"].as<double>();
    if (node["mine"]["miss_frames"]) cfg.miss_frames = node["mine"]["miss_frames"].as<int>();
    if (node["mine"]["jump_px"]) cfg.jump_px = node["mine"]["jump_px"].as<double>();
    if (node["mine"]["min_gap_frames"]) cfg.min_gap_frames = node["mine"]["min_gap_frames"].as<int>();
    if (node["mine"]["random_every_n_frames"]) {
      cfg.random_every_n_frames = node["mine"]["random_every_n_frames"].as<int>();
    }
    if (node["mine"]["max"]) cfg.max_mine_frames = node["mine"]["max"].as<int>();
  }
  if (node["limits"]) {
    if (node["limits"]["max_mb"]) cfg.max_session_mb = node["limits"]["max_mb"].as<double>();
    if (node["limits"]["min_free_mb"]) cfg.min_free_mb = node["limits"]["min_free_mb"].as<int>();
    if (node["limits"]["queue_max"]) cfg.queue_max = node["limits"]["queue_max"].as<int>();
    if (node["limits"]["async_write"]) cfg.async_write = node["limits"]["async_write"].as<bool>();
    if (node["limits"]["max_total_minutes"]) {
      cfg.max_total_minutes = node["limits"]["max_total_minutes"].as<double>();
    }
  }

  cfg.video_fps = std::max(0, cfg.video_fps);  // 0 = 自动跟随实测帧率
  cfg.video_target_fps = std::clamp(cfg.video_target_fps, 5, 60);
  cfg.video_stride = std::clamp(cfg.video_stride, 0, 20);
  cfg.video_scale = std::clamp(cfg.video_scale, 0.1, 1.0);
  cfg.frames_every_n = std::max(0, cfg.frames_every_n);
  cfg.jpeg_quality = std::clamp(cfg.jpeg_quality, 60, 100);
  cfg.max_frames = std::max(0, cfg.max_frames);
  cfg.max_mine_frames = std::max(0, cfg.max_mine_frames);
  cfg.min_gap_frames = std::max(0, cfg.min_gap_frames);
  cfg.miss_frames = std::max(1, cfg.miss_frames);
  cfg.queue_max = std::clamp(cfg.queue_max, 2, 64);
  cfg.gray_low = std::clamp(cfg.gray_low, 0.0, 1.0);
  cfg.gray_high = std::clamp(cfg.gray_high, cfg.gray_low, 1.0);
  cfg.jump_px = std::max(1.0, cfg.jump_px);
  cfg.max_total_minutes = std::max(0.0, cfg.max_total_minutes);
  return cfg;
}

CaptureRecorder::CaptureRecorder(const std::string & detector_yaml_path)
: CaptureRecorder(RecordConfig::load(detector_yaml_path))
{
}

CaptureRecorder::CaptureRecorder(const RecordConfig & cfg)
: impl_(std::make_unique<Impl>())
{
  impl_->cfg = cfg;
  impl_->jpeg_params = {cv::IMWRITE_JPEG_QUALITY, cfg.jpeg_quality};
  impl_->st.active = false;
  if (cfg.enabled) {
    impl_->load_budget();
    std::cout << "[Recorder] 就绪：按 'R' 开始/结束一场素材录制"
              << "（frames every " << cfg.frames_every_n
              << ", 上限 " << cfg.max_mine_frames << " 挖矿帧 / "
              << cfg.max_session_mb << " MB";
    if (cfg.max_total_minutes > 0.0) {
      std::cout << ", 累计已录 " << std::fixed << std::setprecision(1)
                << (impl_->base_total_s / 60.0) << "/" << cfg.max_total_minutes << " 分钟";
    }
    std::cout << "）" << std::endl;
  }
}

CaptureRecorder::~CaptureRecorder()
{
  if (impl_) {
    if (impl_->active) impl_->stop_with_reason("shutdown");
    impl_->join_worker();
  }
}

bool CaptureRecorder::enabled() const { return impl_ && impl_->cfg.enabled; }

bool CaptureRecorder::active() const { return impl_ && impl_->active; }

const RecordConfig & CaptureRecorder::config() const
{
  static const RecordConfig kDefault{};
  return impl_ ? impl_->cfg : kDefault;
}

RecordStats CaptureRecorder::stats() const
{
  if (!impl_) return RecordStats{};
  RecordStats s = impl_->st;
  s.dropped = impl_->dropped;
  s.frames_saved = impl_->frames_written;
  s.mine_saved = impl_->mine_written;
  return s;
}

bool CaptureRecorder::start_session()
{
  if (!impl_ || !impl_->cfg.enabled) return false;
  Impl & s = *impl_;
  if (s.active) return false;

  // 累计额度检查：到上限就直接拒绝，并明确告诉用户怎么清零
  if (s.cfg.max_total_minutes > 0.0) {
    const double used_min = s.base_total_s / 60.0;
    if (used_min >= s.cfg.max_total_minutes - 1e-6) {
      std::cout << "[Recorder] 【已达累计上限】已录 " << std::fixed << std::setprecision(1)
                << used_min << " / " << s.cfg.max_total_minutes
                << " 分钟，本次不开始录制。\n"
                << "           清零后重来：删除 " << s.budget_path()
                << "，或以 --reset-budget 启动。" << std::endl;
      return false;
    }
  }

  const std::string name = s.cfg.session_tag.empty()
                             ? now_stamp()
                             : now_stamp() + "_" + s.cfg.session_tag;
  s.session_dir = (std::filesystem::path(s.cfg.dir) / name).string();

  std::error_code ec;
  std::filesystem::create_directories(s.session_dir + "/frames", ec);
  std::filesystem::create_directories(s.session_dir + "/mine", ec);
  if (ec) {
    std::cerr << "[Recorder] 目录创建失败: " << ec.message() << std::endl;
    return false;
  }

  s.index.open(s.session_dir + "/index.jsonl", std::ios::out | std::ios::trunc);
  if (!s.index.is_open()) {
    std::cerr << "[Recorder] index.jsonl 打不开，放弃本场录制: " << s.session_dir << std::endl;
    return false;
  }

  s.frame_count = 0;
  s.frames_written = 0;
  s.mine_written = 0;
  s.miss_streak = 0;
  s.last_mine_frame = -1000000;
  s.has_prev = false;
  s.dropped = 0;
  s.bytes_written = 0.0;
  s.fps_locked = 0.0;
  s.writer_failed = false;
  s.t_start = std::chrono::steady_clock::now();

  {
    std::lock_guard<std::mutex> lk(s.mu);
    s.quit = false;
    s.queue.clear();
  }
  s.worker = std::thread([&s] { s.worker_loop(); });

  s.active = true;
  s.st.active = true;
  s.st.session_dir = s.session_dir;
  s.st.stop_reason.clear();
  s.st.bytes = 0.0;

  std::cout << "[Recorder] 开始录制: " << s.session_dir;
  if (s.cfg.max_total_minutes > 0.0) {
    const double used_min = s.base_total_s / 60.0;
    std::cout << "（累计 " << std::fixed << std::setprecision(1) << used_min << "/"
              << s.cfg.max_total_minutes << " 分钟，剩余 "
              << (s.cfg.max_total_minutes - used_min) << " 分钟）";
  }
  std::cout << "  再按 'R' 结束" << std::endl;
  return true;
}

void CaptureRecorder::stop_session()
{
  if (!impl_ || !impl_->active) return;
  impl_->stop_with_reason("manual");
}

bool CaptureRecorder::toggle_session()
{
  if (!impl_ || !impl_->cfg.enabled) return false;
  if (impl_->active) {
    stop_session();
    return false;
  }
  return start_session();
}

double CaptureRecorder::recorded_minutes() const
{
  if (!impl_) return 0.0;
  return (impl_->base_total_s + impl_->session_seconds()) / 60.0;
}

double CaptureRecorder::budget_minutes() const
{
  return impl_ ? impl_->cfg.max_total_minutes : 0.0;
}

void CaptureRecorder::reset_budget()
{
  if (!impl_) return;
  impl_->base_total_s = 0.0;
  std::error_code ec;
  std::filesystem::remove(impl_->budget_path(), ec);
  std::cout << "[Recorder] 累计额度已清零" << std::endl;
}

void CaptureRecorder::on_frame(
  const cv::Mat & raw_bgr,
  const FrameOutput & out,
  double exposure_ms,
  const std::string & model_note)
{
  if (!impl_ || raw_bgr.empty()) return;
  Impl & s = *impl_;

  // 0) 按绿灯自动起停：
  //    看到灯 → 开录；连续 stop_after_no_light_s 秒没灯 → 收尾；
  //    单段到 max_clip_seconds → 切段（灯还在就马上开下一段）。
  const double dt = [&]() {
    const auto now = out.timestamp;
    double d = 0.0;
    if (s.has_last_ts) {
      d = std::chrono::duration<double>(now - s.last_ts).count();
    }
    s.last_ts = now;
    s.has_last_ts = true;
    return std::clamp(d, 0.0, 0.5);   // 卡顿/暂停时不把时间算飞
  }();
  const bool has_light = out.primary_light().has_value();

  if (s.cfg.auto_on_light) {
    if (!s.active) {
      if (has_light) {
        if (start_session()) s.no_light_s = 0.0;
      }
    } else {
      if (has_light) {
        s.no_light_s = 0.0;
      } else {
        s.no_light_s += dt;
        if (s.no_light_s >= s.cfg.stop_after_no_light_s) {
          std::cout << "[Recorder] 已 " << std::fixed << std::setprecision(1)
                    << s.no_light_s << " 秒没看到绿灯，自动结束本段" << std::endl;
          s.stop_with_reason("auto_no_light");
          return;
        }
      }
      if (s.cfg.max_clip_seconds > 0.0 && s.session_seconds() >= s.cfg.max_clip_seconds) {
        std::cout << "[Recorder] 单段已达 " << std::fixed << std::setprecision(0)
                  << s.cfg.max_clip_seconds << " 秒，切段" << std::endl;
        s.stop_with_reason("auto_clip_limit");
        if (has_light && start_session()) s.no_light_s = 0.0;
      }
    }
  }

  if (!s.active) return;
  ++s.frame_count;

  if (!model_note.empty() && s.model_note.empty()) s.model_note = model_note;

  // 1) 连续录像（懒加载，第一帧才知道尺寸；隔帧 + 降采样控制体积）
  const double vscale = std::clamp(s.cfg.video_scale, 0.1, 1.0);
  const cv::Size mp4_size(
    std::max(2, static_cast<int>(std::lround(raw_bgr.cols * vscale))),
    std::max(2, static_cast<int>(std::lround(raw_bgr.rows * vscale))));

  // 自动帧率：video.fps=0 时用实测 fps；没测稳之前不写 mp4，避免长度口径错
  if (s.fps_locked <= 0.0 && s.cfg.video_fps <= 0 && out.fps >= 5.0) {
    s.fps_locked = out.fps;
  }

  // 自动 stride：把输出帧率压到 target_fps 附近，避免 165 fps 写成 82 fps 把体积撑爆
  const int stride = s.cfg.video_stride > 0
                       ? s.cfg.video_stride
                       : std::max(1, static_cast<int>(std::lround(
                                       s.session_fps() / std::max(1.0, static_cast<double>(s.cfg.video_target_fps)))));
  const int codec = cv::VideoWriter::fourcc('m', 'p', '4', 'v');

  if (s.cfg.record_video && !s.writer.isOpened() && !s.writer_failed) {
    const double target_fps = (s.cfg.video_fps > 0) ? static_cast<double>(s.cfg.video_fps) : s.fps_locked;
    if (target_fps >= 5.0) {
      const double wfps = std::max(1.0, target_fps / stride);
      s.writer.open(s.session_dir + "/video.mp4", codec, wfps, mp4_size, true);
      if (!s.writer.isOpened()) {
        s.writer_failed = true;
        std::cerr << "[Recorder] video.mp4 打开失败，本场只存图片" << std::endl;
      } else {
        std::cout << "[Recorder] mp4: " << mp4_size.width << "x" << mp4_size.height
                  << " @ " << std::fixed << std::setprecision(1) << wfps << " fps"
                  << "（相机 " << std::setprecision(0) << target_fps << " fps, stride " << stride << "）"
                  << std::endl;
      }
    }
  }
  if (s.writer.isOpened() && (s.frame_count % stride == 0)) {
    if (mp4_size != raw_bgr.size()) {
      cv::Mat small;
      cv::resize(raw_bgr, small, mp4_size, 0.0, 0.0, cv::INTER_AREA);
      s.writer.write(small);
    } else {
      s.writer.write(raw_bgr);
    }
  }

  // 2) 逐帧索引
  s.write_index_line(out, exposure_ms);

  // 3) 挖矿判定
  std::string why;
  const auto light = out.primary_light();

  if (!light) {
    ++s.miss_streak;
    if (s.miss_streak >= s.cfg.miss_frames) why = "miss";
  } else {
    s.miss_streak = 0;
    if (out.green_yolo_ran) {
      if (light->source == LightSource::Yolo) {
        why = "yolo_only";
      } else if (light->source == LightSource::Hsv) {
        why = "hsv_only";
      }
    }
    if (why.empty() && light->yolo_score > static_cast<float>(s.cfg.gray_low) &&
        light->yolo_score < static_cast<float>(s.cfg.gray_high)) {
      why = "gray";
    }
    if (why.empty() && s.has_prev &&
        cv::norm(light->center - s.prev_center) > s.cfg.jump_px) {
      why = "jump";
    }
    s.prev_center = light->center;
    s.has_prev = true;
  }

  if (why.empty() && s.cfg.random_every_n_frames > 0 &&
      s.frame_count % s.cfg.random_every_n_frames == 0) {
    why = "random";
  }

  const bool mine_allowed = s.mine_written < s.cfg.max_mine_frames &&
                            (s.frame_count - s.last_mine_frame) >= s.cfg.min_gap_frames;
  if (!why.empty() && mine_allowed) {
    char name[64];
    std::snprintf(name, sizeof(name), "/mine/m%06d.jpg", s.mine_written);
    s.enqueue_jpeg(s.session_dir + name, raw_bgr);
    ++s.mine_written;
    s.last_mine_frame = s.frame_count;
    std::cout << "[Recorder] 挖矿帧 #" << s.mine_written << " 原因=" << why
              << " 帧=" << s.frame_count << std::endl;
  }

  // 4) 每 N 帧抽图（默认只在检测到灯时抽，避免 30 分钟素材把磁盘塞满）
  if (s.cfg.frames_every_n > 0 && s.frame_count % s.cfg.frames_every_n == 0 &&
      s.frames_written < s.cfg.max_frames &&
      (!s.cfg.frames_only_when_light || light.has_value())) {
    char name[64];
    std::snprintf(name, sizeof(name), "/frames/f%06d.jpg", s.frames_written);
    if (s.enqueue_jpeg(s.session_dir + name, raw_bgr)) ++s.frames_written;
  }

  // 5) 资源守卫
  if (s.frame_count % 30 == 0) {
    s.st.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - s.t_start).count();
    s.check_budget();
  }
}

}  // namespace dart_vision