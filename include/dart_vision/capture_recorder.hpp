#ifndef DART_VISION_CAPTURE_RECORDER_HPP
#define DART_VISION_CAPTURE_RECORDER_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "dart_vision/types.hpp"

namespace dart_vision
{

// 实机素材录制：为「未来继续训练」而采集，不是给人看的录像。
//   1) video.mp4      —— 原始帧连续录像，事后回看现场
//   2) frames/*.jpg   —— 每 N 帧抽一张，补全覆盖
//   3) mine/*.jpg     —— 自动筛出的可疑帧（两路不一致 / 灰区置信 / 连续漏检 / 跳变 / 随机负样本）
//   4) index.jsonl    —— 每帧双路结果与耗时，训练时用来对齐标注
//   5) session.json   —— 场次元信息（标签、曝光、模型、统计）
//
// JPEG 落盘走后台线程 + 有界队列：满了直接丢，绝不阻塞主循环。
struct RecordConfig
{
  bool enabled = true;
  bool auto_start = false;        // 启动即开录（旧行为）
  // 看到绿灯就自动开录；连续 stop_after_no_light_s 秒没灯就收尾；
  // 单个片段到 max_clip_seconds 秒强制切段（灯还在就立刻开下一段）。
  bool auto_on_light = false;
  double stop_after_no_light_s = 10.0;
  double max_clip_seconds = 300.0;
  std::string dir = "captures";
  std::string session_tag;        // 由命令行 --tag 传入

  bool record_video = true;
  int video_fps = 0;              // 0 = 自动跟随实测帧率；>0 = 固定（必须与相机实际帧率一致）
  int video_target_fps = 27;      // 期望的 mp4 回放帧率，用于自动计算 stride
  int video_stride = 0;           // 0 = 自动（实测 fps / target_fps）；>0 = 固定隔帧数
  double video_scale = 0.5;       // mp4 缩放比例（0.5 = 720x540，只用于回看，标注用原图）

  int frames_every_n = 3;         // 0 = 不连续抽帧
  bool frames_only_when_light = true; // 只在检测到灯时抽帧，避免 30 分钟素材撑爆磁盘
  int jpeg_quality = 92;

  // 挖矿规则
  double gray_low = 0.20;         // YOLO 置信灰区下界
  double gray_high = 0.50;        // 上界
  int miss_frames = 3;            // 连续漏检多少帧算事件
  double jump_px = 10.0;          // 帧间跳变阈值
  int min_gap_frames = 15;        // 同类事件去重窗口（帧）
  int random_every_n_frames = 450; // 约每 15 秒抽一张纯场景负样本

  // 资源上限
  int max_mine_frames = 400;
  int max_frames = 1200;          // frames/ 上限
  double max_session_mb = 2500.0; // 单场次上限：30 分钟 mp4(720p,27fps) ≈ 400~600 MB，余量给图片
  int min_free_mb = 2048;         // 剩余磁盘低于此值自动停
  int queue_max = 12;             // 后台写盘队列上限（满则丢弃，绝不阻塞主循环）
  bool async_write = true;        // false = 同步落盘（调试用，会掉帧）
  double max_total_minutes = 30.0; // 累计录制时长上限（分钟，0=不限）；跨场次/跨进程持久化

  static RecordConfig load(const std::string & detector_yaml_path);
};

struct RecordStats
{
  bool active = false;
  std::string session_dir;
  int frames_total = 0;
  int frames_saved = 0;
  int mine_saved = 0;
  int dropped = 0;                // 队列满丢弃的 JPEG 数
  double bytes = 0.0;
  double seconds = 0.0;
  std::string stop_reason;
};

class CaptureRecorder
{
public:
  explicit CaptureRecorder(const RecordConfig & cfg);
  explicit CaptureRecorder(const std::string & detector_yaml_path);
  ~CaptureRecorder();

  CaptureRecorder(const CaptureRecorder &) = delete;
  CaptureRecorder & operator=(const CaptureRecorder &) = delete;

  bool enabled() const;
  bool active() const;
  const RecordConfig & config() const;

  // 目录名 = <YYYYmmdd_HHMMSS>[_<tag>]；已开启时调用等于切换（停止）
  bool toggle_session();
  bool start_session();
  void stop_session();

  // 累计额度：返回已录制分钟数 / 上限分钟数（上限为 0 表示不限）
  double recorded_minutes() const;
  double budget_minutes() const;
  // 清零累计额度（配合命令行 --reset-budget 使用）
  void reset_budget();

  // 每帧调用；内部决定是否落盘，开销极小（真正写盘在后台线程）
  void on_frame(
    const cv::Mat & raw_bgr,
    const FrameOutput & out,
    double exposure_ms,
    const std::string & model_note);

  RecordStats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dart_vision

#endif  // DART_VISION_CAPTURE_RECORDER_HPP