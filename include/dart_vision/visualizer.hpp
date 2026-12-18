#ifndef DART_VISION_VISUALIZER_HPP
#define DART_VISION_VISUALIZER_HPP

#include <string>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/highgui.hpp>

#include "dart_vision/types.hpp"

namespace dart_vision
{

struct DisplayConfig
{
  bool show_window = true;
  double window_scale = 0.75;
  int display_every_n = 1;   // 每隔几帧才真正绘制+送显（1=每帧）。NoMachine 传输很贵，降频能换回处理帧率
  bool show_light_mask = false;
  double terminal_print_hz = 10.0;
  std::string save_dir = "captures";
};

class Visualizer
{
public:
  explicit Visualizer(const std::string & detector_yaml_path);
  ~Visualizer();

  // 按配置频率向终端输出双目标 Yaw 差值
  void print_terminal(const FrameOutput & out, double exposure_ms);

  // 渲染调试画面（包含主点准星、双目标区分框与角度差值），返回可视化帧
  cv::Mat render(
    const cv::Mat & raw_bgr,
    const FrameOutput & out,
    const cv::Point2f & principal_point,
    double exposure_ms,
    const std::string & source_name);

  // 显示窗口并处理按键，返回按键码（若不显示窗口返回 -1）
  int show(const cv::Mat & canvas, const cv::Mat & light_mask);
  // 只处理窗口事件、不重绘（用于跳过的显示帧）
  int pump();
  const DisplayConfig & config() const { return cfg_; }

  // 手动抓拍一帧原始图（用于后续标定或微调数据集采集）
  void save_snapshot(const cv::Mat & raw_bgr);

  // 开关录像（仅手动按 'r' 触发，绝不自动写盘）
  void toggle_recording(const cv::Size & frame_size, double fps);
  void write_record_frame(const cv::Mat & raw_bgr);

  void set_show_window(bool enabled) { cfg_.show_window = enabled; }
  void toggle_light_mask() { cfg_.show_light_mask = !cfg_.show_light_mask; }
  bool show_window() const { return cfg_.show_window; }
  bool is_recording() const { return recording_; }

private:
  DisplayConfig cfg_;
  TimePoint last_print_time_{};
  bool first_print_ = true;

  bool recording_ = false;
  bool mask_window_open_ = false;
  cv::VideoWriter writer_;
  std::string current_video_path_;
};

}  // namespace dart_vision

#endif  // DART_VISION_VISUALIZER_HPP
