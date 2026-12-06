#ifndef DART_VISION_CAMERA_SOURCE_HPP
#define DART_VISION_CAMERA_SOURCE_HPP

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "dart_vision/types.hpp"

namespace dart_vision
{

struct CameraConfig
{
  std::string source = "hikrobot";       // "hikrobot" | "video" | "image"
  std::string video_path;
  bool loop_video = true;

  double exposure_ms = 4.0;
  double gain = 6.0;
  double frame_rate = 60.0;
  std::string vid_pid = "2bdf:0001";
  std::string balance_white_mode = "once"; // "off" | "once" | "continuous"
};

class CameraSource
{
public:
  virtual ~CameraSource() = default;

  // 读取一帧标准 OpenCV BGR 图像；超时或结束返回 false
  virtual bool read(cv::Mat & bgr_img, TimePoint & timestamp, int timeout_ms = 1000) = 0;

  // 运行时动态调节曝光（仅实体工业相机生效）
  virtual bool adjust_exposure(double delta_ms)
  {
    (void)delta_ms;
    return false;
  }

  virtual double exposure_ms() const { return 0.0; }
  virtual std::string name() const = 0;
};

// 从 camera.yaml 加载配置，可被命令行参数覆盖
CameraConfig load_camera_config(const std::string & camera_yaml_path);

// 工厂函数：创建海康相机或视频/图片源
std::unique_ptr<CameraSource> create_camera_source(const CameraConfig & cfg);

}  // namespace dart_vision

#endif  // DART_VISION_CAMERA_SOURCE_HPP
