#include "dart_vision/camera_source.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

#ifdef DART_HAS_HIKROBOT
#include "MvCameraControl.h"
#endif

#ifdef DART_HAS_LIBUSB
#include <libusb-1.0/libusb.h>
#endif

namespace dart_vision
{

namespace
{

// 单槽最新帧邮箱：始终保留最新一帧，避免视觉处理慢于采图时产生延迟堆积
struct LatestFrameMailbox
{
  void push(cv::Mat && img, TimePoint ts)
  {
    {
      std::lock_guard<std::mutex> lock(mtx);
      frame = std::move(img);
      timestamp = ts;
      has_frame = true;
    }
    cv.notify_one();
  }

  bool pop(cv::Mat & out_img, TimePoint & out_ts, int timeout_ms)
  {
    std::unique_lock<std::mutex> lock(mtx);
    if (!cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] { return has_frame || closed; })) {
      return false;
    }
    if (!has_frame) return false;
    out_img = std::move(frame);
    out_ts = timestamp;
    has_frame = false;
    return true;
  }

  void close()
  {
    {
      std::lock_guard<std::mutex> lock(mtx);
      closed = true;
    }
    cv.notify_all();
  }

  std::mutex mtx;
  std::condition_variable cv;
  cv::Mat frame;
  TimePoint timestamp{};
  bool has_frame = false;
  bool closed = false;
};

// -----------------------------------------------------------------------------
// 离线视频 / 图片回放源（方便无相机时在任意机器上测试算法）
// -----------------------------------------------------------------------------
class VideoOrImageCamera : public CameraSource
{
public:
  explicit VideoOrImageCamera(const CameraConfig & cfg)
  : cfg_(cfg), is_image_(cfg.source == "image")
  {
    if (cfg_.video_path.empty()) {
      throw std::runtime_error("[Camera] video_path is empty for source=" + cfg_.source);
    }

    if (is_image_) {
      static_img_ = cv::imread(cfg_.video_path, cv::IMREAD_COLOR);
      if (static_img_.empty()) {
        throw std::runtime_error("[Camera] Failed to read image: " + cfg_.video_path);
      }
      std::cout << "[Camera] Loaded static image: " << cfg_.video_path
                << " (" << static_img_.cols << "x" << static_img_.rows << ")" << std::endl;
    } else {
      if (!cap_.open(cfg_.video_path)) {
        throw std::runtime_error("[Camera] Failed to open video: " + cfg_.video_path);
      }
      double fps = cap_.get(cv::CAP_PROP_FPS);
      std::cout << "[Camera] Opened video: " << cfg_.video_path
                << " (fps=" << fps << ")" << std::endl;
    }
  }

  bool read(cv::Mat & bgr_img, TimePoint & timestamp, int /*timeout_ms*/) override
  {
    if (is_image_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(16));
      bgr_img = static_img_.clone();
      timestamp = Clock::now();
      return true;
    }

    if (!cap_.read(bgr_img) || bgr_img.empty()) {
      if (!cfg_.loop_video) return false;
      cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
      if (!cap_.read(bgr_img) || bgr_img.empty()) return false;
    }
    timestamp = Clock::now();
    return true;
  }

  std::string name() const override
  {
    return is_image_ ? "ImageSource" : "VideoSource";
  }

private:
  CameraConfig cfg_;
  bool is_image_ = false;
  cv::Mat static_img_;
  cv::VideoCapture cap_;
};

#ifdef DART_HAS_HIKROBOT
// -----------------------------------------------------------------------------
// 海康工业相机源（基于官方 MVS SDK，直接转换输出标准 BGR8_Packed）
//
// 曝光策略（2026-12-15 固化）：
//   · 每次打开设备（首连 / 断线重连）都强制 ExposureAuto=OFF，写入 camera.yaml 的
//     exposure_ms（46 ms = 46000 µs），并用回读值覆盖内存值；
//   · frame_rate=0 时关闭帧率限制，否则相机会把 46 ms 曝光钳制到 1/fps；
//   · 回读值若被钳制，打印 WARNING，避免“配置改了但画面亮度没变”的隐性漂移；
//   · exposure_lock=true 时拒绝运行期 ↑/↓ 调曝光，所有识别/标定场景都用同一曝光。
// -----------------------------------------------------------------------------
class HikCamera : public CameraSource
{
public:
  explicit HikCamera(const CameraConfig & cfg)
  : cfg_(cfg), exposure_ms_(cfg.exposure_ms)
  {
    parse_vid_pid(cfg_.vid_pid);
#ifdef DART_HAS_LIBUSB
    if (libusb_init(nullptr) != 0) {
      std::cerr << "[HikCamera] Warning: libusb_init failed, USB reset disabled." << std::endl;
    } else {
      libusb_ready_ = true;
    }
#endif

    daemon_thread_ = std::thread([this] { daemon_loop(); });
  }

  ~HikCamera() override
  {
    daemon_quit_.store(true);
    mailbox_.close();
    if (daemon_thread_.joinable()) {
      daemon_thread_.join();
    }
#ifdef DART_HAS_LIBUSB
    if (libusb_ready_) {
      libusb_exit(nullptr);
    }
#endif
  }

  bool read(cv::Mat & bgr_img, TimePoint & timestamp, int timeout_ms) override
  {
    return mailbox_.pop(bgr_img, timestamp, timeout_ms);
  }

  bool adjust_exposure(double delta_ms) override
  {
    if (cfg_.exposure_lock) {
      std::cout << "[HikCamera] Exposure locked at " << exposure_ms_.load()
                << " ms (camera.exposure_lock=true); 需要现场微调请改 config/camera.yaml 的 exposure_ms"
                << std::endl;
      return false;
    }

    std::lock_guard<std::mutex> lock(handle_mtx_);
    double next_ms = std::clamp(exposure_ms_.load() + delta_ms, 0.05, 100.0);
    exposure_ms_.store(next_ms);
    if (!handle_ || !capturing_.load()) return false;

    unsigned int ret = MV_CC_SetFloatValue(handle_, "ExposureTime", static_cast<float>(next_ms * 1000.0));
    if (ret != MV_OK) {
      std::cerr << "[HikCamera] Set ExposureTime failed: 0x" << std::hex << ret << std::dec << std::endl;
      return false;
    }
    const double actual_us = read_float("ExposureTime", -1.0);
    if (actual_us > 0.0) {
      exposure_ms_.store(actual_us / 1000.0);
    }
    std::cout << "[HikCamera] ExposureTime -> " << exposure_ms_.load() << " ms" << std::endl;
    return true;
  }

  double exposure_ms() const override { return exposure_ms_.load(); }
  std::string name() const override { return "HikRobot(MV-CS016-10UC)"; }

private:
  void daemon_loop()
  {
    std::cout << "[HikCamera] Daemon thread started." << std::endl;
    capture_start();

    while (!daemon_quit_.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(150));
      if (capturing_.load()) continue;
      if (daemon_quit_.load()) break;

      std::cerr << "[HikCamera] Stream interrupted, attempting reconnect..." << std::endl;
      capture_stop();
      reset_usb();
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      capture_start();
    }

    capture_stop();
    std::cout << "[HikCamera] Daemon thread stopped." << std::endl;
  }

  void set_enum(const char * key, unsigned int val)
  {
    unsigned int ret = MV_CC_SetEnumValue(handle_, key, val);
    if (ret != MV_OK) {
      std::cerr << "[HikCamera] MV_CC_SetEnumValue(" << key << ") failed: 0x"
                << std::hex << ret << std::dec << std::endl;
    }
  }

  void set_float(const char * key, float val)
  {
    unsigned int ret = MV_CC_SetFloatValue(handle_, key, val);
    if (ret != MV_OK) {
      std::cerr << "[HikCamera] MV_CC_SetFloatValue(" << key << ", " << val << ") failed: 0x"
                << std::hex << ret << std::dec << std::endl;
    }
  }

  // 读取浮点节点当前值（失败返回 fallback），用于曝光/增益/帧率回读校验
  double read_float(const char * key, double fallback) const
  {
    if (!handle_) return fallback;
    MVCC_FLOATVALUE info{};
    if (MV_CC_GetFloatValue(handle_, key, &info) != MV_OK) return fallback;
    return static_cast<double>(info.fCurValue);
  }

  void capture_start()
  {
    capturing_.store(false);
    capture_quit_.store(false);

    MV_CC_DEVICE_INFO_LIST device_list{};
    unsigned int ret = MV_CC_EnumDevices(MV_USB_DEVICE, &device_list);
    if (ret != MV_OK || device_list.nDeviceNum == 0) {
      std::cerr << "[HikCamera] No Hikrobot USB camera found (ret=0x"
                << std::hex << ret << std::dec << ")." << std::endl;
      return;
    }

    {
      std::lock_guard<std::mutex> lock(handle_mtx_);
      ret = MV_CC_CreateHandle(&handle_, device_list.pDeviceInfo[0]);
      if (ret != MV_OK) {
        std::cerr << "[HikCamera] CreateHandle failed: 0x" << std::hex << ret << std::dec << std::endl;
        handle_ = nullptr;
        return;
      }

      ret = MV_CC_OpenDevice(handle_);
      if (ret != MV_OK) {
        std::cerr << "[HikCamera] OpenDevice failed: 0x" << std::hex << ret << std::dec << std::endl;
        MV_CC_DestroyHandle(handle_);
        handle_ = nullptr;
        return;
      }

      // 强制关闭硬件触发，防止相机内部残留步兵硬触发配置导致无图
      set_enum("TriggerMode", MV_TRIGGER_MODE_OFF);

      // 白平衡配置（默认 once：启动校准一次后锁定，防止绿灯偏色）
      if (cfg_.balance_white_mode == "continuous") {
        set_enum("BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS);
      } else if (cfg_.balance_white_mode == "once") {
        set_enum("BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_ONCE);
      } else {
        set_enum("BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_OFF);
      }

      // 帧率必须放在曝光之前：帧率限制生效时相机会把曝光钳制到 1/fps。
      // frame_rate = 0 表示关闭帧率控制（自由出帧），46 ms 曝光下实际约 21.5 fps。
      if (cfg_.frame_rate > 0.0) {
        MV_CC_SetBoolValue(handle_, "AcquisitionFrameRateEnable", true);
        set_float("AcquisitionFrameRate", static_cast<float>(cfg_.frame_rate));
      } else if (MV_CC_SetBoolValue(handle_, "AcquisitionFrameRateEnable", false) != MV_OK) {
        std::cerr << "[HikCamera] Warning: failed to disable AcquisitionFrameRateEnable, "
                  << "exposure may be clamped by frame rate." << std::endl;
      }

      // 手动固定曝光与增益（ExposureAuto 必须 OFF，否则曝光会随场景自己漂移）
      set_enum("ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF);
      set_enum("GainAuto", MV_GAIN_MODE_OFF);
      const double target_us = cfg_.exposure_ms * 1000.0;
      set_float("ExposureTime", static_cast<float>(target_us));
      set_float("Gain", static_cast<float>(cfg_.gain));

      // 回读校验：相机可能因帧率限制 / 曝光范围把设定值钳制，这里以相机实际生效值为准
      MVCC_FLOATVALUE exp_info{};
      if (MV_CC_GetFloatValue(handle_, "ExposureTime", &exp_info) == MV_OK) {
        exposure_ms_.store(static_cast<double>(exp_info.fCurValue) / 1000.0);
        std::cout << "[HikCamera] ExposureTime = " << exp_info.fCurValue << " us ("
                  << exposure_ms_.load() << " ms) [range " << exp_info.fMin << " ~ "
                  << exp_info.fMax << " us]" << std::endl;
        if (std::abs(static_cast<double>(exp_info.fCurValue) - target_us) >
            std::max(50.0, target_us * 0.001)) {
          std::cerr << "[HikCamera] WARNING: requested exposure " << target_us
                    << " us but camera applied " << exp_info.fCurValue
                    << " us. 检查 camera.frame_rate 是否为 0（帧率限制会钳制曝光）。" << std::endl;
        }
      } else {
        std::cerr << "[HikCamera] WARNING: ExposureTime readback failed, cannot verify exposure."
                  << std::endl;
      }

      const double gain_actual = read_float("Gain", -1.0);
      if (gain_actual >= 0.0) {
        std::cout << "[HikCamera] Gain = " << gain_actual << " dB" << std::endl;
      }

      bool frame_rate_enabled = false;
      if (MV_CC_GetBoolValue(handle_, "AcquisitionFrameRateEnable", &frame_rate_enabled) == MV_OK) {
        std::cout << "[HikCamera] AcquisitionFrameRateEnable = " << (frame_rate_enabled ? "true" : "false");
        if (frame_rate_enabled) {
          const double fps_set = read_float("AcquisitionFrameRate", -1.0);
          if (fps_set > 0.0) std::cout << ", target fps = " << fps_set;
        }
        const double fps_result = read_float("ResultingFrameRate", -1.0);
        if (fps_result > 0.0) std::cout << ", resulting fps = " << fps_result;
        std::cout << std::endl;
      }

      if (cfg_.exposure_lock) {
        std::cout << "[HikCamera] Exposure locked: 运行期 ↑/↓ 不会改变曝光（camera.exposure_lock=true）"
                  << std::endl;
      }

      ret = MV_CC_StartGrabbing(handle_);
      if (ret != MV_OK) {
        std::cerr << "[HikCamera] StartGrabbing failed: 0x" << std::hex << ret << std::dec << std::endl;
        MV_CC_CloseDevice(handle_);
        MV_CC_DestroyHandle(handle_);
        handle_ = nullptr;
        return;
      }
    }

    capture_thread_ = std::thread([this] {
      std::cout << "[HikCamera] Capture thread started (output=BGR8_Packed)." << std::endl;
      capturing_.store(true);

      MV_FRAME_OUT raw{};
      MV_CC_PIXEL_CONVERT_PARAM cvt{};

      while (!capture_quit_.load()) {
        unsigned int r = MV_CC_GetImageBuffer(handle_, &raw, 200);
        if (r != MV_OK) {
          if (capture_quit_.load()) break;
          std::cerr << "[HikCamera] GetImageBuffer failed: 0x" << std::hex << r << std::dec << std::endl;
          break;
        }

        auto ts = Clock::now();
        cv::Mat bgr_img(raw.stFrameInfo.nHeight, raw.stFrameInfo.nWidth, CV_8UC3);

        // 使用官方 SDK 直接转 BGR8_Packed：杜绝手写 Bayer 映射红蓝反转，并统一 OpenCV 通道约定
        cvt.nWidth = raw.stFrameInfo.nWidth;
        cvt.nHeight = raw.stFrameInfo.nHeight;
        cvt.pSrcData = raw.pBufAddr;
        cvt.nSrcDataLen = raw.stFrameInfo.nFrameLen;
        cvt.enSrcPixelType = raw.stFrameInfo.enPixelType;
        cvt.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
        cvt.pDstBuffer = bgr_img.data;
        cvt.nDstBufferSize = static_cast<unsigned int>(bgr_img.total() * bgr_img.elemSize());

        unsigned int cvt_ret = MV_CC_ConvertPixelType(handle_, &cvt);
        MV_CC_FreeImageBuffer(handle_, &raw);

        if (cvt_ret != MV_OK) {
          std::cerr << "[HikCamera] ConvertPixelType failed: 0x" << std::hex << cvt_ret << std::dec << std::endl;
          continue;
        }

        mailbox_.push(std::move(bgr_img), ts);
      }

      capturing_.store(false);
      std::cout << "[HikCamera] Capture thread stopped." << std::endl;
    });
  }

  void capture_stop()
  {
    capture_quit_.store(true);
    if (capture_thread_.joinable()) {
      capture_thread_.join();
    }

    std::lock_guard<std::mutex> lock(handle_mtx_);
    if (handle_) {
      MV_CC_StopGrabbing(handle_);
      MV_CC_CloseDevice(handle_);
      MV_CC_DestroyHandle(handle_);
      handle_ = nullptr;
    }
  }

  void parse_vid_pid(const std::string & vid_pid)
  {
    auto pos = vid_pid.find(':');
    if (pos == std::string::npos) return;
    try {
      vid_ = std::stoi(vid_pid.substr(0, pos), nullptr, 16);
      pid_ = std::stoi(vid_pid.substr(pos + 1), nullptr, 16);
    } catch (...) {
      vid_ = -1;
      pid_ = -1;
    }
  }

  void reset_usb() const
  {
#ifdef DART_HAS_LIBUSB
    if (!libusb_ready_ || vid_ < 0 || pid_ < 0) return;
    libusb_device_handle * dev = libusb_open_device_with_vid_pid(nullptr, vid_, pid_);
    if (!dev) return;
    if (libusb_reset_device(dev) == 0) {
      std::cout << "[HikCamera] USB device reset succeeded." << std::endl;
    }
    libusb_close(dev);
#endif
  }

  CameraConfig cfg_;
  std::atomic<double> exposure_ms_{46.0};

  std::mutex handle_mtx_;
  void * handle_ = nullptr;

  std::thread daemon_thread_;
  std::thread capture_thread_;
  std::atomic<bool> daemon_quit_{false};
  std::atomic<bool> capture_quit_{false};
  std::atomic<bool> capturing_{false};

  LatestFrameMailbox mailbox_;
  int vid_ = -1;
  int pid_ = -1;
  bool libusb_ready_ = false;
};
#endif  // DART_HAS_HIKROBOT

}  // namespace

CameraConfig load_camera_config(const std::string & camera_yaml_path)
{
  YAML::Node root = YAML::LoadFile(camera_yaml_path);
  CameraConfig cfg;
  if (root["camera"]) {
    auto node = root["camera"];
    if (node["source"]) cfg.source = node["source"].as<std::string>();
    if (node["video_path"]) cfg.video_path = node["video_path"].as<std::string>();
    if (node["loop_video"]) cfg.loop_video = node["loop_video"].as<bool>();
    if (node["exposure_ms"]) cfg.exposure_ms = node["exposure_ms"].as<double>();
    if (node["gain"]) cfg.gain = node["gain"].as<double>();
    if (node["frame_rate"]) cfg.frame_rate = node["frame_rate"].as<double>();
    if (node["vid_pid"]) cfg.vid_pid = node["vid_pid"].as<std::string>();
    if (node["balance_white_mode"]) cfg.balance_white_mode = node["balance_white_mode"].as<std::string>();
    if (node["exposure_lock"]) cfg.exposure_lock = node["exposure_lock"].as<bool>();
  }
  return cfg;
}

std::unique_ptr<CameraSource> create_camera_source(const CameraConfig & cfg)
{
  if (cfg.source == "hikrobot") {
#ifdef DART_HAS_HIKROBOT
    return std::make_unique<HikCamera>(cfg);
#else
    throw std::runtime_error(
      "[Camera] source='hikrobot' requested, but dart_vision was built without Hikrobot MVS SDK. "
      "Use --video <path> or --image <path> for offline testing, or build on Ubuntu with MVS SDK.");
#endif
  }
  if (cfg.source == "video" || cfg.source == "image") {
    return std::make_unique<VideoOrImageCamera>(cfg);
  }
  throw std::runtime_error("[Camera] Unknown camera.source: " + cfg.source);
}

}  // namespace dart_vision