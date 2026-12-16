// 绿灯曝光扫描：在真实相机上逐档改曝光，跑项目同一份 GuideLightDetector，
// 统计「命中率 / 质心抖动 / 面积 / 过曝比例 / 出帧率」，用来确定
// 「绿灯还能精确识别的最低曝光」——换靶、换距离、换镜头后都该重跑一次。
//
// 用法（先 pkill -x MVS，否则相机被 MVS 独占）：
//   ./build/green_exposure_sweep                        # 默认档位扫描
//   ./build/green_exposure_sweep 24000 20000 18000      # 指定档位（µs）
//   ./build/green_exposure_sweep --frames 150           # 每档取多少帧（默认 60）
//   ./build/green_exposure_sweep --detector config/detector.yaml
//
// 判据：命中率 100% 且质心抖动 <= 1 px 视为「可精确识别」；抖动突然放大到几十像素，
// 说明绿灯亮核跌破了过曝融合判据（bright_core_thresh），这时帧率再高也不能用。
// 结束时会恢复 1440×1080 / 原有曝光并退出。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "MvCameraControl.h"
#include "dart_vision/guide_light_detector.hpp"

namespace
{

struct Options
{
  std::vector<double> exposures_us{33000, 25000, 20000, 18500, 18000, 17500, 17000, 16000, 12000, 10000};
  int frames = 60;
  std::string detector_yaml = "config/detector.yaml";
};

struct Result
{
  double exposure_us = 0.0;
  double fps = 0.0;
  int hits = 0;
  int got = 0;
  double area = 0.0;
  double score = 0.0;
  double sat_ratio = 0.0;
  double jitter_px = 0.0;
  bool stable = false;
};

Options parse_args(int argc, char ** argv)
{
  Options opt;
  bool custom_exposures = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--frames" && i + 1 < argc) {
      opt.frames = std::max(10, std::atoi(argv[++i]));
    } else if (arg == "--detector" && i + 1 < argc) {
      opt.detector_yaml = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      std::printf(
        "usage: green_exposure_sweep [exposure_us ...] [--frames N] [--detector path]\n"
        "  默认扫描 33000 25000 20000 18500 18000 17500 17000 16000 12000 10000 µs\n"
        "  运行前必须退出 MVS（pkill -x MVS），否则相机被独占\n");
      std::exit(0);
    } else {
      // 位置参数 = 曝光档位；与 --frames/--detector 可以任意穿插
      const double v = std::atof(arg.c_str());
      if (v > 0.0) {
        if (!custom_exposures) {
          opt.exposures_us.clear();  // 第一次出现位置参数时丢掉默认档位表
          custom_exposures = true;
        }
        opt.exposures_us.push_back(v);
      } else {
        std::fprintf(stderr, "忽略无法识别的参数: %s\n", arg.c_str());
      }
    }
  }
  if (custom_exposures) {
    std::sort(opt.exposures_us.begin(), opt.exposures_us.end(), std::greater<double>());
    opt.exposures_us.erase(std::unique(opt.exposures_us.begin(), opt.exposures_us.end()), opt.exposures_us.end());
  } else {
    std::sort(opt.exposures_us.begin(), opt.exposures_us.end(), std::greater<double>());
  }
  return opt;
}

// 抓 frames 帧，逐帧跑绿灯检测；只有「连续命中」的帧计入质心统计
Result sweep_one(void * cam, const Options & opt, dart_vision::GuideLightDetector & detector, double exposure_us,
                 const std::string & save_dir)
{
  Result res;
  res.exposure_us = exposure_us;
  MV_CC_SetFloatValue(cam, "ExposureTime", static_cast<float>(exposure_us));
  MV_CC_StartGrabbing(cam);

  std::vector<cv::Point2f> centers;
  double area_sum = 0.0, score_sum = 0.0, sat_sum = 0.0;
  cv::Mat annotated;

  for (int i = 0; i < opt.frames; ++i) {
    MV_FRAME_OUT raw{};
    if (MV_CC_GetImageBuffer(cam, &raw, 1000) != MV_OK) break;

    cv::Mat bgr(raw.stFrameInfo.nHeight, raw.stFrameInfo.nWidth, CV_8UC3);
    MV_CC_PIXEL_CONVERT_PARAM cvt{};
    cvt.nWidth = raw.stFrameInfo.nWidth;
    cvt.nHeight = raw.stFrameInfo.nHeight;
    cvt.pSrcData = raw.pBufAddr;
    cvt.nSrcDataLen = raw.stFrameInfo.nFrameLen;
    cvt.enSrcPixelType = raw.stFrameInfo.enPixelType;
    cvt.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
    cvt.pDstBuffer = bgr.data;
    cvt.nDstBufferSize = static_cast<unsigned int>(bgr.total() * bgr.elemSize());
    const bool converted = MV_CC_ConvertPixelType(cam, &cvt) == MV_OK;
    MV_CC_FreeImageBuffer(cam, &raw);
    if (!converted) continue;

    // 前 3 帧只用来预热检测器的时序跟踪（track_min_hits），不计入命中率统计
    const bool warmup = i < 3;
    if (!warmup) ++res.got;

    cv::Mat green;
    cv::extractChannel(bgr, green, 1);
    sat_sum += static_cast<double>(cv::countNonZero(green >= 250)) / static_cast<double>(green.total());

    const auto lights = detector.detect(bgr);
    if (warmup) continue;
    if (!lights.empty()) {
      ++res.hits;
      area_sum += lights.front().area;
      score_sum += lights.front().score;
      centers.push_back(lights.front().center);
      if (annotated.empty()) {
        annotated = bgr.clone();
        cv::rectangle(annotated, lights.front().bbox, cv::Scalar(0, 255, 0), 2);
      }
    }
    if (annotated.empty() && i == 3) annotated = bgr.clone();
  }
  MV_CC_StopGrabbing(cam);

  MVCC_FLOATVALUE rf{};
  res.fps = MV_CC_GetFloatValue(cam, "ResultingFrameRate", &rf) == MV_OK ? rf.fCurValue : -1.0;
  res.area = res.hits ? area_sum / res.hits : 0.0;
  res.score = res.hits ? score_sum / res.hits : 0.0;
  res.sat_ratio = res.got ? 100.0 * sat_sum / res.got : 0.0;

  if (centers.size() >= 2) {
    double cx = 0.0, cy = 0.0;
    for (const auto & p : centers) { cx += p.x; cy += p.y; }
    cx /= static_cast<double>(centers.size());
    cy /= static_cast<double>(centers.size());
    double var = 0.0;
    for (const auto & p : centers) {
      var += (p.x - cx) * (p.x - cx) + (p.y - cy) * (p.y - cy);
    }
    res.jitter_px = std::sqrt(var / static_cast<double>(centers.size()));
  }
  res.stable = res.got > 0 && res.hits == res.got && res.jitter_px <= 1.0;

  if (!annotated.empty() && !save_dir.empty()) {
    char path[512];
    std::snprintf(path, sizeof(path), "%s/exp_%05.0f.png", save_dir.c_str(), exposure_us);
    cv::imwrite(path, annotated);
  }
  return res;
}

}  // namespace

int main(int argc, char ** argv)
{
  const Options opt = parse_args(argc, argv);

  dart_vision::GuideLightDetector detector(opt.detector_yaml);
  if (!detector.enabled()) {
    std::fprintf(stderr, "guide_light 在 %s 里被禁用，无法扫描\n", opt.detector_yaml.c_str());
    return 1;
  }

  MV_CC_DEVICE_INFO_LIST devices{};
  if (MV_CC_EnumDevices(MV_USB_DEVICE, &devices) != MV_OK || devices.nDeviceNum == 0) {
    std::fprintf(stderr, "未发现海康 USB 相机\n");
    return 1;
  }
  void * cam = nullptr;
  MV_CC_CreateHandle(&cam, devices.pDeviceInfo[0]);
  if (MV_CC_OpenDevice(cam) != MV_OK) {
    std::fprintf(stderr, "打开相机失败：MVS 是否正在预览并独占设备？先 pkill -x MVS\n");
    return 1;
  }

  // 统一基线：手动曝光/增益、关闭触发与帧率上限（固定 frame_rate 会反钳曝光）
  MV_CC_SetEnumValue(cam, "TriggerMode", 0);
  MV_CC_SetBoolValue(cam, "AcquisitionFrameRateEnable", false);
  MV_CC_SetEnumValue(cam, "ExposureAuto", 0);
  MV_CC_SetEnumValue(cam, "GainAuto", 0);
  MV_CC_SetFloatValue(cam, "Gain", 6.0f);

  MVCC_INTVALUE width{}, height{};
  MV_CC_GetIntValue(cam, "Width", &width);
  MV_CC_GetIntValue(cam, "Height", &height);
  MVCC_FLOATVALUE original_exposure{};
  MV_CC_GetFloatValue(cam, "ExposureTime", &original_exposure);

  std::printf("相机 %dx%d，每档 %d 帧，判据：命中率 100%% + 质心抖动 <= 1 px + 面积 >= 最亮档的 25%%\n\n",
              width.nCurValue, height.nCurValue, opt.frames);
  std::printf("%10s %9s %9s %10s %7s %7s %9s %s\n",
              "exp_us", "fps", "hits", "area", "score", "sat%", "jitter", "verdict");

  double lowest_stable = 0.0;
  double ref_area = 0.0;  // 最亮档的检测面积，用来识别「只剩一小块反光」的假命中
  for (const double us : opt.exposures_us) {
    const Result r = sweep_one(cam, opt, detector, us, std::string());
    if (ref_area <= 0.0 && r.hits == r.got && r.area > 0.0) ref_area = r.area;
    const bool area_ok = ref_area <= 0.0 || r.area >= 0.25 * ref_area;
    const bool stable = r.hits == r.got && r.jitter_px <= 1.0 && area_ok;
    std::printf("%10.0f %9.2f %4d/%-4d %10.1f %7.2f %7.2f %7.2fpx  %s\n",
                r.exposure_us, r.fps, r.hits, r.got, r.area, r.score, r.sat_ratio, r.jitter_px,
                stable ? "OK"
                       : (r.hits == 0 ? "MISS" : (r.hits < r.got ? "MISS-FRAMES" : (area_ok ? "JITTER" : "TOO-SMALL"))));
    if (stable && (lowest_stable == 0.0 || us < lowest_stable)) lowest_stable = us;
  }

  // 恢复原状，避免把相机留在扫描的最后一档
  MV_CC_SetFloatValue(cam, "ExposureTime", original_exposure.fCurValue);
  MV_CC_CloseDevice(cam);
  MV_CC_DestroyHandle(cam);

  if (lowest_stable > 0.0) {
    std::printf("\n最低稳定曝光：%.0f µs（≈%.1f fps）；建议实际配置再留 3%% 余量 → %.0f µs\n",
                lowest_stable, 1e6 / (lowest_stable + 170.0), lowest_stable * 1.03);
  } else {
    std::printf("\n扫描档位里没有稳定工作的曝光，检查绿灯是否在视野内/是否被遮挡\n");
  }
  std::printf("已恢复曝光 %.0f µs\n", original_exposure.fCurValue);
  return 0;
}