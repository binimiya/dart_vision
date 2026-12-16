// -----------------------------------------------------------------------------
// camera_setup —— 海康相机参数巡检 / 曝光固化工具（在 NUC 上使用，需先关闭 MVS 客户端）
//
// 背景：2026-12-15 把镖架相机曝光固定为 46000 µs（46 ms，与 MVS 实测画面一致）。
//       dart_vision 每次启动都会按 config/camera.yaml 写入该曝光；本工具用于
//       ① 巡检相机当前真实参数（ExposureTime / 增益 / 帧率 / 自动曝光状态 / 用户集）；
//       ② 把 46 ms 这组参数写进相机的 UserSet1 并设为上电默认集，
//          这样相机重新上电后 MVS、dart_vision、标定工具打开时都是 46 ms。
//
// 用法（先保证 MVS 已退出，否则设备被独占，OpenDevice 会失败）：
//   ./build/camera_setup                         # 只看当前参数
//   ./build/camera_setup --apply                 # 按 camera.yaml 写入曝光等参数
//   ./build/camera_setup --apply --save          # 写入并固化到 UserSet1（设为上电默认）
//   ./build/camera_setup --restore-default       # 恢复出厂用户集（需要回退时用）
// -----------------------------------------------------------------------------
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

#include "MvCameraControl.h"

#include "dart_vision/camera_source.hpp"

namespace
{

void hex_line(unsigned int ret, const char * what)
{
  std::cerr << "  [FAIL] " << what << " (0x" << std::hex << ret << std::dec << ")" << std::endl;
}

std::string enum_symbol(void * h, const char * key, unsigned int value)
{
  MVCC_ENUMENTRY entry{};
  entry.nValue = value;
  if (MV_CC_GetEnumEntrySymbolic(h, key, &entry) == MV_OK) {
    return std::string(entry.chSymbolic);
  }
  return "?";
}

void show_enum(void * h, const char * key)
{
  MVCC_ENUMVALUE ev{};
  if (MV_CC_GetEnumValue(h, key, &ev) != MV_OK) {
    std::cout << std::left << std::setw(28) << key << " : <不支持>" << std::endl;
    return;
  }
  std::cout << std::left << std::setw(28) << key << " : " << ev.nCurValue << " ("
            << enum_symbol(h, key, ev.nCurValue) << ")  [支持: ";
  for (unsigned int i = 0; i < ev.nSupportedNum && i < 8; ++i) {
    if (i) std::cout << ", ";
    std::cout << ev.nSupportValue[i] << "=" << enum_symbol(h, key, ev.nSupportValue[i]);
  }
  std::cout << "]" << std::endl;
}

void show_float(void * h, const char * key, const char * unit)
{
  MVCC_FLOATVALUE v{};
  if (MV_CC_GetFloatValue(h, key, &v) != MV_OK) {
    std::cout << std::left << std::setw(28) << key << " : <不支持>" << std::endl;
    return;
  }
  std::cout << std::left << std::setw(28) << key << " : " << v.fCurValue << " " << unit
            << "  [范围 " << v.fMin << " ~ " << v.fMax << " " << unit << "]" << std::endl;
}

void show_bool(void * h, const char * key)
{
  bool value = false;
  if (MV_CC_GetBoolValue(h, key, &value) != MV_OK) {
    std::cout << std::left << std::setw(28) << key << " : <不支持>" << std::endl;
    return;
  }
  std::cout << std::left << std::setw(28) << key << " : " << (value ? "true" : "false") << std::endl;
}

bool set_enum_by_string(void * h, const char * key, const char * value)
{
  unsigned int ret = MV_CC_SetEnumValueByString(h, key, value);
  if (ret != MV_OK) {
    hex_line(ret, (std::string(key) + " = " + value).c_str());
    return false;
  }
  return true;
}

bool set_enum(void * h, const char * key, unsigned int value)
{
  unsigned int ret = MV_CC_SetEnumValue(h, key, value);
  if (ret != MV_OK) {
    hex_line(ret, key);
    return false;
  }
  return true;
}

bool set_float(void * h, const char * key, float value)
{
  unsigned int ret = MV_CC_SetFloatValue(h, key, value);
  if (ret != MV_OK) {
    hex_line(ret, key);
    return false;
  }
  return true;
}

void show_camera(void * h)
{
  std::cout << "=== 相机当前参数 ===" << std::endl;
  show_float(h, "ExposureTime", "us");
  show_enum(h, "ExposureAuto");
  show_float(h, "Gain", "dB");
  show_enum(h, "GainAuto");
  show_enum(h, "TriggerMode");
  show_enum(h, "BalanceWhiteAuto");
  show_bool(h, "AcquisitionFrameRateEnable");
  show_float(h, "AcquisitionFrameRate", "fps");
  show_float(h, "ResultingFrameRate", "fps");
  show_enum(h, "UserSetSelector");
  show_enum(h, "UserSetDefault");
}

// 把 config/camera.yaml 的参数写进相机（与 dart_vision 启动时的初始化顺序一致）
void apply_config(void * h, const dart_vision::CameraConfig & cfg)
{
  std::cout << "=== 写入参数 ===" << std::endl;
  std::cout << "  目标曝光 = " << cfg.exposure_ms << " ms (" << cfg.exposure_ms * 1000.0 << " us)"
            << ", 增益 = " << cfg.gain << " dB"
            << ", frame_rate = " << cfg.frame_rate << " (0=不限制)" << std::endl;

  set_enum(h, "TriggerMode", MV_TRIGGER_MODE_OFF);

  if (cfg.balance_white_mode == "continuous") {
    set_enum(h, "BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS);
  } else if (cfg.balance_white_mode == "once") {
    set_enum(h, "BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_ONCE);
  } else {
    set_enum(h, "BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_OFF);
  }

  if (cfg.frame_rate > 0.0) {
    MV_CC_SetBoolValue(h, "AcquisitionFrameRateEnable", true);
    set_float(h, "AcquisitionFrameRate", static_cast<float>(cfg.frame_rate));
  } else if (MV_CC_SetBoolValue(h, "AcquisitionFrameRateEnable", false) != MV_OK) {
    std::cerr << "  [WARN] 关闭 AcquisitionFrameRateEnable 失败，曝光可能被帧率钳制" << std::endl;
  }

  set_enum(h, "ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF);
  set_enum(h, "GainAuto", MV_GAIN_MODE_OFF);
  set_float(h, "ExposureTime", static_cast<float>(cfg.exposure_ms * 1000.0));
  set_float(h, "Gain", static_cast<float>(cfg.gain));

  std::cout << "=== 写入后回读 ===" << std::endl;
  show_float(h, "ExposureTime", "us");
  show_float(h, "Gain", "dB");
  show_bool(h, "AcquisitionFrameRateEnable");
  show_float(h, "ResultingFrameRate", "fps");
}

// 把当前参数保存到 UserSet1，并设为上电默认用户集
bool save_user_set(void * h)
{
  std::cout << "=== 保存到 UserSet1 并设为上电默认 ===" << std::endl;
  if (!set_enum_by_string(h, "UserSetSelector", "UserSet1")) {
    std::cerr << "  相机不支持 UserSetSelector=UserSet1，无法固化（dart_vision 仍会每次启动写入曝光）"
              << std::endl;
    return false;
  }
  unsigned int ret = MV_CC_SetCommandValue(h, "UserSetSave");
  if (ret != MV_OK) {
    hex_line(ret, "UserSetSave");
    return false;
  }
  bool saved = true;
  if (!set_enum_by_string(h, "UserSetDefault", "UserSet1")) {
    std::cerr << "  [WARN] UserSetDefault=UserSet1 设置失败（相机可能不支持该节点，"
              << "上电默认集不会改变，但 UserSet1 已保存）" << std::endl;
    saved = false;
  }
  std::cout << "=== 保存后回读 ===" << std::endl;
  show_enum(h, "UserSetSelector");
  show_enum(h, "UserSetDefault");
  return saved;
}

// 恢复出厂用户集（回退用）
bool restore_default(void * h)
{
  std::cout << "=== 恢复出厂用户集 Default ===" << std::endl;
  if (!set_enum_by_string(h, "UserSetSelector", "Default")) return false;
  unsigned int ret = MV_CC_SetCommandValue(h, "UserSetLoad");
  if (ret != MV_OK) {
    hex_line(ret, "UserSetLoad");
    return false;
  }
  set_enum_by_string(h, "UserSetDefault", "Default");
  show_enum(h, "UserSetSelector");
  show_float(h, "ExposureTime", "us");
  return true;
}

void usage(const char * prog)
{
  std::cout
    << "Usage: " << prog << " [options]\n"
    << "  --camera-config <path>  相机配置文件（默认 config/camera.yaml）\n"
    << "  --show                  只打印相机当前参数（默认动作）\n"
    << "  --apply                 按 camera.yaml 写入曝光/增益/帧率/白平衡\n"
    << "  --save                  写入后保存到 UserSet1 并设为上电默认用户集\n"
    << "  --restore-default       恢复出厂用户集（回退用）\n"
    << "  -h, --help              显示帮助\n";
}

}  // namespace

int main(int argc, char ** argv)
{
  std::string camera_yaml = "config/camera.yaml";
  bool do_apply = false;
  bool do_save = false;
  bool do_restore = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      usage(argv[0]);
      return 0;
    } else if (arg == "--camera-config" && i + 1 < argc) {
      camera_yaml = argv[++i];
    } else if (arg == "--apply") {
      do_apply = true;
    } else if (arg == "--save") {
      do_save = true;
    } else if (arg == "--restore-default") {
      do_restore = true;
    } else if (arg == "--show") {
      // 默认动作
    } else {
      std::cerr << "Unknown argument: " << arg << std::endl;
      usage(argv[0]);
      return 1;
    }
  }

  dart_vision::CameraConfig cfg;
  try {
    cfg = dart_vision::load_camera_config(camera_yaml);
  } catch (const std::exception & e) {
    std::cerr << "[camera_setup] 读取相机配置失败: " << e.what() << std::endl;
    return 1;
  }

  MV_CC_DEVICE_INFO_LIST device_list{};
  unsigned int ret = MV_CC_EnumDevices(MV_USB_DEVICE, &device_list);
  if (ret != MV_OK || device_list.nDeviceNum == 0) {
    std::cerr << "[camera_setup] 未找到海康 USB 相机 (ret=0x" << std::hex << ret << std::dec
              << ")。若 MVS 客户端正在预览，请先退出 MVS（设备被独占）。" << std::endl;
    return 1;
  }

  void * handle = nullptr;
  ret = MV_CC_CreateHandle(&handle, device_list.pDeviceInfo[0]);
  if (ret != MV_OK) {
    std::cerr << "[camera_setup] CreateHandle 失败 (0x" << std::hex << ret << std::dec << ")" << std::endl;
    return 1;
  }

  ret = MV_CC_OpenDevice(handle);
  if (ret != MV_OK) {
    std::cerr << "[camera_setup] OpenDevice 失败 (0x" << std::hex << ret << std::dec
              << ")。MVS 客户端可能仍占用相机，请先关闭 MVS 预览。" << std::endl;
    MV_CC_DestroyHandle(handle);
    return 1;
  }

  const auto * info = device_list.pDeviceInfo[0];
  std::cout << "设备: " << info->SpecialInfo.stUsb3VInfo.chModelName
            << "  序列号: " << info->SpecialInfo.stUsb3VInfo.chSerialNumber << std::endl;

  show_camera(handle);

  if (do_apply) apply_config(handle, cfg);
  if (do_save) save_user_set(handle);
  if (do_restore) restore_default(handle);

  if (do_apply || do_save || do_restore) {
    std::cout << "=== 最终状态 ===" << std::endl;
    show_camera(handle);
  }

  MV_CC_CloseDevice(handle);
  MV_CC_DestroyHandle(handle);
  return 0;
}