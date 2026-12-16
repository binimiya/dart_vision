#!/usr/bin/env bash
# 在 NUC（Ubuntu 22.04）上编译 dart_vision，含绿灯 YOLO 分支。
# 用法：bash scripts/build_on_nuc.sh [build 目录，默认 build]
set -euo pipefail

cd "$(dirname "$0")/.."
BUILD_DIR="${1:-build}"

echo "==> 1/4 检查依赖"
for pkg in cmake g++; do
  command -v "$pkg" >/dev/null || { echo "缺少 $pkg，请 apt install build-essential cmake"; exit 1; }
done
for hdr in /usr/include/opencv4/opencv2/core.hpp; do
  [ -e "$hdr" ] || { echo "缺少 OpenCV 开发包：sudo apt install libopencv-dev"; exit 1; }
done
[ -e /usr/include/yaml-cpp/yaml.h ] || { echo "缺少 yaml-cpp：sudo apt install libyaml-cpp-dev"; exit 1; }

echo "==> 2/4 定位 OpenVINO"
if [ -n "${OpenVINO_DIR:-}" ]; then
  echo "    使用环境变量 OpenVINO_DIR=$OpenVINO_DIR"
elif ls /opt/intel/openvino*/setupvars.sh >/dev/null 2>&1; then
  OV_SETUP=$(ls /opt/intel/openvino*/setupvars.sh | head -1)
  echo "    source $OV_SETUP"
  # shellcheck disable=SC1090
  source "$OV_SETUP"
else
  echo "⚠️  未找到 /opt/intel/openvino*/setupvars.sh"
  echo "    CMake 会把 yolo_engine 编成 stub，绿灯 YOLO 与装甲板 YOLO 都不可用！"
  echo "    若 OpenVINO 装在别处：export OpenVINO_DIR=/path/to/runtime/cmake 后重跑"
fi

echo "==> 3/4 cmake 配置（$BUILD_DIR）"
mkdir -p "$BUILD_DIR"
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release

echo "==> 4/4 编译"
cmake --build "$BUILD_DIR" -j"$(nproc)"

echo
echo "✅ 编译完成：$BUILD_DIR/dart_vision"
echo "   自检（会打印 GreenYOLO: ON 才算接上）："
echo "   $BUILD_DIR/dart_vision --no-gui --video video/video_20261130_201016.mp4"