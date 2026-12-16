#!/usr/bin/env bash
# 离线回放：不接相机，用视频/图片验证绿灯 YOLO + OpenCV 融合链路。
# 用法：bash scripts/replay_test.sh [video.mp4 | 图片目录] [build 目录]
set -euo pipefail

cd "$(dirname "$0")/.."
SRC="${1:-video/video_20261130_201016.mp4}"
BUILD_DIR="${2:-build}"
BIN="$BUILD_DIR/dart_vision"

[ -x "$BIN" ] || { echo "未找到 $BIN，先跑 bash scripts/build_on_nuc.sh"; exit 1; }
[ -e "$SRC" ] || { echo "输入不存在：$SRC"; exit 1; }

echo "==> 回放：$SRC"
echo "    网关：HSV 逐帧 + 绿灯 YOLO 事件驱动（配置见 config/detector.yaml 的 guide_light_yolo）"
echo

"$BIN" --no-gui --video "$SRC" 2>&1 | tee replay_$(date +%Y%m%d_%H%M%S).log

echo
echo "==> 结果看点："
echo "  1) 启动横幅里 GreenYOLO: ON（不是 ENABLED but model NOT ready）"
echo "  2) 终端每帧 yaw 数值是否连续、有无长时间空白（= 丢灯）"
echo "  3) 结束后看 replay_*.log 里的丢灯段与耗时"