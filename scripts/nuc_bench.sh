#!/usr/bin/env bash
# ==============================================================================
# nuc_bench.sh —— 在小电脑（NUC）上跑 10 分钟，判定「165 fps 能不能保住」以及
#                 「B 方案（异步检测线程）值不值得做」。
#
# 为什么需要它：同步代码下相机 165 fps 出帧、主循环被推理卡在 ~45 fps，
# 多余帧直接丢掉。光看「没崩」是假稳定，必须同时看五个指标：
#   1) 相机真实出帧率与 USB 丢帧      2) 主循环处理帧率
#   3) 丢帧/超时警告                  4) 热降频趋势
#   5) 绿灯命中率
#
# 用法：
#   bash scripts/nuc_bench.sh                 # 默认跑 600 s
#   bash scripts/nuc_bench.sh --seconds 120   # 快速冒烟
#   bash scripts/nuc_bench.sh --min-cam-fps 150 --min-loop-fps 45
#
# 产物：bench_out/<时间戳>/{run.log,cpu.csv,summary.txt}
# ==============================================================================
set -u

SECONDS_RUN=600
MIN_CAM_FPS=150
MIN_LOOP_FPS=45
THERMAL_KEEP_RATIO=85
BIN="./build/dart_vision"
OUTROOT="bench_out"
EXTRA_ARGS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --seconds)      SECONDS_RUN="$2"; shift 2 ;;
    --min-cam-fps)  MIN_CAM_FPS="$2"; shift 2 ;;
    --min-loop-fps) MIN_LOOP_FPS="$2"; shift 2 ;;
    --bin)          BIN="$2"; shift 2 ;;
    --outroot)      OUTROOT="$2"; shift 2 ;;
    --tag)          EXTRA_ARGS="$EXTRA_ARGS --tag $2"; shift 2 ;;
    -h|--help)      sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "未知参数: $1（--help 看用法）"; exit 2 ;;
  esac
done

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$OUTROOT/$STAMP"
LOG="$OUT/run.log"
CPUCSV="$OUT/cpu.csv"
SUMMARY="$OUT/summary.txt"

die() { echo "[bench] $*" >&2; exit 1; }

# ---------------------------------------------------------------- 前置检查
[ -x "$BIN" ] || die "找不到可执行文件: $BIN（先 bash scripts/build_on_nuc.sh）"
command -v awk >/dev/null || die "缺少 awk"

if pgrep -x MVS >/dev/null 2>&1; then
  die "MVS 正在运行，相机会被独占。先关闭 MVS（pkill -x MVS）再重试。"
fi

# OpenVINO 运行时环境（IR 推理需要）
if ! ldconfig -p 2>/dev/null | grep -q openvino; then
  for sv in /opt/intel/openvino*/setupvars.sh; do
    [ -r "$sv" ] && { echo "[bench] source $sv"; . "$sv"; break; }
  done
fi

mkdir -p "$OUT" || die "无法创建输出目录: $OUT"

echo "[bench] 输出目录: $OUT"
echo "[bench] 运行 ${SECONDS_RUN}s，可执行文件: $BIN"

# ---------------------------------------------------------------- 启动被测程序
"$BIN" --no-gui $EXTRA_ARGS >"$LOG" 2>&1 &
APP_PID=$!
echo "[bench] 进程 PID=$APP_PID，开始采样…"

cleanup() {
  kill -TERM "$APP_PID" 2>/dev/null
  sleep 1
  kill -KILL "$APP_PID" 2>/dev/null
  wait "$APP_PID" 2>/dev/null
}
trap cleanup EXIT INT TERM

# 采样：每 5 s 记一次 P-core 最高频率 + 已打印日志行数（日志增长 = 处理帧数）
echo "t_s,max_mhz,log_lines" >"$CPUCSV"
t=0
while [ "$t" -lt "$SECONDS_RUN" ]; do
  if ! kill -0 "$APP_PID" 2>/dev/null; then
    echo "[bench] 进程提前退出，见 $LOG" >&2
    break
  fi
  MHZ="$(awk -F': ' '/cpu MHz/{print $2}' /proc/cpuinfo 2>/dev/null | sort -n | tail -1)"
  if [ -z "${MHZ:-}" ]; then
    # 部分内核的 /proc/cpuinfo 不再提供 cpu MHz，退回 cpufreq（kHz）
    MHZ="$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null \
           | sort -n | tail -1 | awk '{printf "%.0f", $1 / 1000}')"
  fi
  LINES="$(wc -l <"$LOG" 2>/dev/null || echo 0)"
  echo "$t,${MHZ:-0},$LINES" >>"$CPUCSV"
  sleep 5
  t=$((t + 5))
done

[ -s "$LOG" ] || die "日志为空，程序可能启动失败"

# ---------------------------------------------------------------- 解析
awk -F, -v out="$SUMMARY" -v mincam="$MIN_CAM_FPS" -v minloop="$MIN_LOOP_FPS" \
    -v keep="$THERMAL_KEEP_RATIO" -v secs="$SECONDS_RUN" -v logfile="$LOG" -v csv="$CPUCSV" '
BEGIN {
  nfps = 0; found = 0; total = 0
  minfps = 1e9; maxfps = 0; sumfps = 0
  cam_fps = 0
}
{
  # 相机回读帧率："resulting fps = 165.9"
  if (cam_fps == 0 && match($0, /resulting fps = [0-9.]+/)) {
    s = substr($0, RSTART, RLENGTH); sub(/.*= /, "", s); cam_fps = s + 0
  }
  # 主循环帧率："FPS: 45.6"
  if (match($0, /FPS: *[0-9.]+/)) {
    s = substr($0, RSTART, RLENGTH); sub(/.*FPS: */, "", s); f = s + 0
    if (f > 0) {
      sumfps += f; nfps++
      if (f < minfps) minfps = f
      if (f > maxfps) maxfps = f
      fpsv[nfps] = f
    }
  }
  # 绿灯命中
  if (index($0, "LIGHT: ") > 0) {
    total++
    if (index($0, "LIGHT: FOUND") > 0) found++
  }
  if ($0 ~ /GetImageBuffer failed/ || $0 ~ /Stream interrupted/ ||
      $0 ~ /ConvertPixelType failed/ || $0 ~ /buffer full/ ||
      $0 ~ /ExposureTime readback failed/) warns++
}
END {
  printf "===== nuc_bench 结果 =====\n" > out
  printf "运行时长设定 : %d s\n", secs >> out
  printf "相机回读帧率 : %s fps\n", (cam_fps > 0 ? cam_fps : "未读到（看 run.log 的 HikCamera 段）") >> out

  if (nfps > 0) {
    avg = sumfps / nfps
    # 前后 20% 比较，判断是否越跑越慢
    k = int(nfps * 0.2); if (k < 1) k = 1
    s1 = 0; s2 = 0
    for (i = 1; i <= k; i++) s1 += fpsv[i]
    for (i = nfps - k + 1; i <= nfps; i++) s2 += fpsv[i]
    head = s1 / k; tail = s2 / k
    printf "主循环帧率   : 均值 %.1f / 最低 %.1f / 最高 %.1f fps（采样 %d 次）\n", avg, minfps, maxfps, nfps >> out
    printf "帧率趋势     : 开头 %.1f → 结尾 %.1f fps（%+.1f%%）\n", head, tail, (head > 0 ? (tail/head - 1) * 100 : 0) >> out
  } else {
    printf "主循环帧率   : 未解析到 FPS 字段（程序可能没跑起来）\n" >> out
    tail = 0; avg = 0
  }

  if (total > 0)
    printf "绿灯命中率   : %d / %d = %.1f%%\n", found, total, found * 100.0 / total >> out
  else
    printf "绿灯命中率   : 无样本\n" >> out

  printf "异常警告     : %d 条（GetImageBuffer/Stream interrupted/ConvertPixelType/buffer full）\n", warns + 0 >> out

  # 热降频：从 cpu.csv 取首尾 20% 的 P-core 最高频率
  n = 0
  while ((getline line < csv) > 0) {
    split(line, a, ",")
    if (a[2] + 0 > 0) { n++; mhz[n] = a[2] + 0 }
  }
  close(csv)
  if (n >= 4) {
    k = int(n * 0.2); if (k < 1) k = 1
    h = 0; t2 = 0
    for (i = 1; i <= k; i++) h += mhz[i]
    for (i = n - k + 1; i <= n; i++) t2 += mhz[i]
    h /= k; t2 /= k
    ratio = (h > 0 ? t2 / h * 100 : 0)
    have_freq = 1
    printf "P-core 频率  : 开头 %.0f MHz → 结尾 %.0f MHz（保持 %.1f%%）\n", h, t2, ratio >> out
  } else {
    ratio = 0; have_freq = 0
    printf "P-core 频率  : 未采到（/proc/cpuinfo 与 cpufreq 都不可用）→ 热稳定性无法判定\n" >> out
  }

  printf "\n===== 判定 =====\n" >> out
  cam_ok  = (cam_fps >= mincam)
  loop_ok = (nfps > 0 && avg >= minloop)
  warn_ok = (warns + 0 == 0)
  therm_ok = (have_freq ? (ratio >= keep) : 1)

  printf "[%s] 相机出帧   : %s（阈值 ≥ %s fps）\n", (cam_ok ? "OK" : "NG"), (cam_fps > 0 ? cam_fps : "?"), mincam >> out
  printf "[%s] 主循环     : %s（阈值 ≥ %s fps）\n", (loop_ok ? "OK" : "NG"), (nfps > 0 ? sprintf("%.1f", avg) : "?"), minloop >> out
  printf "[%s] 丢帧警告   : %d 条\n", (warn_ok ? "OK" : "NG"), warns + 0 >> out
  if (have_freq)
    printf "[%s] 热稳定性   : 保持 %s%%（阈值 ≥ %s%%）\n", (therm_ok ? "OK" : "NG"), sprintf("%.0f", ratio), keep >> out
  else
    printf "[N/A] 热稳定性   : 未采到频率，需人工用 sensors/turbostat 确认\n" >> out

  printf "\n[结论] " >> out
  if (!cam_ok || !warn_ok) {
    printf "165 fps 保不住（相机/USB 侧先撞墙）→ 不要上 B，改用 A（限帧 60）。\n" >> out
    printf "        先查像素格式是否 BGR8（USB 带宽翻三倍）与 MVS 带宽占用。\n" >> out
  } else if (have_freq && !therm_ok) {
    printf "相机能跑，但出现热降频 → 先解决散热/功耗墙，再谈 B；否则越跑越慢。\n" >> out
  } else {
    printf "165 fps 可以保住 → B 方案（异步线程）有意义，但请先做 INT8，\n" >> out
    printf "        把单帧推理压到 5~6 ms，否则解耦后绿灯也只有 ~60 Hz。\n" >> out
    if (!have_freq)
      printf "        注意：热稳定性没测到，上机前请补一次 sensors/turbostat 观察。\n" >> out
  }
  if (!loop_ok)
    printf "       另：主循环 %.1f fps 偏低，检查 armor.infer_every_n_frames 是否已调到 3。\n", avg >> out

  close(out)
}
' "$LOG"

# ---------------------------------------------------------------- 输出
echo
cat "$SUMMARY"
echo
echo "[bench] 详细日志: $LOG"
echo "[bench] 采频记录: $CPUCSV"