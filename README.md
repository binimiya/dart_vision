# RoboMaster 飞镖镖架视觉识别系统 (`dart_vision`)

面向 **Intel NUC（Ubuntu 22.04，核显）+ 海康 MV-CS016-10UC（1440×1080）+ 50 mm 工业镜头（MVL-MF5028M-10MPE）** 的轻量化 C++17 镖架视觉工程，零 ROS 2 / CAN / IMU 冗余依赖。

## 核心功能
- **海康工业相机驱动**：基于官方 MVS SDK，强制关闭残留硬触发、默认锁一次白平衡（防绿灯色漂）、SDK 原生输出 `BGR8_Packed`（杜绝红蓝通道反转）、支持断线自动重连与离线视频/图片回放。
- **双目标同时检测并区分输出**：
  - **飞镖引导灯（绿灯）**：传统视觉绿色通道增强（`G - max(R, B)`）+ 抗过曝“白芯+绿晕”融合 + 几何/外环绿色支撑过滤 + 亮度加权亚像素质心；
  - **击打装甲板**：基于 Intel OpenVINO 推理 `assets/yolo26.xml/.bin`（4 角点 INT8 模型）。自动读取模型元数据中的 16 类标签、`pad_value` 与 letterbox 方式，自动兼容端到端 `[1,300,18]` 与原始 `[1,N,C]` 输出；四角点按 TL/TR/BR/BL 排序后用对角线交点求透视中心，角点不可信时回退 bbox 中心。
- **高精度 Yaw 差值解算**：使用标定内参矩阵 $K$ 与畸变系数 $D$ 去畸变，反投影至归一化平面计算 $\Delta\text{yaw} = s \cdot \operatorname{atan2}(x_n, 1.0)$，并对引导灯与装甲板分别做带跳变重置的独立平滑。
- **屏幕与终端实时显示**：OpenCV 调试窗叠加光轴主点准星、双目标分类框及实时 Yaw 差值；终端定时结构化打印；支持快捷键调曝光、看掩码、手动存图与录屏。

---

## 一、在 Ubuntu 22.04（NUC）上编译

### 1. 安装基础依赖（若 NUC 已跑通 `sp_vision_25`，通常已齐备）
```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config libopencv-dev libyaml-cpp-dev libusb-1.0-0-dev
```

### 2. 编译工程
```bash
cd dart_vision
# 如 OpenVINO 安装在自定义路径，可先 source：
# source /opt/intel/openvino_2024.6.0/setupvars.sh

mkdir -p build && cd build
cmake ..
make -j$(nproc)
```
> `CMakeLists.txt` 会自动探测 `/opt/intel/openvino*` 与 `/opt/MVS`（若无 `/opt/MVS` 自动回退到本仓库 `third_party/hikrobot`），并自动写入 `RPATH`，运行通常无需手动 `export LD_LIBRARY_PATH`。

---

## 二、内参标定（回填 `config/camera.yaml`）

1. 将 50 mm 镜头在目标测试距离下对焦清晰，建议光圈略收至 **F4–F5.6** 并拧紧对焦环和光圈锁紧螺丝。
2. 按你的棋盘格规格修改 [config/camera.yaml](config/camera.yaml) 底部的 `calibration` 参数（内角点行列数与单格毫米数）。
3. 采集 20–30 张不同角度/位置的棋盘格图像并标定：
```bash
cd dart_vision
./build/calibrate_camera --capture --camera-config config/camera.yaml --dir calib_imgs
./build/calibrate_camera --calibrate --camera-config config/camera.yaml --dir calib_imgs
```
4. 将终端输出的 `camera_matrix` 和 `distort_coeffs` 复制覆盖到 [config/camera.yaml](config/camera.yaml) 中（50 mm 镜头 + 3.45 μm 像元的合理 `fx, fy` 应在 `14000 ~ 15000` 附近，RMS 误差建议 `< 0.5 px`）。

---

## 三、运行与交互快捷键

### 1. 实机运行（海康相机）
```bash
cd dart_vision
./build/dart_vision
```

### 2. 离线视频 / 单图测试（无需接相机）
```bash
./build/dart_vision --video path/to/test.mp4
./build/dart_vision --image path/to/test.jpg
```

### 3. 无界面模式（SSH 仅看终端 Yaw 输出）
```bash
./build/dart_vision --no-gui
```

### 4. OpenCV 窗口实时快捷键
| 按键 | 功能 |
| :---: | :--- |
| `q` / `Esc` | 退出程序 |
| `↑` / `↓` | 实时增加 / 减小海康相机曝光（步进 `0.5 ms`）；默认被 `camera.exposure_lock` 锁住，现场微调需把 `exposure_lock` 设为 `false` |
| `m` | 显示 / 隐藏引导灯二值分割掩码窗口（用于实时调 `guide_light` 阈值） |
| `s` | 手动抓拍一帧原始图至 `captures/`（绝不自动疯狂存图） |
| `r` | 手动开始 / 停止录屏至 `captures/` |
| `Space` | 暂停 / 恢复画面 |

### 5. 曝光 5000 µs（5 ms）—— 2026-12-17 起的新默认工作点
2026-12-15 起曝光被固化在相机层与代码层，遍历过三档：
46000 µs（46 ms，21.7 fps，与 MVS 原始画面一致）→ 33000 µs（33 ms，30.1 fps）→
**5000 µs（5 ms，当前默认）**。17100 µs 附近是质心跳变的临界点，5 ms 远在其下。

| 曝光 | 出帧（实测上限） | 绿灯命中率 | 质心抖动 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 33000 µs | 30.1 fps | 44/45 | 0.13 px | 旧工作点，3~4 m 测试画面上余量充足 |
| 18000 µs | 55.0 fps | 45/45 | 0.06 px | 曾在 3~4 m 测试距离验证 |
| 5000 µs | ≈165 fps（相机上限 165.9） | 待实机复测 | 待实机复测 | **当前默认**，画面暗一个数量级 |
| 17000 µs | 58.2 fps | 45/45 | 32.5 px | 临界：命中有但质心乱跳，任何距离都不能用 |

> **5 ms 的代价与机会**：
> 画面亮度只有 33 ms 的约 1/6，绿灯亮核面积、`min_area` / 过曝融合 `bright_core_thresh` /
> 外围暗度判据的余量都变小，**首次实机务必看 `[m]` 掩码确认灯还在**，必要时用
> `green_exposure_sweep` 重新扫档；反过来，暗画面更接近 `green_dark_v1` 的训练域（合成 V≈25），
> 绿灯 YOLO 可能反而更稳——这条要靠实机回放验证，别先入为主。
> 另外帧率冲到 ~165 fps 后，装甲板 YOLO（17~26 ms/帧）会成为瓶颈，
> `armor.infer_every_n_frames` 需要从 1 调大（建议 3 起试）。

| 位置 | 设定 | 说明 |
| :---: | :--- | :--- |
| `config/camera.yaml` | `exposure_ms: 5.0` | 每次启动 / 断线重连 / 标定工具都写这个值 |
| `config/camera.yaml` | `frame_rate: 0.0` | 关闭帧率限制，曝光 <6 ms 后由读出上限决定（~165 fps）；设成固定值会反钳曝光 |
| `config/camera.yaml` | `exposure_lock: true` | 锁定曝光，运行期 ↑/↓ 不生效，防止误调后识别亮度漂移 |
| 相机 UserSet1 | 由 `camera_setup --apply --save` 写入 | 设为上电默认用户集，MVS / 任意程序打开相机时初始就是 5 ms |
| `config/detector.yaml` | `armor.infer_every_n_frames: 1` | 5 ms 下主循环远超 YOLO 速度，建议改为 3~5 |
| `config/detector.yaml` | `record.video.fps: 0` | 录制自动跟随实测帧率，别再写死 |

> 曝光与帧率是同一个时间预算：`曝光 + ~0.17 ms 开销 ≈ 1/帧率`。
> 21.7 fps ↔ 46 ms、30 fps ↔ 33 ms、39.7 fps ↔ 24 ms、55 fps ↔ 18 ms。
> 帧率上限实测（全画幅逐档扫描）：18 ms→55.0、10 ms→98.3、5 ms→165.5 fps（相机上限 165.9）。
> **相机 ROI 提不了帧率**：ROI 缩到 320×240，33 ms / 18 ms 档帧率一格不涨 ——
> 全画幅读出+传输只有约 6 ms，完全藏在曝光里；只有曝光 <6 ms（≥160 fps）时 ROI 才有意义。

```bash
# 巡检相机真实参数（ExposureTime / 增益 / 帧率 / 自动曝光 / 用户集）；
# 注意：先退出 MVS 客户端，否则相机被独占，OpenDevice 会失败
./build/camera_setup

# 换到真实距离后：逐档扫曝光，跑的是项目同一份 GuideLightDetector，
# 输出命中率/质心抖动/面积/过曝比例/出帧率，并给出「最低稳定曝光 + 3% 余量」建议
./build/green_exposure_sweep                        # 默认档位 33000…10000 µs
./build/green_exposure_sweep 30000 26000 22000 18000 --frames 150

# 按 camera.yaml 写入 5 ms 曝光等参数，并固化到 UserSet1（设为上电默认）
./build/camera_setup --apply --save

# 需要回退到出厂用户集时
./build/camera_setup --restore-default
```

> 启动日志会打印相机回读值，例如 `[HikCamera] ExposureTime = 5000 us (5 ms)`、
> `AcquisitionFrameRateEnable = false, resulting fps = ~165`，以及
> `ArmorDet : ON (YOLO26), infer every 1 frame(s)`；
> 若被帧率或曝光范围钳制，会打印 `WARNING: requested exposure ... but camera applied ...`。
> `guide_light` 阈值与 `armor.preprocess.brightness_gain: 1.25` 是在 16~33 ms 曝光下标定的，
> 5 ms 下画面亮度只有原来的约 1/6，换靶后必须复核一次
> （装甲板发暗就把 `brightness_gain` 提到 1.6~2.0，绿灯丢就重新扫曝光）。
> 主循环 FPS 现按相机时间戳统计最近 1 秒帧数（旧的 `1/loop_dt` 平滑在双峰耗时时会虚报）。

### 6. YOLO 模型自检 / 预处理对照 / 性能基准（可选）
```bash
cd dart_vision
# 只打印模型元数据（输入尺寸、类别、输出布局、letterbox/pad_value）
./build/yolo_probe --model=assets/yolo26.xml

# 用视频同时对比“居中 letterbox”与“左上角 letterbox”，并跑 30 次推理基准
./build/yolo_probe --model=assets/yolo26.xml --source=video/test.mp4 --compare --bench=30

# 指定设备/线程数
./build/yolo_probe --model=assets/yolo26.xml --source=video/test.mp4 --device=AUTO --bench=30

# 静态 ROI：只裁剪 x,y,w,h 区域推理，标注框已自动映射回原图坐标
./build/yolo_probe --model=assets/yolo26.xml --source=video/test.mp4 --roi=650,450,500,350 --bench=30

# 对比关闭 P-Core 绑定（默认开启）
./build/yolo_probe --model=assets/yolo26.xml --source=video/test.mp4 --threads=4 --no_bind --bench=30
```
> 参数请使用 `--key=value` 形式；`--out=路径` 可保存标注图片/视频。当前模型元数据为 `fit_to_window_letterbox`（居中灰边 114），因此 `config/detector.yaml` 默认 `letterbox: "center"`；换用左上角黑边的 sp_vision 模型时改为 `"top_left"`。
> 当前 NUC 的 OpenVINO 2024.6 未检测到可用 GPU，`device: "GPU"` 会自动回退 CPU；保持 `"CPU"` 或 `"AUTO"` 即可。
> CPU 线程实测（1280×1024，50 次）：绑定 P-Core + 4 线程约 17.4 ms；关闭绑定约 17.6 ms；固定 ROI（400×300）约 17.1 ms。模型输入固定 640×640，全图与 ROI 推理耗时几乎相同。离线对比发现该模型在裁剪 ROI 上置信度显著下降（同一帧全图 `blue_3` 0.62，ROI ≤0.26，数字/颜色均出错），因此装甲板推理固定使用全图；ROI 只作为输出门控，不裁剪推理输入。
> 检测抖动抑制：跟踪参数与绿灯一致（`track_min_hits` 命中确认、`track_max_gap` 允许丢失帧数、`track_max_dist_px` 同目标关联半径）。连续漏检不超过 `track_max_gap`（默认 4）帧时沿用上一帧检测框并按估计速度外推（`held`），超过后释放，避免框停在旧位置。类别投票：同一块板多框合票 + 跨帧加权投票（默认 8 帧窗口、3 帧起效、1.25 倍切换余量），抑制数字跳变。`decode.min_confidence` 默认 0.30。
> 顶部 HUD 只保留 `LIGHT` 与 `ARMOR` 两行实时 Yaw 差值；全图模式下不再绘制 ROI 框。
> 绿灯联动 ROI：识别到绿引导灯时，装甲板 ROI 以灯心为锚点，左右各 1 个灯直径（总宽 2 直径）、向上 2 个灯直径；灯静止时 ROI 通过死区 + 平滑保持静止，灯移动时跟随。只有中心落在该 ROI 内的装甲板才输出/画框；丢灯后短暂保持 5 帧，再回到全图输出。ROI 会实时画在窗口上（`ARMOR ROI`）。

---

## 四、精度自检方法（室内快速验算）
在相机正前方距离 $Z$（如 `5.00 m`）处放置引导灯或装甲板，将目标水平平移已知距离 $\Delta X$（如 `0.10 m`），观察终端显示的 `yaw` 变化量是否与理论值 $\operatorname{atan2}(\Delta X, Z)$（约 `1.146°`）吻合；若正负号与电控约定相反，在 [config/detector.yaml](config/detector.yaml) 中将 `yaw_solver.yaw_sign` 改为 `-1.0` 即可。
