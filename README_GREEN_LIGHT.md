# 绿灯 YOLO 集成说明（green_light_v1）

本仓库在原有「OpenCV 绿色阈值检测 + 装甲板 YOLO」之上，新增了一条**绿灯 YOLO 分支**，
两条分支融合后输出引导灯中心给 `yaw_solver`。

## 一、它到底怎么工作

```
相机帧 ──┬─→ OpenCV HSV 绿灯检测（每帧，~13 ms） ──┐
         │                                          ├─→ 融合裁决 ─→ 框内 HSV 质心精修 ─→ yaw_solver
         └─→ 绿灯 YOLO（事件驱动 + 动态 ROI） ─────┘
```

### 1. 触发：平时不跑，可疑时才跑

| 条件 | 行为 |
|---|---|
| 帧号 % `infer_every_n_frames` != 0 | 不推理，沿用上次结果 |
| `trigger: on_uncertain` 且 HSV 有结果且 `score >= uncertain_score` | 不推理（HSV 很稳） |
| HSV 无结果 / 分数低 / 到达间隔帧 | 推理一次 |

默认 `infer_every_n_frames: 3`、`uncertain_score: 0.55`。

### 2. ROI：动态跟随，「电子变焦」

ROI 边长按灯盘像素尺寸反算，让网络输入里的目标始终约为 `target_object_px`（默认 30 px）：

```
ROI 边长 = 灯盘像素边长 × 模型输入边长 / target_object_px × (1 + pad_ratio)
```

- 24 m 灯盘 ~10 px → 640 模型下 ROI ≈ 266 px，灯在输入里 ~24 px
- 15 m 灯盘 ~20 px → ROI ≈ 530 px
- 近景 60 px → ROI 触顶 `max_side`（1440）

冷启动无灯时用静态 ROI（默认 `y=360, h=720`，画面下半部）；连续漏检
`reset_after_misses` 帧后退回静态 ROI 重找，期间每次外扩 `expand_factor` 倍。

> 为什么不让 ROI 越小越好：模型是在原生尺度上训练的（灯 8~30 px）。放大过头会让目标
> 变成 80 px，跑出训练分布，召回反而下降。`target_object_px` 就是这条红线。

#### 双模态：远距走裁剪，近距走整帧

640 输入模型在验证集上的实测（30 个灯，IoU≥0.3 记命中）：

| 送网络的方式 | 0–12 px 小灯 | ≥80 px 大灯 | 单帧耗时（NUC） |
|---|---|---|---|
| 1440 方形（原方案） | 95.2% | 71.4% | 174.8 ms |
| 640 整帧缩 | 4.8% | 100% | 44.1 ms |
| 640 + 1:1 裁剪 | **100%** | 14.3% | 44.1 ms |

结论很直白：**整帧缩到 640 会杀死远距，紧裁又会杀死近距**。所以灯盘边长
≥ `near_lamp_px`（默认 60 px）时自动切整帧 + letterbox，否则按上面的公式裁剪：

```yaml
roi:
  near_full_frame: true   # 大目标改整帧，避免被放大到脱离训练分布
  near_lamp_px: 60        # 原图像素；远距 10px、15m 约 20px、近距 80px+
```

现场核对走了哪条路：`DART_GL_DEBUG=1 ./build/dart_vision ...`，每帧会打印
`mode=crop|full|static roi=WxH dets=N ms=...`。

#### INT8 量化（`assets/green_light640_int8.xml`）

```bash
python -c "from ultralytics import YOLO; YOLO('best.pt').export(format='openvino', imgsz=640, int8=True, data='dark.yaml')"
```

实测（同一批 30 个灯，IoU≥0.3）：

| 指标 | FP32 640 | INT8 640 |
|---|---|---|
| 0–12 px 小灯（1:1 裁剪） | 100% | **100%** |
| 整体召回（1:1 裁剪） | 80.0% | 80.0% |
| 裁剪±40 px 抖动 | 80.0% | 80.0% |
| 纯推理耗时（i5-8259U） | 30.4 ms | **19.4 ms** |
| 整帧含 HSV 耗时 | 45.5 ms | **34.8 ms** |

**为什么只有 1.6 倍而不是 3~4 倍**：这台小电脑是 i5-8259U（8 代 Coffee Lake），
既没有 AVX-512 也没有 VNNI，INT8 只能靠 AVX2 等效算力，加速被硬件卡死。
想要更大收益得换平台，或者继续降输入尺寸（480 约再省 44%）。
校准集只有验证集 41 张（NNCF 默认要 300），要更稳就多喂实拍图。

> ⚠️ **INT8 默认不启用**：在最小的那类远距样本上，INT8 把 8 px 灯彻底压没了
> （`t_far_1` 全帧 0/173 命中，FP32 是 147/147；把置信度降到 0.15 仍然是 0）。
> 如果这类场景靠 YOLO 兜底（HSV 也没结果），不要用 INT8。640 FP32 才是稳妥解。

#### 480 输入：不要用

实测 480 输入（FP32 和 INT8 都一样）在 `t_far_1` 上 **0/223** 命中，
640 是 179/179。原因很直接：静态 ROI 宽 1080 缩到 480 后，8 px 的灯只剩 3.5 px，
低于模型能分辨的下限；640 时还有 4.7 px 勉强够用。远距要走 640。

#### HSV 粗定位降采样（`guide_light.downscale`）

HSV 全分辨率要 14~16 ms，是 YOLO 之外最大的一块。`downscale: 2` 把通道差分、
阈值、形态学、找轮廓都放到半分辨率图上做，轮廓框再乘回原图，**质心仍在原图上取**。
面积阈值、形态学核、光晕半径都按比例换算，语义不变。

| 场景 | 全分辨率 | ds=2 | ds=4 | 命中率 | 中位 du 偏差 |
|---|---|---|---|---|---|
| 近距 84~92 px | 16.4 ms | **7.0 ms** | 5.2 ms | 不变 | ≤0.3 px |
| 中等 42~92 px（合成） | 5.6~11.9 ms | 1.9~4.8 ms | 1.4~3.8 ms | 不变 | ≤0.4 px |
| 远距 8~9 px | 15.6~16.4 ms | 15.6~15.7 ms | 15.8~15.9 ms | 不变 | 0 |

关键实现细节：**只对已确认的大灯降采样**。上一帧确认的灯盘长边小于
`downscale_small_lamp_px`（默认 24 px）就自动走全分辨率，一帧都没找到时也回退
全分辨率重试一次——所以远距能力与不降采样完全一致，只有近距/大灯吃到加速。
不带这个门控时，远距 `t_far_2/t_far_3` 会在半分辨率下丢灯（实测 FOUND 从 70 帧掉到 0），
然后每帧都得靠 1440 YOLO 兜底（165 ms/帧），反而更慢。

#### 自动录制（按绿灯起停）

不再需要手按 `R`：`record.auto_on_light: true` 时，检测到绿灯自动开一段，
连续 `stop_after_no_light_s`（默认 10 秒）没有绿灯就自动收尾，
单段到 `max_clip_seconds`（默认 300 秒）强制切段，灯还在就立刻开下一段。
累计 30 分钟额度仍然生效，用满后不会再自动开新段。

#### ROI 始终以绿灯为主体

`roi.mode: dynamic` 时窗口大小由**已知灯盘尺寸**反算（`target_object_px` 决定灯在输入里占多大），
HSV 有结果就用它的灯心，HSV 这一帧没结果就沿用最近一次确认的灯心与灯盘尺寸继续裁，
两者都没有（冷启动）才退回 `static_*` 区域。这样不会出现「HSV 一掉帧就退回 1080×720 大窗口，
小灯被缩成几个像素」的问题。实测远距 8 px 灯：ROI 稳定在 240~300 px，FOUND 57/58。

装甲板识别默认已关（`armor.enabled: false`），只测绿灯时能省 6~17 ms/帧；
要用飞镖打装甲板再打开。

### 3. 融合：YOLO 管「是不是灯」，OpenCV 管「灯心在哪」

| 规则 | 条件 | 结果 |
|---|---|---|
| R1 | 两路都命中（中心距 ≤ max(40 px, 2×灯盘)） | 标 `source=hybrid`，坐标用**框内 HSV 质心** |
| R2 | 只有 YOLO 命中且 `score >= add_conf` | 标 `source=yolo`，坐标用框中心（再用质心精修） |
| R3 | YOLO 跑了、该处无框、HSV 自身分数 < `reject_score` | 丢弃（默认**关闭**，怕误杀真灯） |
| R4 | 只有 HSV 命中 | 保留（模型漏检不等于目标为假） |

单帧最多输出 5 个候选，按 score 降序，`lights[0]` 为主目标。

## 二、配置（config/detector.yaml）

```yaml
guide_light_yolo:
  enabled: true
  model_path: "assets/green_light.xml"
  device: "CPU"              # 核显可用时改 "GPU" / "AUTO"
  infer_every_n_frames: 3
  trigger: "on_uncertain"
  roi:
    enabled: true
    mode: "dynamic"
    target_object_px: 30
  fuse:
    add_conf: 0.50
    refine_center: true
```

把 `enabled` 改成 `false` 即完全回到原来的纯 OpenCV 行为，零副作用。

## 三、部署步骤（NUC）

```bash
# 1) 解包
tar -xzf dart_vision_green_v1.tar.gz && cd dart_vision_green_v1

# 2) 编译（自动找 /opt/intel/openvino*）
bash scripts/build_on_nuc.sh

# 3) 自检：启动横幅应显示 GreenYOLO: ON
./build/dart_vision --no-gui --video video/video_20261130_201016.mp4

# 4) 实机
./build/dart_vision
```

### 若启动显示 `GreenYOLO: ENABLED but model NOT ready`

IR 版本与 NUC 的 OpenVINO 不匹配（新运行时能读旧 IR，旧运行时读不了新 IR）。在 NUC 上重导一次：

```bash
python3 -m pip install --user openvino
python3 scripts/export_ir.py --onnx assets/green_light.onnx --out assets/
```

### 上机体检：先量再改架构

5 ms 曝光要不要配 165 fps、异步线程（B 方案）值不值得做，别靠猜，跑一遍：

```bash
bash scripts/nuc_bench.sh                # 默认 600 s
bash scripts/nuc_bench.sh --seconds 120  # 快速冒烟
```

它同时量五件事并直接给结论：相机真实出帧率、主循环帧率、丢帧/超时警告、
P-core 热降频趋势、绿灯命中率。产物在 `bench_out/<时间戳>/`。

判定口径（可用参数覆盖）：

| 指标 | 阈值 | 参数 |
| :--- | :--- | :--- |
| 相机出帧 | ≥ 150 fps | `--min-cam-fps` |
| 主循环 | ≥ 45 fps | `--min-loop-fps` |
| 丢帧警告 | 0 条 | 固定 |
| 热稳定性 | 末段 ≥ 首段 85% | 固定 |

> 注意：同步代码下即使相机跑到 165 fps，主循环也会被推理卡在 ~45 fps 并丢帧，
> 这种「不崩」不算稳定。脚本判定为「165 可以保住」之后，再去做 INT8 与 B 方案。

## 四、调参指南（按现象对号入座）

| 现象 | 调什么 |
|---|---|
| 远距漏检 | 调大 `target_object_px`（40~60，让 ROI 更小、放大更多），或 `decode.min_confidence` 降到 0.25 |
| 误检绿色海报 | `fuse.reject_unconfirmed: true` + `reject_score: 0.30` |
| 主循环掉帧 | `infer_every_n_frames` 提到 5，或改用 640 IR（单帧 44 ms → 见「双模态」） |
| 丢灯后找不回来 | 调大 `reset_after_misses` 或 `expand_factor` |
| 中心抖动 | 调大 `fuse.refine_center` 的 `refine_min_val`（滤掉暗弱绿斑） |
| 近景反而漏检 | 调小 `roi.near_lamp_px`，让大灯更早切整帧；或确认 `roi.near_full_frame: true` |

## 五、素材回传（满 30 分钟后自动取回本机）

录制与收集都在小电脑上，额度满 30 分钟后由**本机主动拉取**（Windows 没装 sshd，
小电脑推不过来；拉取只要求本机能 ssh 到小电脑）。

小电脑侧（`scripts/offload.sh`，三个子命令，幂等）：

| 子命令 | 作用 |
|---|---|
| `status` | 打印额度、待取场次数与字节数 |
| `prepare` | 把 `captures/` 下的场次打成 `.offload.tar.gz`，输出 sha256 |
| `cleanup --sha <hash>` | 校验 sha256 一致才删场次目录 + tar + 额度文件 |

> 只认 `YYYYMMDD_HHMMSS[_tag]` 命名的场次目录，`captures/armor_debug` 这类不会被误打包或误删。

本机侧（`scripts/nuc_pull.ps1`）：

```powershell
# 轮询（每 60 秒），打到额度就拉回、校验、删远端、清零额度
powershell -ExecutionPolicy Bypass -File scripts\nuc_pull.ps1 -Loop

# 单次；-Force 忽略额度直接取
powershell -ExecutionPolicy Bypass -File scripts\nuc_pull.ps1 -Force
```

候选地址默认 `192.168.10.2`（网线）→ `192.168.1.135` → `192.168.1.235`（Wi-Fi），
用第一个能 ssh 通的；全都连不上就什么都不做，素材留在小电脑上，下次再试。

行为对照你的要求：

| 情况 | 结果 |
|---|---|
| 没连上本机 | 不动库存，小电脑因为额度已满也开不了新录制 |
| 连上且额度满 | 拉回本机 → 校验 sha256 → 删远端素材 → 清零额度 → 允许下次录制 |
| 连上但额度未满 | 继续留在小电脑上录制 |

落盘位置默认 `D:\work\rm飞镖\dart_captures\<时间戳>\<场次目录>`，日志写 `sync.log`。

## 六、代码位置

| 文件 | 作用 |
|---|---|
| `include/dart_vision/green_light_yolo.hpp` | 配置结构 + 接口 |
| `src/green_light_yolo.cpp` | ROI 计算、事件触发、融合、框内质心精修 |
| `src/main.cpp` | 构造绿灯 YOLO、逐帧调用 `detect` + `fuse` |
| `include/dart_vision/types.hpp` | `LightSource`（hsv/yolo/hybrid）、`yolo_score` |
| `tools/yolo_probe.cpp` | 单独跑模型、看输出与耗时（已有工具） |

## 七、已知限制

- 模型训练域是**低曝光暗光**（V≈25）。白天/强光下未验证，可能失效。
- 24 m 处灯盘仅 8~13 px，是漏检主要来源。
- 本仓库在本机（Windows）未编译；编译验证需在 NUC 上进行。

## 八、素材录制（为下一轮训练采集）

### 两个键，别按错

| 键 | 作用 | 产物 |
|---|---|---|
| `r` | 旧行为：纯 mp4 录像 | `captures/record_*.mp4` |
| `R` | **数据集场次**（本节） | `captures/<时间戳>_<tag>/` 一整套 |

启动时带标签，方便事后分清距离/条件：

```bash
./build/dart_vision --tag 15m
```

### 场次目录结构

```
captures/20261217_143210_15m/
  video.mp4      720×540 @27.5fps 的现场录像（隔帧取 + 降采样，供回看）
  frames/*.jpg   每 3 帧抽一张原图（**只在检测到灯时抽**）
  mine/*.jpg     自动筛出的可疑帧 ← 优先标注这批
  index.jsonl    每帧双路结果 + 耗时 + 曝光
  session.json   场次元信息与统计
```

**帧率不用手填**：`record.video.fps: 0` 自动跟随实测帧率（5 ms 曝光下约 165 fps），
`stride` 也自动 = 实测 fps ÷ `target_fps`（默认 27），所以输出稳定在 27 fps 左右，
体积不会随帧率飙升。只有你要强制固定口径时才写死数值。

**体积实测估算**（720×540、自动 stride → 输出约 27 fps）：
约 12~20 MB/分钟 → 30 分钟 ≈ **400~600 MB**，加挖矿帧与抽帧仍在 2.5 GB 上限内。

`mine/` 的五类触发：两路结论不一致（`yolo_only` / `hsv_only`）、YOLO 置信灰区
0.2~0.5（`gray`）、连续漏检 ≥3 帧（`miss`）、中心帧间跳变 >10 px（`jump`）、
每 15 s 随机一张负样本（`random`）。同类事件 0.5 s 内只存一张。

### 累计 30 分钟额度（重点）

`record.limits.max_total_minutes: 30`——**跨场次、跨进程累计**，记在
`captures/.record_budget_seconds`。到上限后按 `R` 会直接提示：

```
[Recorder] 【已达累计上限】已录 30.0 / 30.0 分钟，本次不开始录制。
           清零后重来：删除 captures/.record_budget_seconds，或以 --reset-budget 启动。
```

启动横幅也会显示当前额度：

```
RecBudget: 12.4 / 30 min
```

清零：`./build/dart_vision --reset-budget`（或者直接删那个文件）。

### 录完怎么用

```bash
python3 semi_auto_label_dark.py --images captures/20261217_143210_15m/mine
# 人工复核后与老数据混合：新 35% + 老 65%，lr 0.0015，20 轮
```