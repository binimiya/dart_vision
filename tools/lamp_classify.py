# -*- coding: utf-8 -*-
"""绿灯引导灯判别：按灯盘像素尺寸区分 基地(base) / 前哨(outpost)。

标定基准（2026-12-18，真机 5 ms 曝光，1440x1080 工作分辨率）：
  25–38 px  -> base   （实测 24 m 基地：31.5–31.8 px，bbox 33x30）
  41–55 px  -> outpost（实测 15 m 前哨：48.0–50.7 px，bbox 52–55x41–47）
  其余       -> unknown（38–41 px 是死区，约 18–20 m）

口径：
  - 灯盘 = HSV 青绿掩膜（H 30–110、S>40、V>100）最大连通域的外接框
  - 等效直径 = (4 * area / pi) ** 0.5，不是 bbox 宽高（灯盘略扁，用宽高会偏 2–5 px）
  - 输入分辨率不是 1440 宽时，按 scale = W / 1440 归一化阈值

用法：
  python tools/lamp_classify.py --frames D:/work/.../captures/20261217_172402/frames
  python tools/lamp_classify.py --video  D:/work/.../captures/20261217_172402/video.mp4
  python tools/lamp_classify.py --frames <dir> --save <outdir>
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

REF_W = 1440
BASE_RANGE = (25.0, 38.0)    # px @1440 -> 基地
OUT_RANGE = (41.0, 55.0)     # px @1440 -> 前哨


def imread_u(path):
    """支持中文路径的读图。"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path, img, quality=92):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buf.tofile(path)


def detect_lamp_blobs(img):
    """返回绿斑列表（按面积降序）：area/w/h/等效直径/质心/bbox/填充率。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    b, g, r = cv2.split(img.astype(np.int16))
    m1 = cv2.inRange(hsv, (30, 40, 100), (110, 255, 255))
    m2 = ((v > 200) & (g > 180) & (g - r > 30)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        w = int(st[i, cv2.CC_STAT_WIDTH])
        h = int(st[i, cv2.CC_STAT_HEIGHT])
        if w < 3 or h < 3:
            continue
        ar = w / max(1, h)
        fill = area / float(w * h)
        if not (0.45 <= ar <= 2.2) or fill < 0.4:
            continue
        out.append(dict(
            area=area, w=w, h=h, fill=fill, ar=ar,
            dia=(4 * area / np.pi) ** 0.5,
            cx=float(cent[i][0]), cy=float(cent[i][1]),
            x=int(st[i, cv2.CC_STAT_LEFT]), y=int(st[i, cv2.CC_STAT_TOP])))
    out.sort(key=lambda d: -d["area"])
    return out


def classify(img, ref_width=REF_W):
    """返回 (label, dia_at_ref, blob)；label in base/outpost/unknown。"""
    blobs = detect_lamp_blobs(img)
    if not blobs:
        return "unknown", None, None
    b = blobs[0]
    scale = img.shape[1] / float(ref_width)
    dia = b["dia"] / scale
    if BASE_RANGE[0] <= dia <= BASE_RANGE[1]:
        return "base", dia, b
    if OUT_RANGE[0] <= dia <= OUT_RANGE[1]:
        return "outpost", dia, b
    return "unknown", dia, b


def annotate(img, label, dia, blob):
    """画框并标注判别结果，返回新图。"""
    disp = img.copy()
    if blob is None:
        cv2.putText(disp, "no lamp", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255), 2)
        return disp
    x1, y1 = blob["x"], blob["y"]
    x2, y2 = x1 + blob["w"], y1 + blob["h"]
    color = {"base": (255, 160, 0), "outpost": (0, 200, 255),
             "unknown": (128, 128, 128)}.get(label, (128, 128, 128))
    cv2.rectangle(disp, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), color, 2)
    cv2.putText(disp, "%s dia=%.1fpx %dx%d" % (label, dia or 0, blob["w"], blob["h"]),
                (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return disp


def run_frames(frames_dir, save_dir=None):
    files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not files:
        print("没有找到 jpg：%s" % frames_dir, file=sys.stderr)
        return 1
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    counts = {"base": 0, "outpost": 0, "unknown": 0}
    for f in files:
        img = imread_u(f)
        if img is None:
            continue
        label, dia, blob = classify(img)
        counts[label] += 1
        print("%-16s %-8s %s" % (os.path.basename(f), label,
                                 "-" if dia is None else "%.1f px" % dia))
        if save_dir:
            imwrite_u(os.path.join(save_dir, "ann_" + os.path.basename(f)),
                      annotate(img, label, dia, blob))
    print("summary: base=%d outpost=%d unknown=%d" % (
        counts["base"], counts["outpost"], counts["unknown"]))
    return 0


def run_video(video_path, save_dir=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("打不开视频：%s" % video_path, file=sys.stderr)
        return 1
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    counts = {"base": 0, "outpost": 0, "unknown": 0}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        label, dia, blob = classify(frame)
        counts[label] += 1
        if save_dir and label != "unknown":
            imwrite_u(os.path.join(save_dir, "ann_%06d.jpg" % idx),
                      annotate(frame, label, dia, blob))
        idx += 1
    cap.release()
    print("frames=%d summary: base=%d outpost=%d unknown=%d" % (
        idx, counts["base"], counts["outpost"], counts["unknown"]))
    return 0


def main():
    ap = argparse.ArgumentParser(description="绿灯引导灯判别（基地/前哨）")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", help="帧目录（*.jpg）")
    src.add_argument("--video", help="视频文件（mp4 等）")
    ap.add_argument("--save", help="可选：导出标注图目录")
    args = ap.parse_args()
    if args.frames:
        return run_frames(args.frames, args.save)
    return run_video(args.video, args.save)


if __name__ == "__main__":
    sys.exit(main())
