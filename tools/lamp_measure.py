# -*- coding: utf-8 -*-
"""绿灯灯盘尺寸测量（标定辅助）：批量量 frames 目录或视频里灯盘的像素尺寸。

输出每帧的等效直径 / bbox / 面积，并给出 min/median/max 汇总；
可选导出带框标注的确认图（标定复核用）。

用途：换曝光、换分辨率、换距离后重新标定时，先跑这个量出新素材的尺寸区间，
再对照 docs/green_light_lamp_calibration.md 更新 tools/lamp_classify.py 的阈值。

用法：
  python tools/lamp_measure.py --frames captures/20261217_165004/frames --tag 24m --out out/24m
  python tools/lamp_measure.py --video  captures/20261217_172402/video.mp4 --tag 15m --save out/15m
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lamp_classify import detect_lamp_blobs, imread_u, imwrite_u  # noqa: E402


def measure(img):
    """返回该帧最大灯盘 blob（无则 None）。"""
    blobs = detect_lamp_blobs(img)
    return blobs[0] if blobs else None


def summarize(rows):
    """汇总；自动剔除 dia < 0.8*中位数的离群帧（灯灭/灯座反光）。"""
    if not rows:
        return None
    ds = [r["dia"] for r in rows]
    med = float(np.median(ds))
    kept = [r for r in rows if r["dia"] >= med * 0.8]
    ks = [r["dia"] for r in kept]
    ws = [r["w"] for r in kept]
    hs = [r["h"] for r in kept]
    areas = [r["area"] for r in kept]
    return dict(
        frames_measured=len(rows), frames_kept=len(kept),
        excluded=len(rows) - len(kept),
        dia_min=round(min(ks), 2), dia_med=round(float(np.median(ks)), 2),
        dia_max=round(max(ks), 2),
        w_min=min(ws), w_max=max(ws), h_min=min(hs), h_max=max(hs),
        area_min=min(areas), area_max=max(areas))


def draw_confirm(img, blob, tag):
    """全图缩略 + 灯区放大 的并排确认条。"""
    h, w = img.shape[:2]
    s = 420.0 / w
    full = cv2.resize(img, (420, int(h * s)))
    if blob:
        x, y = int(blob["x"] * s), int(blob["y"] * s)
        bw, bh = int(blob["w"] * s), int(blob["h"] * s)
        cv2.rectangle(full, (x, y), (x + bw, y + bh), (0, 0, 255), 1)
    if not blob:
        return full
    pad = int(max(blob["w"], blob["h"]) * 3.0) + 12
    x0, y0 = max(0, blob["x"] - pad), max(0, blob["y"] - pad)
    x1, y1 = min(w, blob["x"] + blob["w"] + pad), min(h, blob["y"] + blob["h"] + pad)
    crop = img[y0:y1, x0:x1]
    z = max(2, int(260.0 / max(1, crop.shape[1])))
    big = cv2.resize(crop, (crop.shape[1] * z, crop.shape[0] * z),
                     interpolation=cv2.INTER_NEAREST)
    bx, by = (blob["x"] - x0) * z, (blob["y"] - y0) * z
    cv2.rectangle(big, (bx, by), (bx + blob["w"] * z, by + blob["h"] * z), (0, 0, 255), 2)
    cv2.putText(big, "%s dia=%.1f %dx%d" % (tag, blob["dia"], blob["w"], blob["h"]),
                (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    # 并排
    big_h = big.shape[0]
    canvas = np.full((max(full.shape[0], big_h) + 10, full.shape[1] + big.shape[1] + 20, 3),
                     25, np.uint8)
    canvas[5:5 + full.shape[0], 5:5 + full.shape[1]] = full
    canvas[5:5 + big.shape[0], full.shape[1] + 15:full.shape[1] + 15 + big.shape[1]] = big
    return canvas


def run_frames(frames_dir, tag, out_dir, save):
    files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not files:
        print("没有找到 jpg：%s" % frames_dir, file=sys.stderr)
        return 1
    rows = []
    ann_dir = os.path.join(out_dir, "confirm") if (save and out_dir) else None
    if ann_dir:
        os.makedirs(ann_dir, exist_ok=True)
    for f in files:
        img = imread_u(f)
        if img is None:
            continue
        b = measure(img)
        row = dict(frame=os.path.basename(f))
        if b:
            row.update(dia=round(b["dia"], 2), w=b["w"], h=b["h"], area=b["area"],
                       cx=round(b["cx"], 1), cy=round(b["cy"], 1))
        rows.append(row)
        print("%-16s %s" % (os.path.basename(f),
                            "-" if not b else "dia=%5.1f bbox=%2dx%-2d a=%4d" % (
                                b["dia"], b["w"], b["h"], b["area"])))
        if ann_dir:
            imwrite_u(os.path.join(ann_dir, "confirm_" + os.path.basename(f)),
                      draw_confirm(img, b, tag))
    valid = [r for r in rows if "dia" in r]
    summ = summarize(valid)
    if not summ:
        print("没有测到灯盘：%s" % frames_dir)
        return 1
    print("\n[%s] %s" % (tag, frames_dir))
    if summ["excluded"]:
        print("  excluded %d outlier frame(s) (dia < 0.8*median)" % summ["excluded"])
    print("  dia : %.2f .. %.2f (med %.2f)" % (summ["dia_min"], summ["dia_max"], summ["dia_med"]))
    print("  bbox: w %d..%d  h %d..%d" % (summ["w_min"], summ["w_max"], summ["h_min"], summ["h_max"]))
    print("  area: %d .. %d" % (summ["area_min"], summ["area_max"]))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json.dump(dict(tag=tag, source=frames_dir, frames=rows, summary=summ),
                  open(os.path.join(out_dir, "lamp_measure.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("  wrote", os.path.join(out_dir, "lamp_measure.json"))
    return 0


def run_video(video_path, tag, out_dir, save, stride):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("打不开视频：%s" % video_path, file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows = []
    ann_dir = os.path.join(out_dir, "confirm") if (save and out_dir) else None
    if ann_dir:
        os.makedirs(ann_dir, exist_ok=True)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride != 0:
            idx += 1
            continue
        b = measure(frame)
        row = dict(t=round(idx / fps, 2), frame=idx)
        if b:
            row.update(dia=round(b["dia"], 2), w=b["w"], h=b["h"], area=b["area"],
                       cx=round(b["cx"], 1), cy=round(b["cy"], 1))
        rows.append(row)
        if ann_dir and b:
            imwrite_u(os.path.join(ann_dir, "confirm_%06d.jpg" % idx),
                      draw_confirm(frame, b, tag))
        idx += 1
    cap.release()
    valid = [r for r in rows if "dia" in r]
    summ = summarize(valid)
    if not summ:
        print("没有测到灯盘：%s" % video_path)
        return 1
    print("\n[%s] %s  samples=%d hit=%d" % (tag, video_path, len(rows), len(valid)))
    if summ["excluded"]:
        print("  excluded %d outlier sample(s) (dia < 0.8*median)" % summ["excluded"])
    print("  dia : %.2f .. %.2f (med %.2f)" % (summ["dia_min"], summ["dia_max"], summ["dia_med"]))
    print("  bbox: w %d..%d  h %d..%d" % (summ["w_min"], summ["w_max"], summ["h_min"], summ["h_max"]))
    print("  area: %d .. %d" % (summ["area_min"], summ["area_max"]))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json.dump(dict(tag=tag, source=video_path, frames=rows, summary=summ),
                  open(os.path.join(out_dir, "lamp_measure.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("  wrote", os.path.join(out_dir, "lamp_measure.json"))
    return 0


def main():
    ap = argparse.ArgumentParser(description="绿灯灯盘尺寸测量（标定辅助）")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", help="帧目录（*.jpg）")
    src.add_argument("--video", help="视频文件（mp4 等）")
    ap.add_argument("--tag", default="", help="标签，如 24m / 15m，写进汇总")
    ap.add_argument("--out", default="", help="输出目录（lamp_measure.json）")
    ap.add_argument("--save", action="store_true", help="导出确认图到 <out>/confirm/")
    ap.add_argument("--stride", type=int, default=1, help="视频采样间隔（默认每帧）")
    args = ap.parse_args()
    if args.frames:
        return run_frames(args.frames, args.tag, args.out, args.save)
    return run_video(args.video, args.tag, args.out, args.save, max(1, args.stride))


if __name__ == "__main__":
    sys.exit(main())
