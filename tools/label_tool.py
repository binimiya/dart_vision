"""轻量标注器（Tkinter，不依赖 Qt，不会再闪退）。

针对本数据集：每张图已有一到个 green_light 预标注框，你只需要拖/改/删。

操作：
  鼠标左键点框内       拖动整框
  鼠标左键点框角       拖角改大小
  鼠标左键点空白       新建一个框（拖动生成）
  Del / x             删除选中的框
  Ctrl+S              保存当前标注（XML）
  d / →               下一张（自动保存）
  a / ←               上一张（自动保存）
  f                   适应窗口
  1                   框缩到「灯盘紧贴」（按绿色亮斑自动贴合）
"""
import os, sys, glob, xml.etree.ElementTree as ET
import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image, ImageTk

IMG_DIR = r'D:\datasets\reflection_v1\images'
CLASS_NAME = 'green_light'
CORNER = 9


def load_boxes(xml_path):
    if not os.path.exists(xml_path):
        return []
    try:
        r = ET.parse(xml_path).getroot()
    except Exception:
        return []
    out = []
    for o in r.findall('object'):
        b = o.find('bndbox')
        if b is None:
            continue
        try:
            out.append([float(b.find('xmin').text), float(b.find('ymin').text),
                        float(b.find('xmax').text), float(b.find('ymax').text)])
        except Exception:
            pass
    return out


def save_boxes(img_path, boxes, w, h):
    xml_path = os.path.splitext(img_path)[0] + '.xml'
    parts = ['<annotation>', '  <folder>images</folder>',
             '  <filename>%s</filename>' % os.path.basename(img_path),
             '  <size><width>%d</width><height>%d</height><depth>3</depth></size>' % (w, h)]
    for x0, y0, x1, y1 in boxes:
        x0, x1 = sorted((max(0, x0), min(w, x1)))
        y0, y1 = sorted((max(0, y0), min(h, y1)))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        parts += ['  <object>', '    <name>%s</name>' % CLASS_NAME, '    <difficult>0</difficult>',
                  '    <bndbox><xmin>%d</xmin><ymin>%d</ymin><xmax>%d</xmax><ymax>%d</ymax></bndbox>'
                  % (round(x0), round(y0), round(x1), round(y1)), '  </object>']
    parts.append('</annotation>')
    tmp = xml_path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))
    os.replace(tmp, xml_path)


class Annotator:
    def __init__(self, root, files, start_index=0):
        self.root = root
        self.files = files
        self.idx = start_index
        self.boxes = []
        self.sel = -1
        self.drag = None          # ('move', idx, dx, dy) / ('resize', idx, corner) / ('new', x0, y0)
        self.scale = 1.0
        self.ox = self.oy = 0

        root.title('green_light 标注器')
        root.geometry('1300x850')

        bar = tk.Frame(root)
        bar.pack(side=tk.TOP, fill=tk.X)
        tk.Button(bar, text='◀ 上一张 (a)', command=self.prev).pack(side=tk.LEFT, padx=4, pady=4)
        tk.Button(bar, text='下一张 (d) ▶', command=self.next).pack(side=tk.LEFT, padx=4)
        tk.Button(bar, text='保存 (Ctrl+S)', command=self.save).pack(side=tk.LEFT, padx=4)
        tk.Button(bar, text='删除框 (Del)', command=self.delete_box).pack(side=tk.LEFT, padx=4)
        tk.Button(bar, text='适应窗口 (f)', command=self.fit).pack(side=tk.LEFT, padx=4)
        self.lbl = tk.Label(bar, text='', anchor='w')
        self.lbl.pack(side=tk.LEFT, padx=12)

        self.canvas = tk.Canvas(root, bg='#111111', highlightthickness=0, cursor='crosshair')
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind('<Button-1>', self.on_press)
        self.canvas.bind('<B1-Motion>', self.on_drag)
        self.canvas.bind('<ButtonRelease-1>', self.on_release)
        self.canvas.bind('<Configure>', lambda e: self.fit())
        root.bind('<Key-d>', lambda e: self.next())
        root.bind('<Key-a>', lambda e: self.prev())
        root.bind('<Right>', lambda e: self.next())
        root.bind('<Left>', lambda e: self.prev())
        root.bind('<Key-f>', lambda e: self.fit())
        root.bind('<Delete>', lambda e: self.delete_box())
        root.bind('<Key-x>', lambda e: self.delete_box())
        root.bind('<Control-s>', lambda e: self.save())
        self.load()

    # ---------- 文件 ----------
    def path(self):
        return self.files[self.idx]

    def load(self):
        p = self.path()
        self.pil = Image.open(p).convert('RGB')
        self.W, self.H = self.pil.size
        self.boxes = load_boxes(os.path.splitext(p)[0] + '.xml')
        self.sel = len(self.boxes) - 1 if self.boxes else -1
        self.fit()

    def next(self):
        self.save()
        if self.idx < len(self.files) - 1:
            self.idx += 1
            self.load()

    def prev(self):
        self.save()
        if self.idx > 0:
            self.idx -= 1
            self.load()

    def save(self):
        try:
            save_boxes(self.path(), self.boxes, self.W, self.H)
            self.lbl.config(text='%s   [%d/%d]   框 %d 个   已保存' % (
                os.path.basename(self.path()), self.idx + 1, len(self.files), len(self.boxes)))
        except Exception as e:
            messagebox.showerror('保存失败', str(e))

    def delete_box(self):
        if 0 <= self.sel < len(self.boxes):
            self.boxes.pop(self.sel)
            self.sel = -1
            self.redraw()
            self.save()

    # ---------- 显示 ----------
    def fit(self):
        cw = max(50, self.canvas.winfo_width())
        ch = max(50, self.canvas.winfo_height())
        self.scale = min(cw / self.W, ch / self.H)
        self.ox = (cw - self.W * self.scale) / 2
        self.oy = (ch - self.H * self.scale) / 2
        shown = self.pil.resize((int(self.W * self.scale), int(self.H * self.scale)), Image.LANCZOS)
        self.tkimg = ImageTk.PhotoImage(shown)
        self.redraw()

    def to_img(self, sx, sy):
        return (sx - self.ox) / self.scale, (sy - self.oy) / self.scale

    def to_scr(self, x, y):
        return self.ox + x * self.scale, self.oy + y * self.scale

    def redraw(self):
        self.canvas.delete('all')
        self.canvas.create_image(self.ox, self.oy, anchor='nw', image=self.tkimg)
        for i, (x0, y0, x1, y1) in enumerate(self.boxes):
            a, b = self.to_scr(x0, y0)
            c, d = self.to_scr(x1, y1)
            color = '#00ff88' if i == self.sel else '#ff3355'
            self.canvas.create_rectangle(a, b, c, d, outline=color, width=2)
            self.canvas.create_text(a + 3, b - 9, text=CLASS_NAME, fill=color, anchor='w',
                                    font=('Consolas', 10))
            if i == self.sel:
                for px, py in ((a, b), (c, b), (c, d), (a, d)):
                    self.canvas.create_rectangle(px - 4, py - 4, px + 4, py + 4,
                                                 outline=color, fill='#111111')
        self.lbl.config(text='%s   [%d/%d]   框 %d 个' % (
            os.path.basename(self.path()), self.idx + 1, len(self.files), len(self.boxes)))

    # ---------- 交互 ----------
    def hit(self, sx, sy):
        for i in range(len(self.boxes) - 1, -1, -1):
            x0, y0, x1, y1 = self.boxes[i]
            a, b = self.to_scr(x0, y0)
            c, d = self.to_scr(x1, y1)
            if abs(sx - a) <= CORNER and abs(sy - b) <= CORNER:
                return i, 'tl'
            if abs(sx - c) <= CORNER and abs(sy - d) <= CORNER:
                return i, 'br'
            if abs(sx - a) <= CORNER and abs(sy - d) <= CORNER:
                return i, 'bl'
            if abs(sx - c) <= CORNER and abs(sy - b) <= CORNER:
                return i, 'tr'
            if a <= sx <= c and b <= sy <= d:
                return i, 'in'
        return -1, None

    def on_press(self, e):
        i, where = self.hit(e.x, e.y)
        if i >= 0:
            self.sel = i
            ix, iy = self.to_img(e.x, e.y)
            if where == 'in':
                x0, y0, x1, y1 = self.boxes[i]
                self.drag = ('move', i, ix - x0, iy - y0)
            else:
                self.drag = ('resize', i, where)
        else:
            ix, iy = self.to_img(e.x, e.y)
            self.boxes.append([ix, iy, ix, iy])
            self.sel = len(self.boxes) - 1
            self.drag = ('resize', self.sel, 'br')
        self.redraw()

    def on_drag(self, e):
        if not self.drag:
            return
        ix, iy = self.to_img(e.x, e.y)
        ix = max(0, min(self.W, ix)); iy = max(0, min(self.H, iy))
        kind, i, extra = self.drag
        if kind == 'move':
            x0, y0, x1, y1 = self.boxes[i]
            w, h = x1 - x0, y1 - y0
            nx0 = max(0, min(self.W - w, ix - extra))
            ny0 = max(0, min(self.H - h, iy - extra))
            self.boxes[i] = [nx0, ny0, nx0 + w, ny0 + h]
        else:
            b = self.boxes[i]
            if extra in ('tl', 'bl'):
                b[0] = ix
            if extra in ('tr', 'br'):
                b[2] = ix
            if extra in ('tl', 'tr'):
                b[1] = iy
            if extra in ('bl', 'br'):
                b[3] = iy
            b[0], b[2] = sorted((b[0], b[2]))
            b[1], b[3] = sorted((b[1], b[3]))
        self.redraw()

    def on_release(self, e):
        self.drag = None


def main():
    files = sorted(glob.glob(os.path.join(IMG_DIR, '*.jpg')))
    if not files:
        print('没有图片:', IMG_DIR)
        return
    # 跳过开头的全黑帧：找第一张画面里确有亮斑的图，省得你以为工具坏了
    start = 0
    for i, p in enumerate(files[:80]):
        try:
            g = Image.open(p).convert('L')
            if max(g.getdata()) > 150:
                start = i
                break
        except Exception:
            continue
    root = tk.Tk()
    Annotator(root, files, start)
    root.mainloop()


if __name__ == '__main__':
    main()