import sys, json, math, colorsys, random
from dataclasses import dataclass, asdict
import numpy as np, cv2, ezdxf
from ezdxf import path as dxfpath
from PIL import Image, features
from PyQt6.QtCore import Qt, QTimer, QPointF, QRectF
from PyQt6.QtGui import QPainter, QColor, QPen, QAction, QPolygonF
from PyQt6.QtWidgets import *

ZONES = ("border", "fill")
EFFECTS = ["Chase CW", "Chase CCW", "Rainbow Flow", "Color Wipe", "Breathing", "Twinkle", "Strobe", "Solid Dual-Color"]

@dataclass
class LedNode:
    id: int; x: float; y: float; zone: str; port: int = 1; order_index: int = 0
    selected: bool = False; r: int = 0; g: int = 0; b: int = 0

class ProjectData:
    def __init__(self):
        self.leds, self.rings = [], []
        self.controller, self.order, self.gamma = "T-1000S", "GRB", 2.2
        self.clips = {"border": dict(fx="Chase CW", speed=1.0, bright=1.0, c1="#FFB800", c2="#201000"),
                      "fill": dict(fx="Rainbow Flow", speed=1.0, bright=1.0, c1="#00D4FF", c2="#FF0080")}
    def capacity(self): return (1, 2048) if self.controller == "T-1000S" else (8, 1024)
    def reindex(self):
        ports, size = self.capacity()
        self.leds.sort(key=lambda n: n.order_index)
        for i, n in enumerate(self.leds):
            n.id = n.order_index = i
            n.port = i // size + 1   # ports above capacity are refused at export
    def dump(self):
        d = dict(self.__dict__); d["leds"] = [asdict(n) for n in self.leds]
        d["rings"] = [r.tolist() for r in self.rings]; return json.dumps(d)
    def load(self, s):
        d = json.loads(s)
        d["leds"] = [LedNode(**n) for n in d["leds"]]
        d["rings"] = [np.array(r, np.float32) for r in d["rings"]]
        self.__dict__.update(d)

    def automap(self, spacing, inset):
        if not self.rings: return
        pts = []
        for ring in self.rings:
            closed = np.vstack([ring, ring[:1]])
            seg = np.hypot(*np.diff(closed, axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)])
            for t in np.arange(0, cum[-1] - spacing / 2, spacing):
                pts.append((np.interp(t, cum, closed[:, 0]), np.interp(t, cum, closed[:, 1]), "border"))
        allp = np.vstack(self.rings); lo = allp.min(0) - 2; size = (allp.max(0) - lo + 3).astype(int)
        if size.max() > 8000: raise ValueError("Artwork exceeds 8000 mm; scale it down.")
        mask = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillPoly(mask, [np.round(r - lo).astype(np.int32) for r in self.rings], 255)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5); flip = False
        for y in np.arange(spacing / 2, size[1], spacing):
            xs = [x for x in np.arange(spacing / 2, size[0], spacing) if dist[int(y), int(x)] >= inset]
            runs = []
            for x in xs:
                if not runs or x - runs[-1][-1] > 1.8 * spacing: runs.append([x])
                else: runs[-1].append(x)
            if not runs: continue
            if flip: runs = [r[::-1] for r in runs[::-1]]   # gap-aware serpentine
            flip = not flip
            pts += [(x + lo[0], y + lo[1], "fill") for r in runs for x in r]
        self.leds = [LedNode(i, float(x), float(y), z, order_index=i) for i, (x, y, z) in enumerate(pts)]
        self.reindex()

    def evaluate(self, frame):
        groups = {z: [n for n in self.leds if n.zone == z] for z in ZONES}
        for z, nodes in groups.items():
            c = self.clips[z]; t = frame / 25 * c["speed"]; count = max(len(nodes), 1)
            a, b = (np.array(QColor(c[k]).getRgb()[:3]) for k in ("c1", "c2"))
            for i, n in enumerate(nodes):
                p = i / count; fx = c["fx"]
                if fx == "Rainbow Flow": col = np.array(colorsys.hsv_to_rgb((p - t * .25) % 1, 1, 1)) * 255
                else:
                    if fx.startswith("Chase"): k = max(0, 1 - ((t * 20 + (i if fx == "Chase CCW" else -i)) % 16) / 8)
                    elif fx == "Color Wipe": k = float(p <= (t * .5) % 1)
                    elif fx == "Breathing": k = .5 + .5 * math.sin(t * math.pi)
                    elif fx == "Twinkle": k = float(random.Random(i * 9973 + int(t * 8)).random() > .7)
                    elif fx == "Strobe": k = float(int(t * 8) % 2 == 0)
                    else: k = float((i // 4) % 2 == 0)
                    col = b + (a - b) * k
                n.r, n.g, n.b = (int(v * c["bright"]) for v in col)

class Canvas(QWidget):
    def __init__(self, win):
        super().__init__(); self.win = win; self.zoom = 1.0; self.off = QPointF(40, 40)
        self.mode = "select"; self.drag = None; self.box = None; self.seq = 0; self.space = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    def scr(self, x, y): return QPointF(x, y) * self.zoom + self.off
    def world(self, p): return (p - self.off) / self.zoom
    def hit(self, p):
        for n in reversed(self.win.data.leds):
            d = self.scr(n.x, n.y) - p
            if math.hypot(d.x(), d.y()) < 9: return n
    def paintEvent(self, e):
        q = QPainter(self); q.setRenderHint(QPainter.RenderHint.Antialiasing)
        q.fillRect(self.rect(), QColor("#111114")); data = self.win.data
        q.setPen(QPen(QColor("#44444c"), 1))
        for r in data.rings: q.drawPolygon(QPolygonF([self.scr(float(x), float(y)) for x, y in r]))
        if self.win.wires.isChecked():
            q.setPen(QPen(QColor(0, 212, 255, 90), 1))
            for a, b in zip(data.leds, data.leds[1:]):
                if a.port == b.port: q.drawLine(self.scr(a.x, a.y), self.scr(b.x, b.y))
        rad = max(2.0, 6 * self.zoom)
        for n in data.leds:
            p = self.scr(n.x, n.y); q.setPen(Qt.PenStyle.NoPen)
            for scale, alpha in ((2.2, 45), (1, 255)):
                q.setBrush(QColor(n.r, n.g, n.b, alpha)); q.drawEllipse(p, rad * scale, rad * scale)
            if n.selected:
                q.setPen(QPen(QColor("white"), 2)); q.setBrush(Qt.BrushStyle.NoBrush); q.drawEllipse(p, rad + 3, rad + 3)
            if self.win.nums.isChecked():
                q.setPen(QColor("#ddd")); q.drawText(p + QPointF(5, -5), f"{n.id + 1}" + (f" P{n.port}" if n.id % 1024 == 0 else ""))
        if self.box:
            q.setPen(QPen(QColor("#00D4FF"), 1, Qt.PenStyle.DashLine)); q.setBrush(Qt.BrushStyle.NoBrush); q.drawRect(self.box)
    def wheelEvent(self, e):
        p = e.position(); w = self.world(p)
        self.zoom = min(20, max(.05, self.zoom * (1.15 if e.angleDelta().y() > 0 else 1 / 1.15)))
        self.off = p - w * self.zoom; self.update()
    def mousePressEvent(self, e):
        p = e.position(); d = self.win.data
        if e.button() == Qt.MouseButton.MiddleButton or self.space: self.drag = ("pan", p); return
        if e.button() != Qt.MouseButton.LeftButton: return
        n = self.hit(p)
        if self.mode == "add":
            self.win.snapshot(); w = self.world(p); k = len(d.leds)
            d.leds.append(LedNode(k, w.x(), w.y(), "fill", order_index=k)); d.reindex()
        elif self.mode == "reorder":
            if n and n.order_index >= self.seq:
                self.win.snapshot(); d.leds.remove(n); d.leds.insert(self.seq, n)
                for i, m in enumerate(d.leds): m.order_index = i
                d.reindex(); self.seq += 1
        elif n:
            if not n.selected:
                for m in d.leds: m.selected = m is n
            self.win.snapshot(); self.drag = ("move", p)
        else: self.drag = ("box", p)
        self.win.refresh()
    def mouseMoveEvent(self, e):
        if not self.drag: return
        kind, start = self.drag; p = e.position(); delta = p - start
        if kind == "box": self.box = QRectF(start, p).normalized()
        else:
            if kind == "pan": self.off += delta
            else:
                for n in self.win.data.leds:
                    if n.selected: n.x += delta.x() / self.zoom; n.y += delta.y() / self.zoom
            self.drag = (kind, p)
        self.update()
    def mouseReleaseEvent(self, e):
        if self.drag and self.drag[0] == "box":
            for n in self.win.data.leds: n.selected = bool(self.box and self.box.contains(self.scr(n.x, n.y)))
        self.drag = self.box = None; self.win.refresh()
    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat(): self.space = True
        elif e.key() == Qt.Key.Key_Delete:
            self.win.snapshot(); d = self.win.data
            d.leds = [n for n in d.leds if not n.selected]; d.reindex(); self.win.refresh()
    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat(): self.space = False

class Main(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("PixelLED Studio Pro v2"); self.resize(1300, 800)
        self.data = ProjectData(); self.undo_s, self.redo_s = [], []; self.header = self.footer = b""
        self.canvas = Canvas(self); self.setCentralWidget(self.canvas); self.build_ui()
        self.timer = QTimer(self); self.timer.timeout.connect(lambda: self.slider.setValue((self.slider.value() + 1) % 300))
        self.demo(); self.timer.start(40)

    def act(self, menu, bar, text, fn, key=None):
        a = QAction(text, self); a.triggered.connect(lambda _=False: self.safe(fn))
        if key: a.setShortcut(key)
        menu.addAction(a); bar.addAction(a)
    def safe(self, fn):
        try: fn(); self.refresh()
        except Exception as ex: QMessageBox.warning(self, "Error", str(ex))
    def dock(self, title, area):
        w = QWidget(); f = QFormLayout(w); d = QDockWidget(title); d.setWidget(w); self.addDockWidget(area, d); return f
    def build_ui(self):
        m = self.menuBar(); bar = self.addToolBar("Actions")
        file, edit, tools = m.addMenu("File"), m.addMenu("Edit"), m.addMenu("Tools")
        for menu, text, fn, key in [
            (file, "New", self.new, "Ctrl+N"), (file, "Import", self.import_art, "Ctrl+I"),
            (file, "Open", self.open, "Ctrl+O"), (file, "Save", self.save, "Ctrl+S"),
            (edit, "Undo", lambda: self.history(self.undo_s, self.redo_s), "Ctrl+Z"),
            (edit, "Redo", lambda: self.history(self.redo_s, self.undo_s), "Ctrl+Y"),
            (tools, "Select", lambda: self.mode("select"), "V"), (tools, "Add LED", lambda: self.mode("add"), "A"),
            (tools, "Re-Order", lambda: self.mode("reorder"), "R"), (tools, "Auto-Map", self.automap, None),
            (file, "Export", self.export, "Ctrl+E"), (tools, ".led Header Calibrator", self.calibrate, None),
            (tools, "Help", self.help, "F1")]:
            self.act(menu, bar, text, fn, key)
        hw = self.addToolBar("Hardware")
        self.ctrl, self.ic, self.order = QComboBox(), QComboBox(), QComboBox()
        for c, items in ((self.ctrl, ["T-1000S", "T-8000"]), (self.ic, ["WS2811", "WS2812B", "UCS1903", "TM1809", "DMX512"]), (self.order, ["GRB", "RGB", "BGR", "BRG"])):
            c.addItems(items); hw.addWidget(c)
        self.ctrl.currentTextChanged.connect(self.set_ctrl)
        self.order.currentTextChanged.connect(lambda v: setattr(self.data, "order", v))
        self.gamma = QDoubleSpinBox(); self.gamma.setRange(1, 3.5); self.gamma.setSingleStep(.1); self.gamma.setValue(2.2)
        self.gamma.valueChanged.connect(lambda v: setattr(self.data, "gamma", v)); hw.addWidget(QLabel(" Gamma ")); hw.addWidget(self.gamma); hw.addWidget(QLabel(" 25 FPS"))
        left = self.dock("Mapping & Power", Qt.DockWidgetArea.LeftDockWidgetArea)
        self.spacing, self.inset = QSpinBox(), QSpinBox()
        for s, v, name in ((self.spacing, 30, "Spacing mm"), (self.inset, 20, "Inset mm")):
            s.setRange(5, 200); s.setValue(v); left.addRow(name, s)
        self.wires, self.nums = QCheckBox("Wiring"), QCheckBox("Index / ports")
        for c in (self.wires, self.nums): c.toggled.connect(self.canvas.update); left.addRow(c)
        self.stats = QLabel(); left.addRow(self.stats)
        right = self.dock("Effect Inspector", Qt.DockWidgetArea.RightDockWidgetArea)
        self.zone, self.fx = QComboBox(), QComboBox(); self.zone.addItems(ZONES); self.fx.addItems(EFFECTS)
        self.speed, self.bright = QDoubleSpinBox(), QDoubleSpinBox(); self.speed.setRange(.1, 5); self.bright.setRange(0, 1); self.bright.setSingleStep(.1)
        for name, w in (("Zone", self.zone), ("Effect", self.fx), ("Speed", self.speed), ("Brightness", self.bright)): right.addRow(name, w)
        for key, name in (("c1", "Primary color"), ("c2", "Secondary color")):
            btn = QPushButton(name); btn.clicked.connect(lambda _, k=key: self.pick(k)); right.addRow(btn)
        self.fx.currentTextChanged.connect(lambda v: self.clip("fx", v)); self.speed.valueChanged.connect(lambda v: self.clip("speed", v)); self.bright.valueChanged.connect(lambda v: self.clip("bright", v))
        self.zone.currentTextChanged.connect(self.show_clip)
        t = self.addToolBar("Timeline"); self.addToolBarBreak(); self.addToolBar(Qt.ToolBarArea.BottomToolBarArea, t)
        play = QAction("Play/Pause", self); play.setShortcut("P"); play.triggered.connect(lambda: self.timer.stop() if self.timer.isActive() else self.timer.start(40)); t.addAction(play)
        self.slider = QSlider(Qt.Orientation.Horizontal); self.slider.setRange(0, 299); self.tc = QLabel()
        self.slider.valueChanged.connect(self.render_frame); t.addWidget(self.slider); t.addWidget(self.tc)

    def set_ctrl(self, v): self.data.controller = v; self.data.reindex(); self.refresh()
    def clip(self, k, v): self.data.clips[self.zone.currentText()][k] = v; self.render_frame()
    def show_clip(self):
        c = self.data.clips[self.zone.currentText()]
        for w, fn, v in ((self.fx, self.fx.setCurrentText, c["fx"]), (self.speed, self.speed.setValue, c["speed"]), (self.bright, self.bright.setValue, c["bright"])):
            w.blockSignals(True); fn(v); w.blockSignals(False)
    def pick(self, k):
        c = QColorDialog.getColor(QColor(self.data.clips[self.zone.currentText()][k]), self)
        if c.isValid(): self.clip(k, c.name())
    def render_frame(self, *_):
        f = self.slider.value(); self.data.evaluate(f); self.tc.setText(f" {f}/299  {f / 25:05.2f}s "); self.canvas.update()
    def refresh(self):
        n = len(self.data.leds); amps = n * .06; ports, size = self.data.capacity()
        sel = next((m for m in self.data.leds if m.selected), None)
        self.stats.setText(f"LEDs: {n} / {ports * size}\nMax current: {amps:.1f} A\n5V: {amps * 5:.0f} W   12V: {amps * 12:.0f} W\n"
                           + ("OVER CAPACITY\n" if n > ports * size else "")
                           + (f"Node {sel.id + 1}: {sel.x:.0f},{sel.y:.0f} {sel.zone} P{sel.port}" if sel else ""))
        self.render_frame()
    def mode(self, m): self.canvas.mode = m; self.canvas.seq = 0; self.statusBar().showMessage(f"Mode: {m}")
    def snapshot(self): self.undo_s = (self.undo_s + [self.data.dump()])[-50:]; self.redo_s.clear()
    def history(self, src, dst):
        if src: dst.append(self.data.dump()); self.data.load(src.pop()); self.sync()
    def sync(self):
        for w, v in ((self.ctrl, self.data.controller), (self.order, self.data.order)): w.setCurrentText(v)
        self.gamma.setValue(self.data.gamma); self.show_clip(); self.refresh()
    def automap(self): self.snapshot(); self.data.automap(self.spacing.value(), self.inset.value())
    def demo(self):
        self.data.rings = [np.array([(0, 600), (200, 0), (300, 0), (500, 600), (390, 600), (345, 460), (155, 460), (110, 600)], np.float32),
                           np.array([(185, 360), (315, 360), (250, 150)], np.float32)]
        self.data.automap(30, 20); self.show_clip(); self.refresh()
    def new(self): self.snapshot(); self.data.leds, self.data.rings = [], []

    def import_art(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import", "", "Art (*.dxf *.png *.jpg *.bmp)")
        if not p: return
        if p.lower().endswith(".dxf"):
            rings = []
            for e in ezdxf.readfile(p).modelspace():
                try: path = dxfpath.make_path(e)
                except TypeError: continue
                for sub in path.sub_paths():
                    pts = [(v.x, -v.y) for v in sub.flattening(1.0)]
                    if len(pts) > 2: rings.append(np.array(pts, np.float32))
        else:
            im = np.array(Image.open(p).convert("L"))
            _, bw = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if bw[0].mean() > 127: bw = 255 - bw
            cs, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            rings = [cv2.approxPolyDP(c, 1, True)[:, 0].astype(np.float32) for c in cs if cv2.contourArea(c) > 50]
        if not rings: raise ValueError("No closed shapes found.")
        width, ok = QInputDialog.getDouble(self, "Size", "Real width (mm):", 600, 50, 7000)
        if not ok: return
        allp = np.vstack(rings); lo = allp.min(0); k = width / max(float(np.ptp(allp[:, 0])), 1e-6)
        self.snapshot(); self.data.rings = [(r - lo) * k for r in rings]
        self.data.automap(self.spacing.value(), self.inset.value()); self.timer.start(40)

    def save(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save", "", "Project (*.json)")
        if p:
            with open(p, "w", encoding="utf-8") as f: f.write(self.data.dump())
    def open(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open", "", "Project (*.json)")
        if p:
            with open(p, encoding="utf-8") as f: s = f.read()
            self.snapshot(); self.data.load(s); self.sync()

    def calibrate(self):
        a, _ = QFileDialog.getOpenFileName(self, "LEDEdit sample 1", "", "LED (*.led)")
        b, _ = QFileDialog.getOpenFileName(self, "LEDEdit sample 2 (different colors)", "", "LED (*.led)")
        if not (a and b): return
        with open(a, "rb") as fa, open(b, "rb") as fb: x, y = fa.read(), fb.read()
        def common(u, v):
            n = 0
            while n < min(len(u), len(v)) and u[n] == v[n]: n += 1
            return n
        h, t = common(x, y), common(x[::-1], y[::-1])
        msg = f"Common header: {h} bytes\n{x[:min(h, 64)].hex(' ')}\nCommon footer: {t} bytes\nUse these?"
        if QMessageBox.question(self, "Hex diff", msg) == QMessageBox.StandardButton.Yes:
            self.header, self.footer = x[:h], x[len(x) - t:]
            out, _ = QFileDialog.getSaveFileName(self, "Save calibration", "led_header.json", "JSON (*.json)")
            if out:
                with open(out, "w") as f: json.dump({"header": self.header.hex(), "footer": self.footer.hex()}, f)

    def frames(self):
        for f in range(300):
            self.data.evaluate(f); yield f

    def export(self):
        d = self.data; ports, size = d.capacity()
        if not d.leds or len(d.leds) > ports * size: raise ValueError("No LEDs, or over controller capacity.")
        kind, ok = QInputDialog.getItem(self, "Export", "Format:", [".led", ".mp4", ".avif"], 0, False)
        if not ok: return
        if kind == ".led":
            folder = QFileDialog.getExistingDirectory(self, "Output folder")
            if not folder: return
            lut = [round((i / 255) ** d.gamma * 255) for i in range(256)]
            used = sorted({n.port for n in d.leds}); bufs = {p: bytearray(self.header) for p in used}
            for _ in self.frames():
                for port in used:
                    nodes = [n for n in d.leds if n.port == port]
                    for n in nodes: bufs[port] += bytes(lut[getattr(n, c.lower())] for c in d.order)
                    bufs[port] += bytes((size - len(nodes)) * 3)   # frame stride = port capacity * 3
            for port, buf in bufs.items():
                if not any(buf): raise ValueError("Output is all zero bytes; check brightness.")
                with open(f"{folder}/{port - 1:02d}_1.led", "wb") as f: f.write(buf + self.footer)
        else:
            p, _ = QFileDialog.getSaveFileName(self, "Export", "show" + kind, f"*{kind}")
            if not p: return
            if kind == ".avif" and not features.check("avif"): raise RuntimeError("AVIF codec is unavailable.")
            xy = np.array([(n.x, n.y) for n in d.leds]); lo = xy.min(0) - 20
            k = min(1.0, 1280 / float((xy.max(0) - lo + 20).max()))
            w, h = (int(v) // 2 * 2 + 2 for v in (xy.max(0) - lo + 20) * k)
            def draw():
                img = np.zeros((h, w, 3), np.uint8)
                for n in d.leds: cv2.circle(img, (int((n.x - lo[0]) * k), int((n.y - lo[1]) * k)), max(2, int(6 * k)), (n.r, n.g, n.b), -1, cv2.LINE_AA)
                return img
            imgs = (draw() for _ in self.frames())
            if kind == ".mp4":
                vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
                if not vw.isOpened(): raise RuntimeError("MP4 encoder could not be opened.")
                for img in imgs: vw.write(img[:, :, ::-1].copy())
                vw.release()
            else:
                pil = [Image.fromarray(i) for i in imgs]
                pil[0].save(p, save_all=True, append_images=pil[1:], duration=40)
        QMessageBox.information(self, "Export", "Done.")

    def help(self):
        QMessageBox.information(self, "Help", "V select, A add, R re-order (click LEDs in wiring order), Delete removes, P play/pause.\n"
                                "Wheel zooms; middle-drag or Space+drag pans.\nCalibrate .led against LEDEdit samples before using on hardware.")

if __name__ == "__main__":
    app = QApplication(sys.argv); app.setStyle("Fusion")
    app.setStyleSheet("QWidget{background:#1B1B20;color:#eee} QToolButton:hover,QPushButton:hover{color:#00D4FF} QDockWidget::title{color:#FFB800;padding:4px}")
    w = Main(); w.show(); sys.exit(app.exec())
