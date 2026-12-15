"""Conversor LAZ/LAS a PLY y E57, con visor 3D y caja de recorte (2H PRO)."""
import math
import os
import shutil
import sys
import threading
import time
import traceback

import numpy as np
import laspy

APP_NAME = "Conversor LAZ"
APP_VERSION = "2.0.0"
CHUNK = 1_000_000
BRAND = "#F5145F"


def resource(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "assets", name)


def fmt_int(n):
    return f"{int(n):,}".replace(",", ".")


# ==========================================================================
# Conversión
# ==========================================================================

def _has_rgb(header):
    return "red" in header.point_format.dimension_names


def _rgb8(r, g, b, shift):
    """Convierte color LAS (8 o 16 bits) a 8 bits. Detecta la profundidad la primera vez."""
    r, g, b = (np.asarray(a, dtype=np.uint16) for a in (r, g, b))
    if shift is None:
        top = max(r.max(initial=0), g.max(initial=0), b.max(initial=0))
        shift = 8 if top > 255 else 0
    conv = lambda a: np.minimum(a >> shift, 255).astype(np.uint8)
    return conv(r), conv(g), conv(b), shift


def _inside(x, y, z, box):
    if box is None:
        return None
    (x0, y0, z0), (x1, y1, z1) = box
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)


def _extent(header, box):
    lo, hi = np.asarray(header.mins, float), np.asarray(header.maxs, float)
    if box is not None:
        lo, hi = np.maximum(lo, box[0]), np.minimum(hi, box[1])
    return lo, hi


def _ply_layout(opt, rgb):
    ft, tname = ("<f8", "double") if opt["double"] else ("<f4", "float")
    fields = [("x", ft), ("y", ft), ("z", ft)]
    props = [f"property {tname} x", f"property {tname} y", f"property {tname} z"]
    if rgb:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        props += ["property uchar red", "property uchar green", "property uchar blue"]
    if opt["intensity"]:
        fields.append(("intensity", "<u2"))
        props.append("property ushort intensity")
    if opt["classification"]:
        fields.append(("classification", "u1"))
        props.append("property uchar classification")
    return np.dtype(fields), props


def _ply_header(n, props, off, centered):
    lines = ["ply", "format binary_little_endian 1.0", f"comment generado por {APP_NAME} {APP_VERSION}"]
    if centered:
        lines.append(f"comment offset {off[0]:.0f} {off[1]:.0f} {off[2]:.0f}")
    lines += [f"element vertex {n}", *props, "end_header"]
    return ("\n".join(lines) + "\n").encode("ascii")


def to_ply(src, dst, opt, progress=lambda p: None, box=None):
    """PLY binario. opt: double, center, rgb, intensity, classification.
    box: ((xmin, ymin, zmin), (xmax, ymax, zmax)) para exportar solo esa zona."""
    with laspy.open(src) as f:
        h = f.header
        n = h.point_count
        if n == 0:
            raise ValueError("el archivo no tiene puntos")
        rgb = opt["rgb"] and _has_rgb(h)
        lo, hi = _extent(h, box)
        off = np.round((lo + hi) / 2) if opt["center"] else np.zeros(3)
        dtype, props = _ply_layout(opt, rgb)
        # Con caja no se sabe cuántos puntos habrá: el cuerpo va a un temporal
        body = dst + ".tmp" if box is not None else None
        count = done = 0
        shift = None
        out = open(body or dst, "wb")
        try:
            if body is None:
                out.write(_ply_header(n, props, off, opt["center"]))
            for pts in f.chunk_iterator(CHUNK):
                x, y, z = np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)
                done += len(x)
                m = _inside(x, y, z, box)
                if m is not None:
                    if not m.any():
                        progress(done / n)
                        continue
                    x, y, z = x[m], y[m], z[m]
                pick = (lambda d: np.asarray(d)[m]) if m is not None else np.asarray
                a = np.empty(len(x), dtype=dtype)
                a["x"], a["y"], a["z"] = x - off[0], y - off[1], z - off[2]
                if rgb:
                    a["red"], a["green"], a["blue"], shift = _rgb8(pick(pts.red), pick(pts.green), pick(pts.blue), shift)
                if opt["intensity"]:
                    a["intensity"] = pick(pts.intensity)
                if opt["classification"]:
                    a["classification"] = pick(pts.classification)
                out.write(a.tobytes())
                count += len(x)
                progress(done / n)
        finally:
            out.close()
        if body is not None:
            try:
                if count == 0:
                    raise ValueError("no hay puntos dentro de la caja")
                with open(dst, "wb") as o, open(body, "rb") as b:
                    o.write(_ply_header(count, props, off, opt["center"]))
                    shutil.copyfileobj(b, o, 16 << 20)
            finally:
                os.remove(body)
    return {"points": count, "rgb": rgb}


def to_e57(src, dst, opt, progress=lambda p: None, box=None):
    """E57 con un solo scan.

    pye57 guarda las coordenadas en precisión simple, así que los puntos se
    guardan relativos al centro de la nube y el centro va en la pose del scan
    (traslación en doble precisión). Los lectores aplican la pose y recuperan
    las coordenadas originales.
    """
    import pye57

    with laspy.open(src) as f:
        h = f.header
        n = h.point_count
        if n == 0:
            raise ValueError("el archivo no tiene puntos")
        rgb = opt["rgb"] and _has_rgb(h)
        X, Y, Z, I, R, G, B = [], [], [], [], [], [], []
        done = 0
        shift = None
        for pts in f.chunk_iterator(CHUNK):
            x, y, z = np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)
            done += len(x)
            m = _inside(x, y, z, box)
            if m is not None:
                if not m.any():
                    progress(0.6 * done / n)
                    continue
                x, y, z = x[m], y[m], z[m]
            pick = (lambda d: np.asarray(d)[m]) if m is not None else np.asarray
            X.append(x); Y.append(y); Z.append(z)
            if opt["intensity"]:
                I.append(pick(pts.intensity).astype(np.float32))
            if rgb:
                r, g, b, shift = _rgb8(pick(pts.red), pick(pts.green), pick(pts.blue), shift)
                R.append(r); G.append(g); B.append(b)
            progress(0.6 * done / n)
    if not X:
        raise ValueError("no hay puntos dentro de la caja")

    x, y, z = np.concatenate(X), np.concatenate(Y), np.concatenate(Z)
    c = np.round([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2, (z.min() + z.max()) / 2])
    data = {"cartesianX": x - c[0], "cartesianY": y - c[1], "cartesianZ": z - c[2]}
    del X, Y, Z
    if opt["intensity"]:
        data["intensity"] = np.concatenate(I)
    if rgb:
        data["colorRed"], data["colorGreen"], data["colorBlue"] = (np.concatenate(v) for v in (R, G, B))

    if os.path.exists(dst):
        os.remove(dst)
    progress(0.65)
    e = pye57.E57(dst, mode="w")
    try:
        e.write_scan_raw(
            data,
            name=os.path.splitext(os.path.basename(src))[0],
            rotation=np.array([1.0, 0.0, 0.0, 0.0]),
            translation=c,
        )
    finally:
        e.close()
    progress(1.0)
    return {"points": len(x), "rgb": rgb}


CONVERTERS = {"ply": to_ply, "e57": to_e57}


def load_preview(src, budget, progress=lambda p: None):
    """Lee una muestra regular de como máximo `budget` puntos para el visor."""
    with laspy.open(src) as f:
        h = f.header
        n = h.point_count
        if n == 0:
            raise ValueError("el archivo no tiene puntos")
        step = max(1, math.ceil(n / budget))
        rgb = _has_rgb(h)
        xyz, col, inten, cls = [], [], [], []
        done = 0
        shift = None
        for pts in f.chunk_iterator(CHUNK):
            s = slice((-done) % step, None, step)
            xyz.append(np.c_[np.asarray(pts.x)[s], np.asarray(pts.y)[s], np.asarray(pts.z)[s]])
            if rgb:
                r, g, b, shift = _rgb8(np.asarray(pts.red)[s], np.asarray(pts.green)[s], np.asarray(pts.blue)[s], shift)
                col.append(np.c_[r, g, b])
            inten.append(np.asarray(pts.intensity)[s])
            cls.append(np.asarray(pts.classification)[s])
            done += len(pts)
            progress(done / n)
    return {
        "path": src, "n": n, "step": step,
        "xyz": np.concatenate(xyz),
        "rgb": np.concatenate(col) if rgb else None,
        "intensity": np.concatenate(inten),
        "cls": np.concatenate(cls),
        "mins": np.asarray(h.mins, float), "maxs": np.asarray(h.maxs, float),
        "version": str(h.version), "format": h.point_format.id,
    }


# ==========================================================================
# Interfaz (Qt)
# ==========================================================================

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

from PySide6.QtCore import Qt, QObject, Signal, QTimer  # noqa: E402
from PySide6.QtGui import QIcon, QPixmap, QColor, QPalette, QVector3D  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QMainWindow, QWidget, QTabWidget, QLabel, QPushButton, QCheckBox,
    QComboBox, QDoubleSpinBox, QSlider, QGroupBox, QGridLayout, QHBoxLayout, QVBoxLayout,
    QFileDialog, QMessageBox, QProgressBar, QScrollArea, QTreeWidget, QTreeWidgetItem,
    QLineEdit, QColorDialog, QHeaderView, QSizePolicy, QAbstractItemView,
)
import pyqtgraph.opengl as gl  # noqa: E402
from OpenGL.GL import GL_DEPTH_TEST, GL_BLEND, GL_CULL_FACE  # noqa: E402

EXTS = (".laz", ".las")
LAS_FILTER = "Nubes LAS/LAZ (*.laz *.las);;Todos (*.*)"

CLASS_COLORS = {
    0: (0.62, 0.62, 0.62), 1: (0.75, 0.75, 0.75), 2: (0.66, 0.46, 0.26), 3: (0.62, 0.85, 0.45),
    4: (0.33, 0.72, 0.30), 5: (0.10, 0.50, 0.16), 6: (0.92, 0.30, 0.24), 7: (1.00, 0.40, 0.80),
    8: (0.95, 0.85, 0.20), 9: (0.22, 0.48, 0.96), 10: (0.60, 0.60, 0.20), 11: (0.40, 0.40, 0.40),
    17: (0.80, 0.60, 0.90), 18: (1.00, 0.40, 0.80),
}


def ramp(t):
    """Escala de color para elevación: azul → cian → verde → amarillo → rojo."""
    stops = np.array([0, 0.25, 0.5, 0.75, 1.0])
    cols = np.array([[0.20, 0.10, 0.65], [0.10, 0.60, 0.95], [0.25, 0.85, 0.40], [0.98, 0.82, 0.15], [0.90, 0.15, 0.10]])
    return np.stack([np.interp(t, stops, cols[:, k]) for k in range(3)], axis=1)


def normalize(v):
    lo, hi = np.percentile(v, [2, 98]) if len(v) else (0, 1)
    if hi <= lo:
        hi = lo + 1
    return np.clip((v - lo) / (hi - lo), 0, 1)


class Bridge(QObject):
    progress = Signal(float, str)
    row = Signal(str, str)
    finished = Signal(object)
    failed = Signal(str)


def run_bg(fn, bridge):
    def target():
        try:
            bridge.finished.emit(fn())
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            bridge.failed.emit(str(e))
    threading.Thread(target=target, daemon=True).start()


class ExportOptions(QWidget):
    """Formatos y opciones de exportación (compartido por las dos pestañas)."""

    def __init__(self):
        super().__init__()
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        self.ply = QCheckBox("PLY (binario)"); self.ply.setChecked(True)
        self.e57 = QCheckBox("E57")
        self.rgb = QCheckBox("Color RGB (si existe)"); self.rgb.setChecked(True)
        self.inten = QCheckBox("Intensidad"); self.inten.setChecked(True)
        self.cls = QCheckBox("Clasificación (solo PLY)")
        self.prec = QComboBox(); self.prec.addItems(["double", "float"])
        self.center = QCheckBox("Recentrar PLY en el origen")
        g.addWidget(QLabel("<b>Formato</b>"), 0, 0)
        g.addWidget(self.ply, 1, 0)
        g.addWidget(self.e57, 2, 0)
        g.addWidget(QLabel("<b>Datos</b>"), 0, 1)
        g.addWidget(self.rgb, 1, 1)
        g.addWidget(self.inten, 2, 1)
        g.addWidget(self.cls, 3, 1)
        pr = QHBoxLayout(); pr.addWidget(QLabel("Coordenadas PLY:")); pr.addWidget(self.prec); pr.addStretch()
        g.addLayout(pr, 4, 0, 1, 2)
        g.addWidget(self.center, 5, 0, 1, 2)

    def formats(self):
        return [f for f, c in (("ply", self.ply), ("e57", self.e57)) if c.isChecked()]

    def options(self):
        return {
            "rgb": self.rgb.isChecked(), "intensity": self.inten.isChecked(),
            "classification": self.cls.isChecked(), "double": self.prec.currentText() == "double",
            "center": self.center.isChecked(),
        }


# --------------------------------------------------------------------------
# Visor
# --------------------------------------------------------------------------

class ViewerTab(QWidget):
    def __init__(self):
        super().__init__()
        self.d = None            # datos de la vista previa
        self.busy = False
        self.single = QColor(BRAND)
        self.base = None         # colores base (N,4) float32
        self.pos = None          # posiciones locales (N,3) float32
        self.center = np.zeros(3)
        self.bmin = np.zeros(3)
        self.bmax = np.ones(3)
        self.timer = QTimer(self, singleShot=True, interval=40, timeout=self.redraw)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        # --- vista 3D ---
        left = QVBoxLayout()
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(QColor(18, 18, 22))
        self.view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.scatter = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=2, color=(0, 0, 0, 0), pxMode=True, glOptions="opaque")
        self.view.addItem(self.scatter)
        self.boxitem = gl.GLLinePlotItem(pos=np.zeros((2, 3)), mode="lines", width=2, antialias=True,
                                         color=QColor(BRAND).getRgbF(),
                                         glOptions={GL_DEPTH_TEST: False, GL_BLEND: False, GL_CULL_FACE: False})
        self.boxitem.setDepthValue(10)
        self.boxitem.setVisible(False)
        self.view.addItem(self.boxitem)
        left.addWidget(self.view, 1)
        hint = QLabel("Arrastrar: girar · Rueda: zoom · Ctrl + arrastrar o botón central: desplazar · "
                      "Arrastra un .laz/.las a la ventana para abrirlo")
        hint.setStyleSheet("color:#777;padding:4px 6px")
        left.addWidget(hint)
        lay.addLayout(left, 1)

        # --- panel lateral ---
        panel = QWidget()
        pv = QVBoxLayout(panel)

        # Nube
        gb = QGroupBox("Nube de puntos")
        v = QVBoxLayout(gb)
        self.b_open = QPushButton("Abrir nube…")
        self.b_open.setObjectName("primary")
        self.b_open.clicked.connect(self.pick)
        v.addWidget(self.b_open)
        self.info = QLabel("Ninguna nube abierta.")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.info)
        r = QHBoxLayout()
        r.addWidget(QLabel("Máx. puntos en vista (millones):"))
        self.budget = QDoubleSpinBox(); self.budget.setRange(0.1, 30); self.budget.setSingleStep(0.5); self.budget.setValue(3)
        r.addWidget(self.budget)
        v.addLayout(r)
        self.b_reload = QPushButton("Recargar con este límite")
        self.b_reload.clicked.connect(lambda: self.d and self.open(self.d["path"]))
        v.addWidget(self.b_reload)
        self.load_bar = QProgressBar(); self.load_bar.setMaximum(1000); self.load_bar.setVisible(False)
        v.addWidget(self.load_bar)
        pv.addWidget(gb)

        # Visualización
        gb = QGroupBox("Visualización")
        g = QGridLayout(gb)
        self.mode = QComboBox()
        self.mode.addItems(["Color RGB", "Elevación", "Intensidad", "Clasificación", "Color único"])
        self.mode.currentIndexChanged.connect(self.recolor)
        self.b_color = QPushButton("Elegir color…")
        self.b_color.clicked.connect(self.pick_color)
        self.size = QDoubleSpinBox(); self.size.setRange(0.5, 20); self.size.setSingleStep(0.5); self.size.setValue(2)
        self.size.setSuffix(" px")
        self.size.valueChanged.connect(self.schedule)
        self.bg = QComboBox(); self.bg.addItems(["Negro", "Gris", "Blanco"])
        self.bg.currentIndexChanged.connect(self.set_bg)
        g.addWidget(QLabel("Colorear por:"), 0, 0); g.addWidget(self.mode, 0, 1)
        g.addWidget(self.b_color, 1, 1)
        g.addWidget(QLabel("Tamaño de punto:"), 2, 0); g.addWidget(self.size, 2, 1)
        g.addWidget(QLabel("Fondo:"), 3, 0); g.addWidget(self.bg, 3, 1)
        vr = QHBoxLayout()
        for text, fn in (("Ajustar", self.fit), ("Planta", self.top), ("Perspectiva", self.persp)):
            b = QPushButton(text); b.clicked.connect(fn); vr.addWidget(b)
        g.addLayout(vr, 4, 0, 1, 2)
        pv.addWidget(gb)

        # Caja de recorte
        gb = QGroupBox("Caja limitadora")
        g = QGridLayout(gb)
        self.use_box = QCheckBox("Usar caja para exportar solo el área")
        self.use_box.toggled.connect(self.box_toggled)
        g.addWidget(self.use_box, 0, 0, 1, 3)
        self.axes = []
        row = 1
        for i, name in enumerate("XYZ"):
            ctl = []
            for which, label in ((0, "mín"), (1, "máx")):
                s = QSlider(Qt.Horizontal); s.setRange(0, 1000)
                sp = QDoubleSpinBox(); sp.setDecimals(3); sp.setRange(-1e12, 1e12); sp.setMinimumWidth(118)
                s.valueChanged.connect(lambda val, i=i, w=which: self.slider_moved(i, w, val))
                sp.valueChanged.connect(lambda val, i=i, w=which: self.spin_changed(i, w, val))
                g.addWidget(QLabel(f"{name} {label}"), row, 0)
                g.addWidget(s, row, 1)
                g.addWidget(sp, row, 2)
                ctl.append((s, sp))
                row += 1
            self.axes.append(ctl)
        g.addWidget(QLabel("Puntos fuera:"), row, 0)
        self.outside = QComboBox(); self.outside.addItems(["Atenuar", "Ocultar", "Mostrar igual"])
        self.outside.currentIndexChanged.connect(self.schedule)
        g.addWidget(self.outside, row, 1, 1, 2)
        row += 1
        b = QPushButton("Restablecer a toda la nube"); b.clicked.connect(self.reset_box)
        g.addWidget(b, row, 0, 1, 3)
        row += 1
        self.box_info = QLabel("")
        self.box_info.setWordWrap(True)
        g.addWidget(self.box_info, row, 0, 1, 3)
        self.box_group = gb
        pv.addWidget(gb)

        # Exportar
        gb = QGroupBox("Exportar")
        v = QVBoxLayout(gb)
        self.opts = ExportOptions()
        v.addWidget(self.opts)
        self.b_export = QPushButton("Exportar…")
        self.b_export.setObjectName("primary")
        self.b_export.clicked.connect(self.export)
        v.addWidget(self.b_export)
        self.exp_bar = QProgressBar(); self.exp_bar.setMaximum(1000)
        v.addWidget(self.exp_bar)
        self.exp_status = QLabel("")
        self.exp_status.setWordWrap(True)
        v.addWidget(self.exp_status)
        pv.addWidget(gb)
        pv.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(400)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        lay.addWidget(scroll)
        self.set_enabled(False)

    # ---- estado ----
    def set_enabled(self, on):
        for w in (self.b_reload, self.mode, self.size, self.bg, self.box_group, self.b_export, self.b_color):
            w.setEnabled(on)
        if on:
            self.b_color.setEnabled(self.mode.currentText() == "Color único")
            self.box_toggled(self.use_box.isChecked())

    # ---- carga ----
    def pick(self):
        p, _ = QFileDialog.getOpenFileName(self, "Abrir nube de puntos", "", LAS_FILTER)
        if p:
            self.open(p)

    def open(self, path):
        if self.busy:
            return
        self.busy = True
        self.b_open.setEnabled(False)
        self.set_enabled(False)
        self.load_bar.setValue(0)
        self.load_bar.setVisible(True)
        self.info.setText(f"Cargando {os.path.basename(path)}…")
        budget = int(self.budget.value() * 1_000_000)
        br = Bridge(self)
        br.progress.connect(lambda p, _: self.load_bar.setValue(int(p * 1000)))
        br.finished.connect(self.loaded)
        br.failed.connect(self.load_failed)
        run_bg(lambda: load_preview(path, budget, lambda p: br.progress.emit(p, "")), br)

    def load_failed(self, msg):
        self.busy = False
        self.b_open.setEnabled(True)
        self.load_bar.setVisible(False)
        self.info.setText("No se pudo abrir la nube.")
        if self.d:
            self.set_enabled(True)
        QMessageBox.warning(self, APP_NAME, f"No se pudo abrir el archivo:\n{msg}")

    def loaded(self, d):
        self.busy = False
        self.b_open.setEnabled(True)
        self.load_bar.setVisible(False)
        self.d = d
        self.center = np.round((d["mins"] + d["maxs"]) / 2)
        self.pos = (d["xyz"] - self.center).astype(np.float32)
        lo, hi = d["mins"], d["maxs"]
        shown = len(d["xyz"])
        self.info.setText(
            f"<b>{os.path.basename(d['path'])}</b><br>"
            f"{fmt_int(d['n'])} puntos · LAS {d['version']}, formato {d['format']}"
            f"{' · con color' if d['rgb'] is not None else ''}<br>"
            f"En vista: {fmt_int(shown)}" + (f" (1 de cada {d['step']})" if d["step"] > 1 else "") + "<br>"
            f"X {lo[0]:.2f} – {hi[0]:.2f}<br>Y {lo[1]:.2f} – {hi[1]:.2f}<br>Z {lo[2]:.2f} – {hi[2]:.2f}")
        if d["rgb"] is None and self.mode.currentText() == "Color RGB":
            self.mode.setCurrentText("Elevación")
        for i in range(3):
            step = max((hi[i] - lo[i]) / 200, 0.001)
            for _, sp in self.axes[i]:
                sp.blockSignals(True)
                sp.setRange(lo[i], hi[i])
                sp.setSingleStep(step)
                sp.blockSignals(False)
        self.set_enabled(True)
        self.reset_box()
        self.recolor()
        self.fit()
        self.window().setWindowTitle(f"{APP_NAME} – {os.path.basename(d['path'])}")

    # ---- colores ----
    def recolor(self):
        if self.d is None:
            return
        d = self.d
        mode = self.mode.currentText()
        self.b_color.setEnabled(mode == "Color único")
        n = len(d["xyz"])
        if mode == "Color RGB" and d["rgb"] is not None:
            rgb = d["rgb"] / 255.0
        elif mode == "Intensidad":
            t = normalize(d["intensity"].astype(np.float32))
            rgb = np.repeat(t[:, None], 3, axis=1)
        elif mode == "Clasificación":
            rgb = np.empty((n, 3))
            for c in np.unique(d["cls"]):
                col = CLASS_COLORS.get(int(c))
                if col is None:
                    col = np.random.default_rng(int(c)).uniform(0.3, 1.0, 3)
                rgb[d["cls"] == c] = col
        elif mode == "Color único":
            rgb = np.tile(self.single.getRgbF()[:3], (n, 1))
        else:  # Elevación (también si no hay RGB)
            rgb = ramp(normalize(d["xyz"][:, 2]))
        self.base = np.empty((n, 4), np.float32)
        self.base[:, :3] = rgb
        self.base[:, 3] = 1.0
        self.redraw()

    def pick_color(self):
        c = QColorDialog.getColor(self.single, self, "Color de los puntos")
        if c.isValid():
            self.single = c
            self.recolor()

    def set_bg(self):
        self.view.setBackgroundColor({"Negro": QColor(18, 18, 22), "Gris": QColor(90, 90, 96), "Blanco": QColor(255, 255, 255)}[self.bg.currentText()])

    # ---- cámara ----
    def _radius(self):
        if self.d is None:
            return 10.0
        return float(np.linalg.norm(self.d["maxs"] - self.d["mins"])) / 2 or 1.0

    def fit(self):
        self.view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=self._radius() * 2.4)

    def top(self):
        self.view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=self._radius() * 2.4, elevation=90, azimuth=-90)

    def persp(self):
        self.view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=self._radius() * 2.4, elevation=30, azimuth=-60)

    # ---- caja ----
    def box_toggled(self, on):
        for ctl in self.axes:
            for s, sp in ctl:
                s.setEnabled(on)
                sp.setEnabled(on)
        self.outside.setEnabled(on)
        self.b_export.setText("Exportar área de la caja…" if on else "Exportar nube completa…")
        self.schedule()

    def reset_box(self):
        if self.d is None:
            return
        self.bmin = self.d["mins"].copy()
        self.bmax = self.d["maxs"].copy()
        self.sync_controls()
        self.schedule()

    def sync_controls(self):
        lo, hi = self.d["mins"], self.d["maxs"]
        for i in range(3):
            span = (hi[i] - lo[i]) or 1.0
            for w, val in ((0, self.bmin[i]), (1, self.bmax[i])):
                s, sp = self.axes[i][w]
                s.blockSignals(True); sp.blockSignals(True)
                s.setValue(int(round((val - lo[i]) / span * 1000)))
                sp.setValue(val)
                s.blockSignals(False); sp.blockSignals(False)

    def _set_bound(self, i, which, val):
        if which == 0:
            self.bmin[i] = min(val, self.bmax[i])
        else:
            self.bmax[i] = max(val, self.bmin[i])
        self.sync_controls()
        self.schedule()

    def slider_moved(self, i, which, v):
        if self.d is None:
            return
        lo, hi = self.d["mins"][i], self.d["maxs"][i]
        self._set_bound(i, which, lo + (hi - lo) * v / 1000)

    def spin_changed(self, i, which, val):
        if self.d is not None:
            self._set_bound(i, which, val)

    def box(self):
        if self.d is None or not self.use_box.isChecked():
            return None
        return (tuple(self.bmin), tuple(self.bmax))

    # ---- dibujo ----
    def schedule(self, *_):
        self.timer.start()

    def redraw(self):
        if self.d is None or self.base is None:
            return
        pos, col = self.pos, self.base
        box = self.box()
        if box is not None:
            xyz = self.d["xyz"]
            m = np.all((xyz >= self.bmin) & (xyz <= self.bmax), axis=1)
            k = int(m.sum())
            est = k * self.d["step"]
            self.box_info.setText(
                f"Dentro de la caja: {fmt_int(k)} puntos en vista"
                + (f" (≈ {fmt_int(est)} en el archivo)" if self.d["step"] > 1 else "")
                + f"<br>Tamaño: {self.bmax[0]-self.bmin[0]:.2f} × {self.bmax[1]-self.bmin[1]:.2f} × {self.bmax[2]-self.bmin[2]:.2f}")
            out = self.outside.currentText()
            if out == "Ocultar":
                pos, col = pos[m], col[m]
            elif out == "Atenuar":
                col = col.copy()
                col[~m, :3] = col[~m, :3] * 0.18 + 0.08
            b0, b1 = self.bmin - self.center, self.bmax - self.center
            c = [(b0[0], b0[1], b0[2]), (b1[0], b0[1], b0[2]), (b1[0], b1[1], b0[2]), (b0[0], b1[1], b0[2]),
                 (b0[0], b0[1], b1[2]), (b1[0], b0[1], b1[2]), (b1[0], b1[1], b1[2]), (b0[0], b1[1], b1[2])]
            edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
            self.boxitem.setData(pos=np.array([c[j] for e in edges for j in e], np.float32))
            self.boxitem.setVisible(True)
        else:
            self.box_info.setText("")
            self.boxitem.setVisible(False)
        if len(pos) == 0:
            pos, col = np.zeros((1, 3), np.float32), np.zeros((1, 4), np.float32)
        self.scatter.setData(pos=pos, color=col, size=self.size.value())

    # ---- exportación ----
    def export(self):
        if self.d is None:
            return
        fmts = self.opts.formats()
        if not fmts:
            QMessageBox.information(self, APP_NAME, "Elige al menos un formato de salida.")
            return
        src = self.d["path"]
        box = self.box()
        stem = os.path.splitext(src)[0] + ("_recorte" if box else "")
        flt = ";;".join(f"{f.upper()} (*.{f})" for f in fmts)
        path, _ = QFileDialog.getSaveFileName(self, "Guardar como", f"{stem}.{fmts[0]}", flt)
        if not path:
            return
        base = os.path.splitext(path)[0]
        dsts = [(f, f"{base}.{f}") for f in fmts]
        others = [p for f, p in dsts if os.path.abspath(p) != os.path.abspath(path) and os.path.exists(p)]
        if others and QMessageBox.question(self, APP_NAME, "Ya existe:\n" + "\n".join(others) + "\n\n¿Sobrescribir?") != QMessageBox.Yes:
            return
        opt = self.opts.options()
        self.b_export.setEnabled(False)
        self.exp_bar.setValue(0)
        br = Bridge(self)
        br.progress.connect(lambda p, s: (self.exp_bar.setValue(int(p * 1000)), self.exp_status.setText(s)))
        br.finished.connect(self.exported)
        br.failed.connect(self.export_failed)

        def job():
            done = []
            for k, (f, dst) in enumerate(dsts):
                t0 = time.time()
                label = f"Exportando {f.upper()}…"
                info = CONVERTERS[f](src, dst, opt, lambda p, k=k, label=label: br.progress.emit((k + p) / len(dsts), label), box=box)
                done.append(f"{os.path.basename(dst)}: {fmt_int(info['points'])} puntos, {time.time() - t0:.1f} s")
            return done

        run_bg(job, br)

    def exported(self, done):
        self.b_export.setEnabled(True)
        self.exp_bar.setValue(1000)
        self.exp_status.setText("Listo.<br>" + "<br>".join(done))

    def export_failed(self, msg):
        self.b_export.setEnabled(True)
        self.exp_status.setText(f"<span style='color:{BRAND}'>Error: {msg}</span>")


# --------------------------------------------------------------------------
# Conversión por lotes
# --------------------------------------------------------------------------

class BatchTab(QWidget):
    def __init__(self):
        super().__init__()
        self.files = []
        self.running = False
        v = QVBoxLayout(self)

        gb = QGroupBox("Archivos de entrada (.laz / .las)")
        gv = QVBoxLayout(gb)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Archivo", "Tamaño", "Estado"])
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        hh = self.tree.header()
        hh.setSectionResizeMode(0, QHeaderView.Interactive)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.tree.setColumnWidth(0, 340)
        gv.addWidget(self.tree)
        r = QHBoxLayout()
        for text, fn in (("Agregar archivos…", self.pick), ("Quitar seleccionados", self.remove), ("Limpiar lista", self.clear)):
            b = QPushButton(text); b.clicked.connect(fn); r.addWidget(b)
        r.addStretch()
        gv.addLayout(r)
        v.addWidget(gb, 1)

        gb = QGroupBox("Exportar a")
        gl_ = QVBoxLayout(gb)
        self.opts = ExportOptions()
        gl_.addWidget(self.opts)
        v.addWidget(gb)

        gb = QGroupBox("Carpeta de salida")
        g = QGridLayout(gb)
        self.same = QCheckBox("La misma del archivo original"); self.same.setChecked(True)
        self.dir = QLineEdit(); self.dir.setEnabled(False)
        self.b_dir = QPushButton("Elegir…"); self.b_dir.setEnabled(False)
        self.same.toggled.connect(lambda on: (self.dir.setEnabled(not on), self.b_dir.setEnabled(not on)))
        self.b_dir.clicked.connect(self.pick_dir)
        self.over = QCheckBox("Sobrescribir archivos existentes")
        g.addWidget(self.same, 0, 0); g.addWidget(self.dir, 0, 1); g.addWidget(self.b_dir, 0, 2)
        g.addWidget(self.over, 1, 0, 1, 3)
        v.addWidget(gb)

        r = QHBoxLayout()
        self.b_go = QPushButton("Convertir")
        self.b_go.setObjectName("primary")
        self.b_go.clicked.connect(self.start)
        r.addWidget(self.b_go)
        pr = QVBoxLayout()
        self.bar = QProgressBar(); self.bar.setMaximum(1000)
        self.status = QLabel("Agrega archivos para comenzar.")
        pr.addWidget(self.bar); pr.addWidget(self.status)
        r.addLayout(pr, 1)
        v.addLayout(r)

    def add_files(self, paths):
        for p in paths:
            p = os.path.abspath(p)
            if not p.lower().endswith(EXTS) or p in self.files or not os.path.isfile(p):
                continue
            self.files.append(p)
            it = QTreeWidgetItem([os.path.basename(p), f"{os.path.getsize(p) / 1048576:,.1f} MB", "En espera"])
            it.setData(0, Qt.UserRole, p)
            it.setToolTip(0, p)
            self.tree.addTopLevelItem(it)
        if self.files and not self.running:
            self.status.setText(f"{len(self.files)} archivo(s) en la lista.")

    def item(self, path):
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            if it.data(0, Qt.UserRole) == path:
                return it
        return None

    def pick(self):
        ps, _ = QFileDialog.getOpenFileNames(self, "Elegir archivos LAZ/LAS", "", LAS_FILTER)
        self.add_files(ps)

    def remove(self):
        if self.running:
            return
        for it in self.tree.selectedItems():
            self.files.remove(it.data(0, Qt.UserRole))
            self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(it))

    def clear(self):
        if not self.running:
            self.tree.clear()
            self.files.clear()

    def pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Carpeta de salida")
        if d:
            self.dir.setText(d)

    def start(self):
        if self.running:
            return
        if not self.files:
            QMessageBox.information(self, APP_NAME, "Agrega al menos un archivo .laz o .las.")
            return
        fmts = self.opts.formats()
        if not fmts:
            QMessageBox.information(self, APP_NAME, "Elige al menos un formato de salida.")
            return
        outdir = None
        if not self.same.isChecked():
            outdir = self.dir.text().strip()
            if not outdir or not os.path.isdir(outdir):
                QMessageBox.warning(self, APP_NAME, "Elige una carpeta de salida válida.")
                return
        opt = self.opts.options()
        overwrite = self.over.isChecked()
        jobs = [(p, f) for p in self.files for f in fmts]
        self.running = True
        self.b_go.setEnabled(False)
        self.bar.setValue(0)
        br = Bridge(self)
        br.progress.connect(lambda p, s: (self.bar.setValue(int(p * 1000)), self.status.setText(s)))
        br.row.connect(lambda p, s: (it := self.item(p)) and it.setText(2, s))
        br.finished.connect(self.finished)
        br.failed.connect(self.finished)
        run_bg(lambda: self.run(jobs, opt, outdir, overwrite, br), br)

    @staticmethod
    def run(jobs, opt, outdir, overwrite, br):
        total = len(jobs)
        ok = fail = skipped = 0
        res = {}
        for k, (src, fmt) in enumerate(jobs):
            dst = os.path.join(outdir or os.path.dirname(src), os.path.splitext(os.path.basename(src))[0] + "." + fmt)
            prefix = f"[{k + 1}/{total}] {os.path.basename(src)} → {fmt.upper()}"
            if os.path.exists(dst) and not overwrite:
                skipped += 1
                res.setdefault(src, []).append(f"{fmt.upper()}: ya existe, omitido")
                br.row.emit(src, "; ".join(res[src]))
                continue
            br.row.emit(src, f"Convirtiendo a {fmt.upper()}…")
            t0 = time.time()
            try:
                info = CONVERTERS[fmt](src, dst, opt, lambda p, k=k: br.progress.emit((k + p) / total, f"{prefix}  {p * 100:.0f}%"))
                ok += 1
                res.setdefault(src, []).append(f"{fmt.upper()} ✓ {fmt_int(info['points'])} pts, {time.time() - t0:.1f} s")
            except Exception as e:  # noqa: BLE001
                fail += 1
                traceback.print_exc()
                if os.path.exists(dst):
                    try:
                        os.remove(dst)
                    except OSError:
                        pass
                res.setdefault(src, []).append(f"{fmt.upper()} ✗ {e}")
            br.row.emit(src, "; ".join(res[src]))
        msg = f"Listo: {ok} correctos"
        if fail:
            msg += f", {fail} con error"
        if skipped:
            msg += f", {skipped} omitidos (ya existían)"
        br.progress.emit(1.0, msg)
        return msg

    def finished(self, msg):
        self.running = False
        self.b_go.setEnabled(True)
        self.status.setText(str(msg))


# --------------------------------------------------------------------------
# Ventana principal
# --------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self, files=()):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(QIcon(resource("icon.ico")))
        self.resize(1320, 860)
        self.setAcceptDrops(True)

        root = QWidget()
        v = QVBoxLayout(root)
        head = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(QPixmap(resource("logo.png")).scaledToHeight(54, Qt.SmoothTransformation))
        head.addWidget(logo)
        title = QLabel(f"<span style='font-size:20px;font-weight:600'>{APP_NAME}</span><br>"
                       f"<span style='color:#777'>LAZ / LAS → PLY · E57 — versión {APP_VERSION}</span>")
        head.addSpacing(10)
        head.addWidget(title)
        head.addStretch()
        v.addLayout(head)

        self.tabs = QTabWidget()
        self.viewer = ViewerTab()
        self.batch = BatchTab()
        self.tabs.addTab(self.viewer, "Visor y recorte")
        self.tabs.addTab(self.batch, "Conversión por lotes")
        v.addWidget(self.tabs, 1)
        self.setCentralWidget(root)
        self.handle_files(files)

    def handle_files(self, files):
        files = [f for f in files if f.lower().endswith(EXTS) and os.path.isfile(f)]
        if not files:
            return
        self.batch.add_files(files)
        if len(files) == 1 or self.tabs.currentWidget() is self.viewer:
            self.tabs.setCurrentWidget(self.viewer)
            self.viewer.open(files[0])
        else:
            self.tabs.setCurrentWidget(self.batch)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.handle_files([u.toLocalFile() for u in e.mimeData().urls()])


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("2hpro.conversorlaz")
        except Exception:  # noqa: BLE001
            pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    pal = app.palette()
    pal.setColor(QPalette.Highlight, QColor(BRAND))
    pal.setColor(QPalette.HighlightedText, QColor("white"))
    app.setPalette(pal)
    app.setStyleSheet(
        f"QPushButton#primary{{background:{BRAND};color:white;font-weight:600;padding:7px 16px;"
        f"border:0;border-radius:4px}} QPushButton#primary:disabled{{background:#e6a3b9}}"
        f"QProgressBar::chunk{{background:{BRAND}}}")
    w = MainWindow(sys.argv[1:])
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
