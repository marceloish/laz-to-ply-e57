"""Conversor LAZ/LAS a PLY y E57 con interfaz gráfica (tkinter)."""
import os
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import laspy

APP_NAME = "Conversor LAZ → PLY / E57"
CHUNK = 1_000_000


# --------------------------------------------------------------------------
# Conversión
# --------------------------------------------------------------------------

def _has_rgb(header):
    return "red" in header.point_format.dimension_names


def _center(header):
    """Centro del bounding box, redondeado a metros enteros."""
    return np.round((np.asarray(header.mins) + np.asarray(header.maxs)) / 2.0)


def _rgb8(pts, shift):
    r = np.asarray(pts.red, dtype=np.uint16)
    g = np.asarray(pts.green, dtype=np.uint16)
    b = np.asarray(pts.blue, dtype=np.uint16)
    if shift is None:
        shift = 8 if max(r.max(initial=0), g.max(initial=0), b.max(initial=0)) > 255 else 0
    conv = lambda a: np.minimum(a >> shift, 255).astype(np.uint8)
    return conv(r), conv(g), conv(b), shift


def to_ply(src, dst, opt, progress=lambda p: None):
    """Escribe un PLY binario. opt: double, center, rgb, intensity, classification."""
    with laspy.open(src) as f:
        h = f.header
        n = h.point_count
        if n == 0:
            raise ValueError("el archivo no tiene puntos")
        rgb = opt["rgb"] and _has_rgb(h)
        off = _center(h) if opt["center"] else np.zeros(3)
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
        dtype = np.dtype(fields)

        lines = ["ply", "format binary_little_endian 1.0", "comment generado por Conversor LAZ"]
        if opt["center"]:
            lines.append(f"comment offset {off[0]:.0f} {off[1]:.0f} {off[2]:.0f}")
        lines += [f"element vertex {n}", *props, "end_header"]

        done, shift = 0, None
        with open(dst, "wb") as out:
            out.write(("\n".join(lines) + "\n").encode("ascii"))
            for pts in f.chunk_iterator(CHUNK):
                m = len(pts)
                a = np.empty(m, dtype=dtype)
                a["x"] = np.asarray(pts.x) - off[0]
                a["y"] = np.asarray(pts.y) - off[1]
                a["z"] = np.asarray(pts.z) - off[2]
                if rgb:
                    a["red"], a["green"], a["blue"], shift = _rgb8(pts, shift)
                if opt["intensity"]:
                    a["intensity"] = np.asarray(pts.intensity)
                if opt["classification"]:
                    a["classification"] = np.asarray(pts.classification)
                out.write(a.tobytes())
                done += m
                progress(done / n)
    return {"points": n, "rgb": rgb}


def to_e57(src, dst, opt, progress=lambda p: None):
    """Escribe un E57 con un solo scan.

    pye57 guarda las coordenadas en precisión simple, así que los puntos se
    guardan relativos al centro de la nube y el centro va en la pose del scan
    (traslación en doble precisión). Los lectores de E57 aplican la pose y
    recuperan las coordenadas originales.
    """
    import pye57

    with laspy.open(src) as f:
        h = f.header
        n = h.point_count
        if n == 0:
            raise ValueError("el archivo no tiene puntos")
        rgb = opt["rgb"] and _has_rgb(h)
        c = _center(h)
        data = {k: np.empty(n, np.float64) for k in ("cartesianX", "cartesianY", "cartesianZ")}
        if opt["intensity"]:
            data["intensity"] = np.empty(n, np.float32)
        if rgb:
            for k in ("colorRed", "colorGreen", "colorBlue"):
                data[k] = np.empty(n, np.uint8)
        i, shift = 0, None
        for pts in f.chunk_iterator(CHUNK):
            j = i + len(pts)
            data["cartesianX"][i:j] = np.asarray(pts.x) - c[0]
            data["cartesianY"][i:j] = np.asarray(pts.y) - c[1]
            data["cartesianZ"][i:j] = np.asarray(pts.z) - c[2]
            if opt["intensity"]:
                data["intensity"][i:j] = np.asarray(pts.intensity)
            if rgb:
                r, g, b, shift = _rgb8(pts, shift)
                data["colorRed"][i:j], data["colorGreen"][i:j], data["colorBlue"][i:j] = r, g, b
            i = j
            progress(0.6 * i / n)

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
    return {"points": n, "rgb": rgb}


# --------------------------------------------------------------------------
# Interfaz
# --------------------------------------------------------------------------

class App(tk.Tk):
    def __init__(self, initial_files=()):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("820x640")
        self.minsize(640, 520)
        self.q = queue.Queue()
        self.worker = None
        self.files = []  # rutas, en el mismo orden que el Treeview

        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Go.TButton", font=("Segoe UI", 11, "bold"), padding=8)

        root = ttk.Frame(self, padding=14)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        ttk.Label(root, text=APP_NAME, style="Title.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))

        # Lista de archivos
        lf = ttk.LabelFrame(root, text="Archivos de entrada (.laz / .las)", padding=8)
        lf.grid(row=1, column=0, sticky="nsew")
        lf.columnconfigure(0, weight=1)
        lf.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(lf, columns=("size", "state"), show="tree headings", height=7)
        self.tree.heading("#0", text="Archivo")
        self.tree.heading("size", text="Tamaño")
        self.tree.heading("state", text="Estado")
        self.tree.column("#0", width=330)
        self.tree.column("size", width=90, anchor="e", stretch=False)
        self.tree.column("state", width=260)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)
        bf = ttk.Frame(lf)
        bf.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Button(bf, text="Agregar archivos…", command=self.pick_files).pack(side="left")
        ttk.Button(bf, text="Quitar seleccionados", command=self.remove_selected).pack(side="left", padx=6)
        ttk.Button(bf, text="Limpiar lista", command=self.clear).pack(side="left")

        # Formatos y opciones
        of = ttk.Frame(root)
        of.grid(row=2, column=0, sticky="ew", pady=10)
        of.columnconfigure(1, weight=1)

        ff = ttk.LabelFrame(of, text="Exportar a", padding=8)
        ff.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.v_ply = tk.BooleanVar(value=True)
        self.v_e57 = tk.BooleanVar(value=False)
        ttk.Checkbutton(ff, text="PLY (binario)", variable=self.v_ply).pack(anchor="w")
        ttk.Checkbutton(ff, text="E57", variable=self.v_e57).pack(anchor="w")

        pf = ttk.LabelFrame(of, text="Opciones", padding=8)
        pf.grid(row=0, column=1, sticky="nsew")
        self.v_rgb = tk.BooleanVar(value=True)
        self.v_int = tk.BooleanVar(value=True)
        self.v_cls = tk.BooleanVar(value=False)
        self.v_prec = tk.StringVar(value="double")
        self.v_center = tk.BooleanVar(value=False)
        ttk.Checkbutton(pf, text="Color RGB (si existe)", variable=self.v_rgb).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(pf, text="Intensidad", variable=self.v_int).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(pf, text="Clasificación (solo PLY)", variable=self.v_cls).grid(row=2, column=0, sticky="w")
        pr = ttk.Frame(pf)
        pr.grid(row=0, column=1, sticky="w", padx=(24, 0))
        ttk.Label(pr, text="Coordenadas PLY:").pack(side="left")
        ttk.Combobox(pr, textvariable=self.v_prec, values=("double", "float"), state="readonly", width=8).pack(side="left", padx=4)
        ttk.Checkbutton(pf, text="Recentrar PLY en el origen", variable=self.v_center).grid(row=1, column=1, sticky="w", padx=(24, 0))

        # Carpeta de salida
        df = ttk.LabelFrame(root, text="Carpeta de salida", padding=8)
        df.grid(row=3, column=0, sticky="ew")
        df.columnconfigure(1, weight=1)
        self.v_same = tk.BooleanVar(value=True)
        self.v_dir = tk.StringVar()
        ttk.Checkbutton(df, text="La misma del archivo original", variable=self.v_same, command=self._toggle_dir).grid(row=0, column=0, sticky="w")
        self.e_dir = ttk.Entry(df, textvariable=self.v_dir, state="disabled")
        self.e_dir.grid(row=0, column=1, sticky="ew", padx=6)
        self.b_dir = ttk.Button(df, text="Elegir…", command=self.pick_dir, state="disabled")
        self.b_dir.grid(row=0, column=2)
        self.v_over = tk.BooleanVar(value=False)
        ttk.Checkbutton(df, text="Sobrescribir archivos existentes", variable=self.v_over).grid(row=1, column=0, sticky="w", pady=(4, 0))

        # Acción y progreso
        af = ttk.Frame(root)
        af.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        af.columnconfigure(1, weight=1)
        self.b_go = ttk.Button(af, text="Convertir", style="Go.TButton", command=self.start)
        self.b_go.grid(row=0, column=0, rowspan=2, padx=(0, 10))
        self.pb = ttk.Progressbar(af, maximum=1000)
        self.pb.grid(row=0, column=1, sticky="ew")
        self.v_status = tk.StringVar(value="Agrega archivos para comenzar.")
        ttk.Label(af, textvariable=self.v_status).grid(row=1, column=1, sticky="w")

        ttk.Label(root, foreground="#666", wraplength=760, text=(
            "E57: los puntos se guardan relativos al centro de la nube y el desplazamiento va en la "
            "pose del scan, para no perder precisión con coordenadas UTM. Los visores de E57 lo "
            "aplican al abrir el archivo. El formato E57 no admite clasificación.")
        ).grid(row=5, column=0, sticky="w", pady=(10, 0))

        self.add_files(initial_files)
        self.after(100, self.poll)

    # ---- lista ----
    def add_files(self, paths):
        for p in paths:
            p = os.path.abspath(p)
            if not p.lower().endswith((".laz", ".las")) or p in self.files or not os.path.isfile(p):
                continue
            self.files.append(p)
            size = os.path.getsize(p) / 1024 / 1024
            self.tree.insert("", "end", iid=p, text=os.path.basename(p), values=(f"{size:,.1f} MB", "En espera"))
        if self.files and not self.worker:
            self.v_status.set(f"{len(self.files)} archivo(s) en la lista.")

    def pick_files(self):
        self.add_files(filedialog.askopenfilenames(
            title="Elegir archivos LAZ/LAS",
            filetypes=[("Nubes LAS/LAZ", "*.laz *.las"), ("Todos", "*.*")]))

    def remove_selected(self):
        if self.worker:
            return
        for iid in self.tree.selection():
            self.tree.delete(iid)
            self.files.remove(iid)

    def clear(self):
        if self.worker:
            return
        self.tree.delete(*self.tree.get_children())
        self.files.clear()

    def _toggle_dir(self):
        st = "disabled" if self.v_same.get() else "normal"
        self.e_dir.configure(state=st)
        self.b_dir.configure(state=st)

    def pick_dir(self):
        d = filedialog.askdirectory(title="Carpeta de salida")
        if d:
            self.v_dir.set(d)

    # ---- conversión ----
    def start(self):
        if self.worker:
            return
        if not self.files:
            messagebox.showinfo(APP_NAME, "Agrega al menos un archivo .laz o .las.")
            return
        fmts = [f for f, v in (("ply", self.v_ply), ("e57", self.v_e57)) if v.get()]
        if not fmts:
            messagebox.showinfo(APP_NAME, "Elige al menos un formato de salida.")
            return
        outdir = None
        if not self.v_same.get():
            outdir = self.v_dir.get().strip()
            if not outdir or not os.path.isdir(outdir):
                messagebox.showwarning(APP_NAME, "Elige una carpeta de salida válida.")
                return
        opt = {
            "rgb": self.v_rgb.get(), "intensity": self.v_int.get(),
            "classification": self.v_cls.get(), "double": self.v_prec.get() == "double",
            "center": self.v_center.get(),
        }
        jobs = [(p, fmt) for p in self.files for fmt in fmts]
        self.b_go.configure(state="disabled")
        self.pb["value"] = 0
        self.worker = threading.Thread(
            target=self.run, args=(jobs, opt, outdir, self.v_over.get()), daemon=True)
        self.worker.start()

    def run(self, jobs, opt, outdir, overwrite):
        total = len(jobs)
        ok = fail = skipped = 0
        results = {}
        for k, (src, fmt) in enumerate(jobs):
            base = os.path.splitext(os.path.basename(src))[0] + "." + fmt
            dst = os.path.join(outdir or os.path.dirname(src), base)
            prefix = f"[{k + 1}/{total}] {os.path.basename(src)} → {fmt.upper()}"
            if os.path.exists(dst) and not overwrite:
                skipped += 1
                results.setdefault(src, []).append(f"{fmt.upper()}: ya existe, omitido")
                self.q.put(("row", src, "; ".join(results[src])))
                continue
            self.q.put(("row", src, f"Convirtiendo a {fmt.upper()}…"))
            t0 = time.time()

            def prog(p, k=k):
                self.q.put(("prog", (k + p) / total, f"{prefix}  {p * 100:.0f}%"))

            try:
                fn = to_ply if fmt == "ply" else to_e57
                info = fn(src, dst, opt, prog)
                ok += 1
                results.setdefault(src, []).append(
                    f"{fmt.upper()} ✓ {info['points']:,} pts, {time.time() - t0:.1f} s".replace(",", "."))
            except Exception as e:  # noqa: BLE001
                fail += 1
                traceback.print_exc()
                if os.path.exists(dst):
                    try:
                        os.remove(dst)
                    except OSError:
                        pass
                results.setdefault(src, []).append(f"{fmt.upper()} ✗ {e}")
            self.q.put(("row", src, "; ".join(results[src])))
        msg = f"Listo: {ok} correctos"
        if fail:
            msg += f", {fail} con error"
        if skipped:
            msg += f", {skipped} omitidos (ya existían)"
        self.q.put(("done", msg))

    def poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "prog":
                    self.pb["value"] = m[1] * 1000
                    self.v_status.set(m[2])
                elif m[0] == "row" and self.tree.exists(m[1]):
                    self.tree.set(m[1], "state", m[2])
                elif m[0] == "done":
                    self.pb["value"] = 1000
                    self.v_status.set(m[1])
                    self.worker = None
                    self.b_go.configure(state="normal")
        except queue.Empty:
            pass
        self.after(100, self.poll)


def main():
    # Los archivos arrastrados sobre el .exe llegan como argumentos.
    App(sys.argv[1:]).mainloop()


if __name__ == "__main__":
    main()
