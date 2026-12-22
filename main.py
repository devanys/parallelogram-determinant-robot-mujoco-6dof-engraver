import math
import random
import tkinter as tk
from tkinter import ttk

import matplotlib
import mujoco
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from PIL import Image, ImageTk

BG = "#262629"
FIELD = "#3a3a40"
ACCENT = "#ff1493"

matplotlib.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": "white",
    "axes.labelcolor": "white",
    "axes.titlecolor": "white",
    "text.color": "white",
    "xtick.color": "white",
    "ytick.color": "white",
    "grid.color": "white",
})

XML = """
<mujoco>
  <visual>
    <global offwidth="700" offheight="600"/>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.4 0.4 0.4"/>
    <quality offsamples="8"/>
    <rgba haze="0.149 0.149 0.161 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="0.149 0.149 0.161" rgb2="0.149 0.149 0.161" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.20 0.20 0.23" rgb2="0.26 0.26 0.29" width="200" height="200"/>
    <material name="floor" texture="grid" texrepeat="10 10"/>
  </asset>
  <worldbody>
    <light pos="1 -2 3" dir="-0.3 0.5 -1"/>
    <geom type="plane" size="3 3 0.1" material="floor"/>
  </worldbody>
</mujoco>
"""

S = 0.15
D1, A1, A3, D4, D6 = 0.55, 0.25, 0.18, 0.65, 0.15

PINK = (1.0, 0.08, 0.58, 1)
DARK = (0.85, 0.85, 0.88, 1)
GREY = (0.55, 0.56, 0.60, 1)
CYAN = (0.10, 0.65, 0.85, 1)
BLUE = (0.15, 0.20, 0.90, 1)
RGB = [(0.9, 0.1, 0.1, 1), (0.1, 0.8, 0.1, 1), (0.2, 0.5, 1.0, 1)]

CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
CAP = mujoco.mjtGeom.mjGEOM_CAPSULE
BOX = mujoco.mjtGeom.mjGEOM_BOX
SPH = mujoco.mjtGeom.mjGEOM_SPHERE
ARR = mujoco.mjtGeom.mjGEOM_ARROW


def rotate(v, axis, angle):
    k = axis / np.linalg.norm(axis)
    return (v * math.cos(angle) + np.cross(k, v) * math.sin(angle)
            + k * np.dot(k, v) * (1 - math.cos(angle)))


def plane(p):
    return np.array([round((A1 - p[0]) / S, 1) + 0.0, round((p[2] - D1) / S, 1) + 0.0])


def tag(name, p):
    x, z = plane(p)
    return f"{name} ({x:g}, {z:g})"


class RobotGUI:
    def __init__(self, root):
        self.root = root
        root.title("Devan's work bitch")
        root.geometry("1320x820")
        root.configure(bg=BG)
        self.setup_style()

        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, height=600, width=700)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.15, 0, 0.8]
        self.cam.distance = 3.0
        self.cam.azimuth = 90
        self.cam.elevation = -10

        self.shown = np.array([3.0, 0.0, 0.0, 4.0])
        self.job = None

        top = ttk.LabelFrame(root, text="Matrix [a b; c d], values 0 to 10", padding=8)
        top.pack(fill=tk.X, padx=8, pady=4)
        self.entries = []
        for i, (name, value) in enumerate(zip("abcd", self.shown)):
            ttk.Label(top, text=f"{name} =").grid(row=i // 2, column=(i % 2) * 2, padx=4)
            entry = ttk.Entry(top, width=10)
            entry.insert(0, f"{value:g}")
            entry.grid(row=i // 2, column=(i % 2) * 2 + 1, padx=4, pady=2)
            entry.bind("<Return>", self.update_target)
            self.entries.append(entry)
        ttk.Button(top, text="Update", command=self.update_target).grid(row=0, column=4, rowspan=2, padx=12)
        ttk.Button(top, text="Random", command=self.randomize).grid(row=0, column=5, rowspan=2)
        self.frames_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Show frames", variable=self.frames_on,
                        command=self.render).grid(row=0, column=6, rowspan=2, padx=12)

        joints = ttk.LabelFrame(root, text="Joint angles (degrees)", padding=4)
        joints.pack(fill=tk.X, padx=8)
        self.q = {}
        limits = [("θ1", 180), ("θ3", 60), ("θ4", 180), ("θ5", 120), ("θ6", 180)]
        for i, (name, lim) in enumerate(limits):
            var = tk.DoubleVar(value=0)
            tk.Scale(joints, label=name, from_=-lim, to=lim, orient=tk.HORIZONTAL, length=230,
                     variable=var, command=lambda _: self.refresh(), bg=BG, fg="white",
                     troughcolor=FIELD, activebackground=ACCENT,
                     highlightthickness=0).grid(row=0, column=i, padx=8)
            self.q[name] = var

        self.info = ttk.Label(root, font=("Arial", 11, "bold"))
        self.info.pack(fill=tk.X, padx=10, pady=4)

        body = ttk.Frame(root)
        body.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        self.view = tk.Label(body, bg=BG, bd=0)
        self.view.pack(side=tk.RIGHT)
        self.fig = Figure(figsize=(5, 5))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.view.bind("<ButtonPress-1>", self.press)
        self.view.bind("<B1-Motion>", self.drag)
        self.view.bind("<MouseWheel>", lambda e: self.zoom(-0.15 if e.delta > 0 else 0.15))
        self.view.bind("<Button-4>", lambda e: self.zoom(-0.15))
        self.view.bind("<Button-5>", lambda e: self.zoom(0.15))

        self.refresh()

    def setup_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground="white", fieldbackground=FIELD,
                        insertcolor="white", bordercolor="#55555c",
                        lightcolor=BG, darkcolor=BG)
        style.configure("TButton", background=FIELD)
        style.map("TButton", background=[("active", ACCENT)])
        style.configure("TCheckbutton", indicatorbackground=FIELD, indicatorforeground="white")
        style.map("TCheckbutton", background=[("active", BG)])

    def angles(self):
        return (math.radians(self.q[k].get()) for k in ("θ1", "θ3", "θ4", "θ5", "θ6"))

    def kinematics(self):
        a, b, c, d = self.shown
        _, t3, t4, t5, t6 = self.angles()
        y = np.array([0.0, 1.0, 0.0])
        j2 = np.array([A1, 0, D1])
        v1 = np.array([-a, 0, c]) * S
        v2 = np.array([-b, 0, d]) * S
        f = np.array([math.cos(t3), 0, math.sin(t3)])
        n = np.array([-math.sin(t3), 0, math.cos(t3)])
        j4 = j2 + v2 + A3 * n
        j5 = j4 + D4 * f
        bend = rotate(y, f, t4)
        f6 = rotate(f, bend, t5)
        u = rotate(rotate(rotate(-n, f, t4), bend, t5), f6, t6)
        points = {
            "J1": np.array([0.0, 0.0, 0.42]),
            "J2": j2,
            "J2'": j2 + v1,
            "J3'": j2 + v1 + v2,
            "J3": j2 + v2,
            "J4": j4,
            "J5": j5,
            "J6": j5 + D6 * f6,
        }
        return points, f, bend, f6, u

    def new_geom(self):
        scene = self.renderer.scene
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        return geom

    def shape(self, kind, pos, size, color, mat=None, label=""):
        geom = self.new_geom()
        mat = np.eye(3) if mat is None else mat
        mujoco.mjv_initGeom(geom, kind, np.array(size, float), np.array(pos, float),
                            np.array(mat, float).flatten(), np.array(color, np.float32))
        geom.label = label

    def link(self, p1, p2, radius, color, kind=CAP):
        if np.linalg.norm(p2 - p1) < 1e-4:
            return
        geom = self.new_geom()
        mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                            np.array(color, np.float32))
        mujoco.mjv_connector(geom, kind, radius, p1, p2)

    def joint(self, p, axis, radius, width, color):
        half = axis / np.linalg.norm(axis) * width / 2
        self.link(p - half, p + half, radius, color, CYL)
        self.link(p - half * 1.08, p + half * 1.08, radius * 0.4, DARK, CYL)

    def frame(self, origin, mat, label):
        if not self.frames_on.get():
            return
        for i in range(3):
            self.link(origin, origin + mat[:, i] * 0.17, 0.008, RGB[i], ARR)
        self.shape(SPH, origin, [0.014, 0, 0], DARK, label=label)

    def build_robot(self):
        t1 = next(self.angles())
        points, f, bend, f6, u = self.kinematics()
        rz = np.array([[math.cos(t1), -math.sin(t1), 0],
                       [math.sin(t1), math.cos(t1), 0],
                       [0, 0, 1]])
        w = lambda p: rz @ p
        x, y, z = np.eye(3)
        j2, j2p, j3p, j3, j4, j5, flange = [points[k] for k in ("J2", "J2'", "J3'", "J3", "J4", "J5", "J6")]
        tmac = flange + 0.08 * f6

        self.shape(BOX, [0, 0, 0.05], [0.36, 0.30, 0.05], PINK, rz)
        self.link(w(z * 0.10), w(z * 0.24), 0.24, PINK, CYL)
        self.link(w(z * 0.24), w(z * 0.30), 0.20, GREY, CYL)
        self.link(w(z * 0.30), w(z * 0.42), 0.18, PINK, CYL)
        self.link(w(z * 0.40), w(j2), 0.13, PINK)
        self.joint(w(j2), w(y), 0.17, 0.30, PINK)
        self.joint(w(j2), w(y), 0.09, 0.36, GREY)

        for side in (-0.17, 0.17):
            off = y * side
            self.link(w(j2 + off), w(j2p + off), 0.040, PINK)
        self.link(w(j2p + y * 0.19), w(j3p + y * 0.19), 0.025, GREY)
        self.link(w(j3p + y * 0.15), w(j3 + y * 0.15), 0.035, PINK)
        self.link(w(j2), w(j3), 0.085, PINK)

        self.joint(w(j2p), w(y), 0.065, 0.42, GREY)
        self.joint(w(j3p), w(y), 0.050, 0.40, GREY)
        self.joint(w(j3), w(y), 0.110, 0.34, PINK)

        self.link(w(j3), w(j4), 0.11, PINK)
        self.link(w(j4 - 0.14 * f), w(j4 + 0.24 * f), 0.13, PINK)
        self.link(w(j4 + 0.24 * f), w(j5 - 0.09 * f), 0.080, PINK, CYL)
        self.joint(w(j4 + 0.24 * f), w(f), 0.105, 0.06, GREY)
        self.joint(w(j5), w(bend), 0.080, 0.20, PINK)
        self.link(w(j5), w(flange), 0.055, GREY, CYL)
        self.joint(w(flange), w(f6), 0.070, 0.04, GREY)

        self.link(w(flange), w(tmac), 0.025, GREY, CYL)
        self.link(w(tmac - 0.16 * u), w(tmac), 0.042, BLUE, CYL)
        self.link(w(tmac), w(tmac + 0.10 * u), 0.038, GREY, CYL)
        self.link(w(tmac + 0.10 * u), w(tmac + 0.17 * u), 0.008, DARK)

        for p in (j2, j2p, j3p, j3):
            self.shape(SPH, w(p - y * 0.23), [0.025, 0, 0], CYAN)
        for p, q in ((j2, j2p), (j2p, j3p), (j3p, j3), (j3, j2)):
            self.link(w(p - y * 0.23), w(q - y * 0.23), 0.008, DARK)

        lifts = {"J4": 0.18, "J5": -0.14, "J6": 0.14}
        for name, p in points.items():
            spot = p - y * 0.28 + z * lifts.get(name, 0.04)
            self.shape(SPH, w(spot), [0.008, 0, 0], DARK, label=tag(name, p))

        tool_z = w(f6)
        tool_x = w(u)
        tool_mat = np.column_stack((tool_x, np.cross(tool_z, tool_x), tool_z))
        self.frame(np.array([-0.45, -0.35, 0.02]), np.eye(3), "{W}")
        self.frame(w(z * 0.10 - y * 0.32), rz, "{Base}")
        self.frame(w(tmac), tool_mat, "{Tmac}")
        return w(tmac)

    def render(self):
        self.renderer.update_scene(self.data, self.cam)
        tip = self.build_robot()
        self.photo = ImageTk.PhotoImage(Image.fromarray(self.renderer.render()))
        self.view.config(image=self.photo)
        a, b, c, d = self.shown
        det = a * d - b * c
        sign = "positive" if det > 0 else "negative" if det < 0 else "zero"
        self.info.config(
            foreground="white",
            text=f"det = {det:.3f}   |   Area = {abs(det):.3f}   |   Orientation: {sign}   |   "
                 f"Tmac = ({tip[0]:.3f}, {tip[1]:.3f}, {tip[2]:.3f}) m")

    def plot(self):
        a, b, c, d = self.shown
        points = self.kinematics()[0]
        pos = {name: plane(p) for name, p in points.items()}
        o, v1, v2 = np.zeros(2), np.array([a, c]), np.array([b, d])
        det = a * d - b * c
        self.ax.clear()
        self.ax.add_patch(Polygon([o, v1, v1 + v2, v2], alpha=0.45,
                                  color="skyblue" if det >= 0 else "salmon"))
        for v, color, name in ((v1, "red", "v1"), (v2, "lime", "v2")):
            self.ax.annotate("", xy=v, xytext=o, arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
            self.ax.text(*(v * 0.5), name, color=color, fontweight="bold")
        chain = np.array([pos[k] for k in ("J3", "J4", "J5", "J6")])
        self.ax.plot(chain[:, 0], chain[:, 1], "--", color=ACCENT, lw=2)
        for name, p in points.items():
            xy = pos[name]
            self.ax.plot(*xy, "o", color="white")
            offset = (5, -14) if name in ("J1", "J5") else (5, 6)
            self.ax.annotate(tag(name, p), xy, xytext=offset, textcoords="offset points", fontsize=9)
        every = np.array(list(pos.values()))
        self.ax.set_xlim(every[:, 0].min() - 1.5, every[:, 0].max() + 2.5)
        self.ax.set_ylim(every[:, 1].min() - 1.5, every[:, 1].max() + 1.5)
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.grid(alpha=0.2)
        self.ax.set_title(f"Determinant = {det:.3f}")
        self.canvas.draw_idle()

    def refresh(self):
        self.plot()
        self.render()

    def update_target(self, event=None):
        try:
            values = [float(e.get()) for e in self.entries]
        except ValueError:
            values = []
        if len(values) != 4 or not all(math.isfinite(v) and 0 <= v <= 10 for v in values):
            self.info.config(text="Please enter numbers from 0 to 10.", foreground="red")
            return
        if self.job:
            self.root.after_cancel(self.job)
        self.start = self.shown.copy()
        self.target = np.array(values)
        self.animate(1)

    def animate(self, step):
        t = 0.5 - 0.5 * math.cos(math.pi * step / 30)
        self.shown = self.start + (self.target - self.start) * t
        self.refresh()
        self.job = self.root.after(25, self.animate, step + 1) if step < 30 else None

    def randomize(self):
        ranges = [(2, 4), (0, 1.5), (0, 1.5), (3, 5)]
        for entry, limits in zip(self.entries, ranges):
            entry.delete(0, tk.END)
            entry.insert(0, f"{random.uniform(*limits):.1f}")
        self.update_target()

    def press(self, event):
        self.mouse = (event.x, event.y)

    def drag(self, event):
        self.cam.azimuth -= (event.x - self.mouse[0]) * 0.35
        self.cam.elevation = max(-89, min(89, self.cam.elevation - (event.y - self.mouse[1]) * 0.35))
        self.mouse = (event.x, event.y)
        self.render()

    def zoom(self, delta):
        self.cam.distance = max(1.0, min(8.0, self.cam.distance + delta))
        self.render()


if __name__ == "__main__":
    window = tk.Tk()
    app = RobotGUI(window)
    window.mainloop()