import math
import random
import tkinter as tk
from collections import deque
from tkinter import filedialog, ttk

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
INK_HEX = "#18f0ff"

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
TIP_OFF = D6 + 0.08
TOOL_LEN = 0.17
L1 = 3 * S
L2 = 4 * S
L3 = math.hypot(A3, D4)
PHI = math.atan2(A3, D4)

BOARD_W = 0.5
BOARD_H = 0.5
BOARD_X = 0.95
Z_FLAT = 0.45
X_WALL = 1.0
Z_WALL = 0.90
LIFT = 0.03
CANVAS = 360
PPM = CANVAS / BOARD_W
DT = 0.03
PNG_RES = 100
RENDER_W = 700
RENDER_H = 600

KEYS = ("θ1", "θ3", "θ4", "θ5", "θ6")
LIMITS = {"θ1": 180, "θ3": 100, "θ4": 180, "θ5": 120, "θ6": 180}

PINK = (1.0, 0.08, 0.58, 1)
RED = (1.0, 0.1, 0.1, 1)
DARK = (0.85, 0.85, 0.88, 1)
GREY = (0.55, 0.56, 0.60, 1)
CYAN = (0.10, 0.65, 0.85, 1)
BLUE = (0.15, 0.20, 0.90, 1)
INK = (0.10, 0.94, 1.0, 1)
AIR = (1.0, 0.9, 0.2, 1)
BOARD_COLOR = (0.60, 0.65, 0.75, 0.45)
GRID_COLOR = (1.0, 1.0, 1.0, 0.25)
WHITE = (1.0, 1.0, 1.0, 1)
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


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def matrix_xy(p):
    return np.array([round((A1 - p[0]) / S, 1) + 0.0, round((p[2] - D1) / S, 1) + 0.0])


def tag(name, p):
    x, z = matrix_xy(p)
    return f"{name} ({x:g}, {z:g})"


class RobotGUI:
    def __init__(self, root):
        self.root = root
        root.title("6-DOF Parallelogram Robot Engraver")
        root.geometry("1320x820")
        root.configure(bg=BG)
        self.setup_style()

        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, height=RENDER_H, width=RENDER_W, max_geom=30000)
        self.cam = mujoco.MjvCamera()

        self.shown = np.array([3.0, 0.0, 0.0, 4.0])
        self.job = None
        self.job_tick = None
        self.ik = False
        self.joint_deg = {k: 0.0 for k in KEYS}
        self.queue = deque()
        self.pos = np.array([0.0, 0.0, LIFT])
        self.last_down = np.zeros(2)
        self.trail = []
        self.cur = None
        self.glide = None
        self.warn = 0
        self.ticks = 0
        self.drawing = False
        self.last_b = (0.0, 0.0)
        self.last_px = (0.0, 0.0)
        self.png_gray = None
        self.png_bits = None
        self.png_pitch = 0.0
        self.png_ready = False
        self.preview = None
        self.photo = None
        self.mouse = (0, 0)

        self.mode = tk.StringVar(value="manual")
        self.plane_var = tk.StringVar(value="flat")
        self.frames_on = tk.BooleanVar(value=True)
        self.speed = tk.DoubleVar(value=0.3)
        self.threshold = tk.IntVar(value=128)

        top = ttk.Frame(root)
        top.pack(fill=tk.X, padx=8, pady=4)

        modes = ttk.LabelFrame(top, text="Input mode and work plane", padding=6)
        modes.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 6))
        ttk.Label(modes, text="Input:").grid(row=0, column=0, sticky="w")
        for i, (text, value) in enumerate((("Manual", "manual"), ("Draw", "draw"), ("PNG", "png"))):
            ttk.Radiobutton(modes, text=text, value=value, variable=self.mode,
                            command=self.on_mode).grid(row=0, column=i + 1, padx=4)
        ttk.Label(modes, text="Plane:").grid(row=1, column=0, sticky="w")
        ttk.Radiobutton(modes, text="Flat (XY)", value="flat", variable=self.plane_var,
                        command=self.on_plane).grid(row=1, column=1, padx=4)
        ttk.Radiobutton(modes, text="Vertical (YZ)", value="wall", variable=self.plane_var,
                        command=self.on_plane).grid(row=1, column=2, columnspan=2, padx=4)

        matrix = ttk.LabelFrame(top, text="Matrix [a b; c d] (manual: 0 to 10)", padding=6)
        matrix.pack(side=tk.LEFT, fill=tk.Y)
        self.entries = []
        for i, (name, value) in enumerate(zip("abcd", self.shown)):
            ttk.Label(matrix, text=f"{name} =").grid(row=i // 2, column=(i % 2) * 2, padx=4)
            entry = ttk.Entry(matrix, width=9)
            entry.insert(0, f"{value:g}")
            entry.grid(row=i // 2, column=(i % 2) * 2 + 1, padx=4, pady=2)
            entry.bind("<Return>", self.update_target)
            self.entries.append(entry)
        self.btn_update = ttk.Button(matrix, text="Update", command=self.update_target)
        self.btn_update.grid(row=0, column=4, rowspan=2, padx=10)
        self.btn_random = ttk.Button(matrix, text="Random", command=self.randomize)
        self.btn_random.grid(row=0, column=5, rowspan=2)
        ttk.Checkbutton(matrix, text="Show frames", variable=self.frames_on,
                        command=self.render).grid(row=0, column=6, rowspan=2, padx=10)
        self.btn_panel = ttk.Button(matrix, text="Engraving window", command=self.show_tool)
        self.btn_panel.grid(row=0, column=7, rowspan=2, padx=10)

        joints = ttk.LabelFrame(root, text="Joint angles (degrees, manual mode only)", padding=4)
        joints.pack(fill=tk.X, padx=8)
        self.q = {}
        self.scales = []
        for i, name in enumerate(KEYS):
            lim = LIMITS[name]
            var = tk.DoubleVar(value=0)
            scale = tk.Scale(joints, label=name, from_=-lim, to=lim, orient=tk.HORIZONTAL, length=230,
                             variable=var, command=lambda _: self.refresh(), bg=BG, fg="white",
                             troughcolor=FIELD, activebackground=ACCENT, highlightthickness=0)
            scale.grid(row=0, column=i, padx=8)
            self.q[name] = var
            self.scales.append(scale)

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

        self.build_tool_window()

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.set_view()
        self.update_widgets()
        self.refresh()

    def build_tool_window(self):
        tool = tk.Toplevel(self.root)
        tool.title("Engraving Input")
        tool.configure(bg=BG)
        tool.geometry("420x760+80+60")
        tool.protocol("WM_DELETE_WINDOW", tool.withdraw)
        self.tool = tool

        self.board = tk.Canvas(tool, width=CANVAS, height=CANVAS, bg="#303036",
                               highlightthickness=1, highlightbackground=ACCENT)
        self.board.pack(padx=10, pady=10)
        for k in range(1, 5):
            p = k * CANVAS / 5
            self.board.create_line(p, 0, p, CANVAS, fill="#44444c", tags="grid")
            self.board.create_line(0, p, CANVAS, p, fill="#44444c", tags="grid")
        self.board.bind("<ButtonPress-1>", self.canvas_press)
        self.board.bind("<B1-Motion>", self.canvas_move)
        self.board.bind("<ButtonRelease-1>", self.canvas_release)

        act = ttk.LabelFrame(tool, text="Engraving controls", padding=8)
        act.pack(fill=tk.X, padx=10, pady=4)
        self.btn_load = ttk.Button(act, text="Load PNG...", command=self.load_png)
        self.btn_load.grid(row=0, column=0, padx=4, pady=3, sticky="ew")
        self.btn_confirm = ttk.Button(act, text="Confirm and engrave", command=self.confirm_png)
        self.btn_confirm.grid(row=0, column=1, padx=4, pady=3, sticky="ew")
        self.btn_cancel = ttk.Button(act, text="Cancel PNG", command=self.cancel_png)
        self.btn_cancel.grid(row=0, column=2, padx=4, pady=3, sticky="ew")
        self.btn_stop = ttk.Button(act, text="Stop and lift", command=self.stop)
        self.btn_stop.grid(row=1, column=0, padx=4, pady=3, sticky="ew")
        self.btn_clear = ttk.Button(act, text="Clear board", command=self.clear_board)
        self.btn_clear.grid(row=1, column=1, padx=4, pady=3, sticky="ew")
        self.thr_scale = tk.Scale(act, label="Threshold", from_=20, to=235, orient=tk.HORIZONTAL,
                                  length=150, variable=self.threshold, bg=BG, fg="white",
                                  troughcolor=FIELD, activebackground=ACCENT, highlightthickness=0)
        self.thr_scale.grid(row=2, column=0, columnspan=2, padx=4, pady=3, sticky="ew")
        self.thr_scale.bind("<ButtonRelease-1>", lambda e: self.process_png())
        tk.Scale(act, label="Speed (m/s)", from_=0.05, to=1.0, resolution=0.05, orient=tk.HORIZONTAL,
                 length=150, variable=self.speed, bg=BG, fg="white", troughcolor=FIELD,
                 activebackground=ACCENT, highlightthickness=0).grid(row=2, column=2, padx=4, pady=3, sticky="ew")
        self.status = ttk.Label(act, text="Manual mode.", wraplength=380, justify=tk.LEFT)
        self.status.grid(row=3, column=0, columnspan=3, padx=4, pady=4, sticky="w")
        tool.withdraw()

    def show_tool(self):
        self.tool.deiconify()
        self.tool.lift()

    def setup_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground="white", fieldbackground=FIELD,
                        insertcolor="white", bordercolor="#55555c",
                        lightcolor=BG, darkcolor=BG)
        style.configure("TButton", background=FIELD)
        style.map("TButton", background=[("active", ACCENT)], foreground=[("disabled", "#80808a")])
        style.configure("TCheckbutton", indicatorbackground=FIELD, indicatorforeground="white")
        style.map("TCheckbutton", background=[("active", BG)])
        style.configure("TRadiobutton", indicatorbackground=FIELD, indicatorforeground="white")
        style.map("TRadiobutton", background=[("active", BG)])
        style.map("TEntry", fieldbackground=[("readonly", FIELD)], foreground=[("readonly", "white")])

    def set_view(self):
        if self.plane_var.get() == "flat":
            self.cam.lookat[:] = [0.55, 0, 0.4]
            self.cam.distance = 2.8
            self.cam.azimuth = 70
            self.cam.elevation = -35
        else:
            self.cam.lookat[:] = [0.55, 0, 0.8]
            self.cam.distance = 3.2
            self.cam.azimuth = 35
            self.cam.elevation = -15

    def update_widgets(self):
        mode = self.mode.get()
        manual = mode == "manual"
        png = mode == "png"
        for scale in self.scales:
            scale.config(state=tk.NORMAL if manual else tk.DISABLED)
        for button in (self.btn_update, self.btn_random):
            button.state(["!disabled"] if manual else ["disabled"])
        for entry in self.entries:
            entry.config(state="normal" if manual else "readonly")
        self.btn_load.state(["!disabled"] if png else ["disabled"])
        self.btn_cancel.state(["!disabled"] if png else ["disabled"])
        self.btn_confirm.state(["!disabled"] if png and self.png_ready else ["disabled"])
        self.btn_stop.state(["disabled"] if manual else ["!disabled"])
        self.thr_scale.config(state=tk.NORMAL if png else tk.DISABLED)

    def angles(self):
        if self.ik:
            source = self.joint_deg
        else:
            source = {k: self.q[k].get() for k in KEYS}
        return [math.radians(source[k]) for k in KEYS]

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

    def solve(self, tip, plane_name):
        x, y, z = tip
        if plane_name == "flat":
            t1 = math.atan2(y, x)
            rw = math.hypot(x, y) - TIP_OFF
            zw = z + TOOL_LEN
        else:
            t1 = math.atan2(y, x - TOOL_LEN)
            rw = math.hypot(x - TOOL_LEN, y)
            zw = z + TIP_OFF
        px, pz = rw - A1, zw - D1
        d = math.hypot(px, pz)
        if d > L2 + L3 - 1e-3 or d < abs(L2 - L3) + 1e-3:
            return None
        cos_a = (L2 ** 2 + d * d - L3 ** 2) / (2 * L2 * d)
        alpha = math.acos(max(-1.0, min(1.0, cos_a)))
        th2 = math.atan2(pz, px) + alpha
        v2x, v2z = L2 * math.cos(th2), L2 * math.sin(th2)
        psi = math.atan2(pz - v2z, px - v2x)
        t3 = wrap(psi - PHI)
        if plane_name == "flat":
            t5 = t3
            t6 = 0.0
        else:
            t5 = t3 + math.pi / 2
            t6 = wrap(math.pi + t1)
        deg = {
            "θ1": math.degrees(t1),
            "θ3": math.degrees(t3),
            "θ4": 0.0,
            "θ5": math.degrees(t5),
            "θ6": math.degrees(t6),
        }
        for key in KEYS:
            if abs(deg[key]) > LIMITS[key]:
                return None
        abcd = np.array([L1 * math.cos(t3) / S, -v2x / S, -L1 * math.sin(t3) / S, v2z / S])
        return abcd, deg

    def to_world(self, bx, by, h=0.0):
        if self.plane_var.get() == "flat":
            return np.array([BOARD_X + by, -bx, Z_FLAT + h])
        return np.array([X_WALL - h, -bx, Z_WALL + by])

    def to_canvas(self, p):
        return CANVAS / 2 + p[0] * PPM, CANVAS / 2 - p[1] * PPM

    def from_canvas(self, x, y):
        bx = max(-BOARD_W / 2, min(BOARD_W / 2, (x - CANVAS / 2) / PPM))
        by = max(-BOARD_H / 2, min(BOARD_H / 2, (CANVAS / 2 - y) / PPM))
        return bx, by

    def new_geom(self):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return None
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        return geom

    def shape(self, kind, pos, size, color, mat=None, label=""):
        geom = self.new_geom()
        if geom is None:
            return
        mat = np.eye(3) if mat is None else mat
        mujoco.mjv_initGeom(geom, kind, np.array(size, float), np.array(pos, float),
                            np.array(mat, float).flatten(), np.array(color, np.float32))
        geom.label = label

    def link(self, p1, p2, radius, color, kind=CAP):
        if np.linalg.norm(p2 - p1) < 1e-4:
            return
        geom = self.new_geom()
        if geom is None:
            return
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
        t1 = self.angles()[0]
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
        self.link(w(tmac + 0.10 * u), w(tmac + TOOL_LEN * u), 0.008, DARK)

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
        return w(tmac + TOOL_LEN * u)

    def build_board(self, tip):
        hw, hh = BOARD_W / 2, BOARD_H / 2
        if self.plane_var.get() == "flat":
            self.shape(BOX, [BOARD_X, 0, Z_FLAT - 0.01], [hh, hw, 0.01], BOARD_COLOR)
            self.shape(BOX, [BOARD_X, 0, (Z_FLAT - 0.02) / 2], [0.16, 0.16, (Z_FLAT - 0.02) / 2], GREY)
        else:
            self.shape(BOX, [X_WALL + 0.01, 0, Z_WALL], [0.01, hw, hh], BOARD_COLOR)
            self.shape(BOX, [X_WALL + 0.05, 0, (Z_WALL - hh) / 2], [0.03, 0.03, (Z_WALL - hh) / 2], GREY)

        for k in range(1, 5):
            gx = -hw + k * BOARD_W / 5
            gy = -hh + k * BOARD_H / 5
            self.link(self.to_world(gx, -hh, 0.001), self.to_world(gx, hh, 0.001), 0.0012, GRID_COLOR)
            self.link(self.to_world(-hw, gy, 0.001), self.to_world(hw, gy, 0.001), 0.0012, GRID_COLOR)

        corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        edge = RED if self.warn > 0 else PINK
        for i in range(4):
            a = self.to_world(*corners[i], 0.002)
            b = self.to_world(*corners[(i + 1) % 4], 0.002)
            self.link(a, b, 0.003, edge)

        for line in self.trail:
            for i in range(len(line) - 1):
                self.link(self.to_world(line[i][0], line[i][1], 0.002),
                          self.to_world(line[i + 1][0], line[i + 1][1], 0.002), 0.0025, INK)

        if self.ik and self.pos[2] > 1e-6:
            self.link(self.to_world(self.last_down[0], self.last_down[1], 0.002),
                      self.to_world(self.pos[0], self.pos[1], self.pos[2]), 0.0012, AIR)

        self.shape(SPH, tip, [0.008, 0, 0], WHITE)

    def render(self):
        self.renderer.update_scene(self.data, self.cam)
        tip = self.build_robot()
        self.build_board(tip)
        self.photo = ImageTk.PhotoImage(Image.fromarray(self.renderer.render()))
        self.view.config(image=self.photo)
        a, b, c, d = self.shown
        det = a * d - b * c
        sign = "positive" if det > 0 else "negative" if det < 0 else "zero"
        text = (f"det = {det:.3f}   |   Area = {abs(det):.3f}   |   Orientation: {sign}   |   "
                f"Tool tip = ({tip[0]:.3f}, {tip[1]:.3f}, {tip[2]:.3f}) m")
        color = "white"
        if self.ik:
            pen = "DOWN" if self.pos[2] <= 1e-6 else "UP"
            text += f"   |   Pen: {pen}   |   Queue: {len(self.queue)}"
        if abs(det) < 1.5:
            text += "   |   Near singularity"
            color = "#ffb000"
        if self.warn > 0:
            text = "Target out of reach or beyond joint limits   |   " + text
            color = "red"
        self.info.config(text=text, foreground=color)

    def plot(self):
        a, b, c, d = self.shown
        points = self.kinematics()[0]
        pos = {name: matrix_xy(p) for name, p in points.items()}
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

    def sync_entries(self):
        for entry, value in zip(self.entries, self.shown):
            entry.config(state="normal")
            entry.delete(0, tk.END)
            entry.insert(0, f"{value:.2f}")
            entry.config(state="readonly" if self.ik else "normal")

    def update_target(self, event=None):
        if self.ik:
            return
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
        if self.ik:
            return
        ranges = [(2, 4), (0, 1.5), (0, 1.5), (3, 5)]
        for entry, limits in zip(self.entries, ranges):
            entry.delete(0, tk.END)
            entry.insert(0, f"{random.uniform(*limits):.1f}")
        self.update_target()

    def halt(self):
        self.queue.clear()
        self.drawing = False
        self.cur = None

    def on_mode(self):
        mode = self.mode.get()
        if self.job:
            self.root.after_cancel(self.job)
            self.job = None
        self.halt()
        if mode == "manual":
            if self.ik:
                self.ik = False
                self.glide = None
                for key in KEYS:
                    self.q[key].set(max(-LIMITS[key], min(LIMITS[key], self.joint_deg[key])))
            self.status.config(text="Manual mode.")
            self.tool.withdraw()
            self.update_widgets()
            self.sync_entries()
            self.refresh()
            return
        if not self.ik:
            self.joint_deg = {k: self.q[k].get() for k in KEYS}
            self.ik = True
            self.go_home()
        if mode == "draw":
            self.status.config(text="Draw on the board canvas. The robot engraves as you draw.")
        else:
            self.status.config(text="Load a PNG, check the preview, then confirm.")
        self.show_tool()
        self.update_widgets()
        self.ensure_tick()

    def on_plane(self):
        self.halt()
        self.set_view()
        if self.ik:
            self.go_home()
            self.ensure_tick()
        else:
            self.render()

    def go_home(self):
        home = np.array([0.0, 0.0, LIFT])
        sol = self.solve(self.to_world(*home), self.plane_var.get())
        if sol is None:
            self.status.config(text="Home pose is unreachable.")
            return False
        self.pos = home
        self.last_down = home[:2].copy()
        self.cur = None
        self.glide = {"n": 0, "N": 40, "a0": self.shown.copy(), "a1": sol[0],
                      "q0": dict(self.joint_deg), "q1": sol[1]}
        return True

    def ensure_tick(self):
        if self.job_tick is None:
            self.job_tick = self.root.after(int(DT * 1000), self.tick)

    def glide_step(self):
        g = self.glide
        g["n"] += 1
        t = 0.5 - 0.5 * math.cos(math.pi * g["n"] / g["N"])
        self.shown = g["a0"] + (g["a1"] - g["a0"]) * t
        self.joint_deg = {k: g["q0"][k] + (g["q1"][k] - g["q0"][k]) * t for k in KEYS}
        if g["n"] >= g["N"]:
            self.glide = None

    def engrave_step(self):
        budget = self.speed.get() * DT
        moved = False
        plane_name = self.plane_var.get()
        while budget > 1e-9 and self.queue:
            target = np.array(self.queue[0], float)
            delta = target - self.pos
            dist = float(np.linalg.norm(delta))
            if dist <= budget:
                new = target
                done = True
                budget -= dist
            else:
                new = self.pos + delta / dist * budget
                done = False
                budget = 0.0
            if done:
                self.queue.popleft()
            sol = self.solve(self.to_world(*new), plane_name)
            if sol is None:
                if not done:
                    self.queue.popleft()
                self.warn = 20
                moved = True
                continue
            self.shown = sol[0]
            self.joint_deg = sol[1]
            self.record(self.pos, new)
            self.pos = new
            moved = True
        return moved

    def tick(self):
        self.job_tick = None
        if not self.ik:
            return
        changed = False
        if self.glide:
            self.glide_step()
            changed = True
        elif self.queue:
            changed = self.engrave_step()
        if self.warn > 0:
            self.warn -= 1
            if self.warn == 0:
                changed = True
        if changed:
            self.ticks += 1
            if self.ticks % 4 == 0 or (not self.queue and not self.glide):
                self.sync_entries()
                self.plot()
            self.render()
        self.job_tick = self.root.after(int(DT * 1000), self.tick)

    def record(self, prev, new):
        if prev[2] <= 1e-6 and new[2] <= 1e-6:
            point = new[:2].copy()
            if self.cur is None:
                self.cur = [prev[:2].copy(), point]
                self.trail.append(self.cur)
            else:
                self.extend(point)
            self.mark(prev[:2], point)
            self.last_down = point
        else:
            self.cur = None
            if new[2] <= 1e-6:
                self.last_down = new[:2].copy()

    def extend(self, point):
        line = self.cur
        d1 = line[-1] - line[-2]
        d2 = point - line[-1]
        n1 = float(np.linalg.norm(d1))
        n2 = float(np.linalg.norm(d2))
        if n2 < 1e-9:
            return
        if n1 > 1e-9 and float(np.dot(d1, d2)) / (n1 * n2) > 0.9997:
            line[-1] = point
        else:
            line.append(point)

    def mark(self, a, b):
        x0, y0 = self.to_canvas(a)
        x1, y1 = self.to_canvas(b)
        self.board.create_line(x0, y0, x1, y1, fill=INK_HEX, width=2, capstyle=tk.ROUND, tags="done")

    def canvas_press(self, event):
        if self.mode.get() != "draw":
            return
        bx, by = self.from_canvas(event.x, event.y)
        self.drawing = True
        self.last_b = (bx, by)
        self.last_px = self.to_canvas((bx, by))
        self.queue.append((bx, by, LIFT))
        self.queue.append((bx, by, 0.0))
        x, y = self.last_px
        self.board.create_oval(x - 1, y - 1, x + 1, y + 1, fill=ACCENT, outline=ACCENT, tags="ink")

    def canvas_move(self, event):
        if not self.drawing:
            return
        bx, by = self.from_canvas(event.x, event.y)
        x, y = self.to_canvas((bx, by))
        if math.hypot(x - self.last_px[0], y - self.last_px[1]) < 3:
            return
        self.queue.append((bx, by, 0.0))
        self.board.create_line(self.last_px[0], self.last_px[1], x, y, fill=ACCENT, width=2,
                               capstyle=tk.ROUND, tags="ink")
        self.last_px = (x, y)
        self.last_b = (bx, by)

    def canvas_release(self, event):
        if not self.drawing:
            return
        self.drawing = False
        self.queue.append((self.last_b[0], self.last_b[1], LIFT))

    def load_png(self):
        if self.mode.get() != "png":
            return
        path = filedialog.askopenfilename(parent=self.tool, title="Select PNG",
                                          filetypes=[("PNG image", "*.png")])
        if not path:
            return
        try:
            img = Image.open(path).convert("RGBA")
        except Exception as exc:
            self.status.config(text=f"Cannot open file: {exc}")
            return
        base = Image.new("RGBA", img.size, (255, 255, 255, 255))
        base.alpha_composite(img)
        self.png_gray = base.convert("L")
        self.process_png()

    def process_png(self):
        if self.png_gray is None:
            return
        w0, h0 = self.png_gray.size
        scale = PNG_RES / max(w0, h0)
        w = max(1, round(w0 * scale))
        h = max(1, round(h0 * scale))
        small = self.png_gray.resize((w, h), Image.LANCZOS)
        bits = np.array(small) < self.threshold.get()
        self.png_bits = bits
        self.png_pitch = min(BOARD_W * 0.9 / w, BOARD_H * 0.9 / h)
        self.board.delete("preview")
        if not bits.any():
            self.png_ready = False
            self.status.config(text="No dark pixels at this threshold.")
            self.update_widgets()
            return
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[:] = (48, 48, 54)
        rgb[bits] = (255, 20, 147)
        size = (max(1, round(w * self.png_pitch * PPM)), max(1, round(h * self.png_pitch * PPM)))
        picture = Image.fromarray(rgb).resize(size, Image.NEAREST)
        self.preview = ImageTk.PhotoImage(picture)
        self.board.create_image(CANVAS / 2, CANVAS / 2, image=self.preview, tags="preview")
        self.board.tag_lower("preview")
        self.png_ready = True
        self.status.config(text="Preview ready. Press Confirm and engrave to start.")
        self.update_widgets()

    def png_path(self):
        bits = self.png_bits
        h, w = bits.shape
        p = self.png_pitch
        x0 = -w * p / 2 + p / 2
        y0 = h * p / 2 - p / 2
        items = []
        for r in range(h):
            row = bits[r]
            runs = []
            c = 0
            while c < w:
                if row[c]:
                    s = c
                    while c + 1 < w and row[c + 1]:
                        c += 1
                    runs.append((s, c))
                c += 1
            if r % 2:
                runs = [(e, s) for s, e in reversed(runs)]
            by = y0 - r * p
            for s, e in runs:
                xs = x0 + (s - 0.5 if s <= e else s + 0.5) * p
                xe = x0 + (e + 0.5 if s <= e else e - 0.5) * p
                items.append((xs, by, LIFT))
                items.append((xs, by, 0.0))
                items.append((xe, by, 0.0))
                items.append((xe, by, LIFT))
        return items

    def confirm_png(self):
        if self.mode.get() != "png" or not self.png_ready:
            return
        self.queue.extend(self.png_path())
        self.png_ready = False
        self.status.config(text="Engraving started.")
        self.update_widgets()

    def cancel_png(self):
        self.stop()
        self.board.delete("preview")
        self.png_gray = None
        self.png_bits = None
        self.png_ready = False
        self.status.config(text="PNG cancelled.")
        self.update_widgets()

    def stop(self):
        self.halt()
        if self.ik and self.pos[2] <= 1e-6:
            self.queue.append((self.pos[0], self.pos[1], LIFT))
        self.status.config(text="Stopped.")

    def clear_board(self):
        if self.ik:
            self.stop()
        self.trail = []
        self.cur = None
        self.board.delete("ink")
        self.board.delete("done")
        self.board.delete("preview")
        self.png_gray = None
        self.png_bits = None
        self.png_ready = False
        self.update_widgets()
        self.render()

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

    def on_close(self):
        if self.job:
            self.root.after_cancel(self.job)
        if self.job_tick:
            self.root.after_cancel(self.job_tick)
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    app = RobotGUI(window)
    window.mainloop()