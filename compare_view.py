"""Compare, in the viewport of every node.

One bar at the top of every node's viewer -- the modules' tabs and the
Input / Output / Merge / Z Depth / Normals panel alike -- and one set
of choices shared by all of them:

  Compare  on / off
  vs       what the open node (A) is held against (B): "Previous node"
           (whatever feeds it), or any node upstream of it, the Input
           included
  Mode     Wipe        A on one side of a line, B on the other. Drag
                       to move the line; right-click on it to turn it
                       45 degrees.
           Difference  |A - B|, made brighter by Gain
           Dissolve    A over B, by Mix

Both sides are the nodes' rendered (cached) results at the frame the
playhead is on, shown the way the viewers show them. A node that has
not been rendered says so (its Render button makes it).

The compare picture lies over the module's own viewer while Compare
is on; off, the module's viewer is as it was.
"""
import math
import os
import tkinter as tk

MODES = ("Wipe", "Difference", "Dissolve")
PREVIOUS = "Previous node"
# SAM 3 nodes: the node's own cut-out -- the masked element over the
# colour chosen in SAM 3's panel (its Colour swatch) -- against the
# plate. Offered first on those nodes, and chosen when one is opened.
MASKED = "Masked element over colour"
SWATCHES = {"Green": (0, 200, 64), "Red": (204, 51, 51),
            "Blue": (51, 102, 204), "Teal": (0, 170, 170),
            "Purple": (153, 51, 204), "Yellow": (204, 170, 0)}


def over_colour(pic, alpha, name):
    """pic (uint8 H x W x 3) where alpha (0..1) is, the colour `name`
    elsewhere. "Checker": a checkerboard; "B&W": the matte itself,
    white on black."""
    import numpy as np
    a = np.clip(np.asarray(alpha, np.float32), 0, 1)[..., None]
    h, w = pic.shape[:2]
    if name == "B&W":
        return np.repeat((a * 255).astype(np.uint8), 3, axis=2)
    if name == "Checker" or name not in SWATCHES:
        ys, xs = np.mgrid[0:h, 0:w]
        sq = max(8, min(h, w) // 24)
        bg = np.where((((ys // sq) + (xs // sq)) % 2 == 0)[..., None],
                      np.float32(150), np.float32(90))
        bg = np.repeat(bg, 3, axis=2)
    else:
        bg = np.zeros((h, w, 3), np.float32) + np.array(SWATCHES[name],
                                                        np.float32)
    return np.clip(pic.astype(np.float32) * a + bg * (1 - a),
                   0, 255).astype(np.uint8)
BAR_BG = "#0D0D0D"
LINE = "#E6C229"


def wipe_side(w, h, px, py, angle_deg):
    """For a w x h picture: True where B shows (the side of the wipe
    line its normal points to). The line goes through (px, py), given
    as 0..1 of the picture, at angle_deg (0 = upright)."""
    import numpy as np
    a = math.radians(angle_deg)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return ((xs - px * w) * math.cos(a) + (ys - py * h) * math.sin(a)) > 0


def compose(a, b, mode, px=0.5, py=0.5, angle=0.0, mix=0.5, gain=4.0):
    """A and B (uint8 H x W x 3, the same size) as the compare shows
    them."""
    import numpy as np
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    if mode == "Difference":
        out = np.abs(a32 - b32) * float(gain)
    elif mode == "Dissolve":
        out = a32 * float(mix) + b32 * (1.0 - float(mix))
    else:
        side = wipe_side(a.shape[1], a.shape[0], px, py, angle)
        out = np.where(side[..., None], b32, a32)
    return np.clip(out, 0, 255).astype(np.uint8)


def near_line(x, y, px, py, angle_deg, tol=14):
    """Is the canvas point (x, y) within tol px of the wipe line
    through (px, py) (canvas px)?"""
    a = math.radians(angle_deg)
    return abs((x - px) * math.cos(a) + (y - py) * math.sin(a)) <= tol


class CompareView:
    """The compare bars and overlays, owned by the node graph UI."""

    def __init__(self, ui):
        self.ui = ui
        self.app = ui.app
        self.on = tk.BooleanVar(value=False)
        self.target = tk.StringVar(value=PREVIOUS)
        self.mode = tk.StringVar(value="Wipe")
        self.amount = tk.DoubleVar(value=50.0)
        self.px, self.py, self.angle = 0.5, 0.5, 0.0
        self.bars = {}            # tab key -> {"bar", "combo", "cv", ...}
        self.pics = {}            # (path, name) -> uint8 picture
        self._token = 0
        self._shown = None        # (a, b) of the last draw
        self._was = None          # the node the last refresh was for
        col = getattr(self.app, "sam_removal_color", None)
        if col is not None:
            try:                  # the swatch changed: the compare follows
                col.trace_add("write", lambda *_: self.refresh())
            except Exception:
                pass
        for v in (self.on, self.target, self.mode):
            v.trace_add("write", lambda *_: self.refresh())
        self.amount.trace_add("write", lambda *_: self.draw())

    # ── the bar on each viewer ───────────────────────────────────────
    def install(self, keys):
        for key in keys:
            try:
                self._install(key)
            except Exception:
                pass

    def _install(self, key):
        from tkinter import ttk
        ui, app = self.ui, self.app
        pw = ui._tab_split(key)
        if pw is None or key in self.bars:
            return
        rf = app.nametowidget(pw.panes()[1])
        bar = tk.Frame(rf, bg=BAR_BG)
        first = (rf.pack_slaves() or [None])[0]
        if first is not None:
            bar.pack(side="top", fill="x", before=first)
        else:
            bar.pack(side="top", fill="x")
        fsm = ui.at.FSM
        tk.Checkbutton(bar, text="Compare", variable=self.on, bg=BAR_BG,
                       fg=ui.at.W, selectcolor="#222222",
                       activebackground=BAR_BG, activeforeground=ui.at.W,
                       font=fsm, bd=0, highlightthickness=0
                       ).pack(side="left", padx=(12, 8), pady=4)
        tk.Label(bar, text="vs", font=fsm, bg=BAR_BG,
                 fg=ui.at.G).pack(side="left")
        combo = ttk.Combobox(bar, textvariable=self.target, values=[PREVIOUS],
                             state="readonly", font=fsm, width=22)
        combo.pack(side="left", padx=(4, 10))
        btns = {}
        for m in MODES:
            b = tk.Label(bar, text=m, font=fsm, padx=9, pady=2,
                         cursor="hand2")
            b.pack(side="left", padx=(0, 2))
            b.bind("<Button-1>", lambda e, m=m: self.mode.set(m))
            btns[m] = b
        amt_lbl = tk.Label(bar, text="", font=fsm, bg=BAR_BG, fg=ui.at.G)
        amt = tk.Scale(bar, variable=self.amount, from_=0, to=100,
                       orient="horizontal", showvalue=False, length=110,
                       bg=BAR_BG, fg=ui.at.W, troughcolor="#222222",
                       highlightthickness=0, bd=0, sliderlength=12)
        note = tk.Label(bar, text="", font=fsm, bg=BAR_BG, fg="#777777",
                        anchor="w")
        note.pack(side="left", fill="x", expand=True, padx=(10, 6))
        cv = tk.Canvas(rf, bg="#050505", highlightthickness=0,
                       cursor="crosshair")
        cv.bind("<Configure>", lambda e: self.draw())
        cv.bind("<Button-1>", self._drag)
        cv.bind("<B1-Motion>", self._drag)
        for seq in ("<Button-2>", "<Button-3>", "<Control-Button-1>"):
            cv.bind(seq, self._rotate)
        self.bars[key] = {"bar": bar, "combo": combo, "btns": btns,
                          "amt": amt, "amt_lbl": amt_lbl, "note": note,
                          "cv": cv, "rf": rf}
        self._style(key)

    def _style(self, key):
        b = self.bars[key]
        mode = self.mode.get()
        for m, w in b["btns"].items():
            w.configure(bg="#1A0808" if m == mode else BAR_BG,
                        fg="#CC4444" if m == mode else self.ui.at.G)
        b["amt"].pack_forget()
        b["amt_lbl"].pack_forget()
        if mode in ("Dissolve", "Difference"):
            b["amt_lbl"].configure(text="Mix" if mode == "Dissolve" else "Gain")
            b["amt_lbl"].pack(side="left", padx=(8, 2), before=b["note"])
            b["amt"].pack(side="left", before=b["note"])

    # ── which node, against which ────────────────────────────────────
    def _label(self, n):
        from node_graph import _LABEL
        t = n["type"]
        same = [m for m in self.ui.script["nodes"] if m["type"] == t]
        name = _LABEL.get(t, t)
        if t == "merge" and n.get("layer"):
            name += f" “{n['layer']}”"
        if len(same) > 1:
            name += f" #{same.index(n) + 1}"
        return name

    def choices(self, nid):
        """[(label, node id)] of the nodes upstream of nid, nearest
        first."""
        from node_graph import order, is_upstream, node
        s = self.ui.script
        ids = [i for i in order(s) if i != nid and is_upstream(s, i, nid)]
        return [(self._label(node(s, i)), i) for i in reversed(ids)]

    def target_id(self, nid):
        from node_graph import source_of
        want = self.target.get()
        if want == PREVIOUS:
            return source_of(self.ui.script, nid)
        for label, i in self.choices(nid):
            if label == want:
                return i
        return source_of(self.ui.script, nid)

    def result_path(self, nid):
        """Where a node's rendered frames are: its cache, or for the
        Input its own frame folder."""
        from node_graph import node
        p = self.ui.cache_path(nid)
        if p:
            return p
        n = node(self.ui.script, nid)
        if n is not None and n["type"] == "input":
            q = n.get("path")
            if q and os.path.isdir(str(q)):
                return q
        return None

    # ── drawing ──────────────────────────────────────────────────────
    def _key(self):
        return getattr(self.ui, "_docked", None) or self.app.__dict__.get(
            "_cur_tab")

    def _visible_key(self):
        for key, b in self.bars.items():
            try:
                if b["bar"].winfo_ismapped():
                    return key
            except Exception:
                pass
        return None

    def refresh(self):
        """The open node or the frame changed, or a choice did."""
        from node_graph import node
        ui = self.ui
        nid = ui.sel
        n = node(ui.script, nid) if nid else None
        labels = [PREVIOUS] + ([l for l, _i in self.choices(nid)]
                               if n is not None else [])
        sam = n is not None and n["type"] in ("sam", "samshot")
        if sam:
            labels.insert(0, MASKED)
        came, self._was = nid != self._was, nid
        if sam and came and self.target.get() != MASKED:
            self.target.set(MASKED)         # a SAM 3 node opens on it
            return                          # (the trace calls again)
        if self.target.get() not in labels:
            self.target.set(PREVIOUS)
            return                          # (the trace calls again)
        for key, b in self.bars.items():
            b["combo"].configure(values=labels)
            self._style(key)
            if not self.on.get():
                b["cv"].place_forget()
                b["note"].configure(text="")
        if not self.on.get():
            return
        key = self._visible_key()
        if key is None:
            return
        b = self.bars[key]
        # under the bar (which sits under the node graph's strip)
        b["bar"].update_idletasks()
        bh = b["bar"].winfo_y() + max(24, b["bar"].winfo_height())
        b["cv"].place(in_=b["rf"], x=0, y=bh, relwidth=1, relheight=1,
                      height=-bh)
        tk.Misc.lift(b["cv"])
        for other, ob in self.bars.items():
            if other != key:
                ob["cv"].place_forget()
        if n is None or n["type"] == "input" and self.target.get() == PREVIOUS:
            return self._say(b, "Open a node to compare it with one before "
                                "it.")
        if self.target.get() == MASKED:
            return self._masked(b, n, nid)
        tid = self.target_id(nid)
        if tid is None:
            return self._say(b, "Nothing comes before this node.")
        pa, pb = self.result_path(nid), self.result_path(tid)
        missing = [self._label(node(ui.script, i))
                   for i, p in ((nid, pa), (tid, pb)) if not p]
        if missing:
            return self._say(b, " and ".join(missing) + " not rendered "
                             "at this frame — Render it first.")
        frame = int(getattr(ui, "_frame", 0) or 0)
        b["note"].configure(text=f"A {self._label(n)}  ·  B "
                                 f"{self._label(node(ui.script, tid))}"
                                 f"  ·  frame {frame + 1}")
        self._token += 1
        token = self._token

        def work():
            return (self.picture(pa, frame), self.picture(pb, frame))

        def done(res, err):
            if token != self._token:
                return
            if err or not res or res[0] is None or res[1] is None:
                return self._say(b, f"Could not read frame {frame + 1}"
                                    + (f": {err}" if err else "."))
            self._shown = res
            self.draw()
        ui._bg(work, done)

    def _masked(self, b, n, nid):
        """A SAM 3 node: the plate (A) against its masked element over
        the panel's colour (B), from the node's own rendered frames."""
        ui = self.ui
        pa = self.result_path(nid)
        if not pa:
            return self._say(b, f"{self._label(n)} not rendered at this "
                                "frame \u2014 Render it first.")
        frame = int(getattr(ui, "_frame", 0) or 0)
        try:
            colour = self.app.sam_removal_color.get()
        except Exception:
            colour = "Green"
        b["note"].configure(text=f"A plate  \u00b7  B masked element over "
                                 f"{colour}  \u00b7  frame {frame + 1}")
        self._token += 1
        token = self._token

        def work():
            pic = self.picture(pa, frame)
            alpha = self.alpha(pa, frame)
            if pic is None or alpha is None:
                return pic, None
            return pic, over_colour(pic, alpha, colour)

        def done(res, err):
            if token != self._token:
                return
            if err or not res or res[0] is None:
                return self._say(b, f"Could not read frame {frame + 1}"
                                    + (f": {err}" if err else "."))
            if res[1] is None:
                return self._say(b, "This result has no matte (no A "
                                    "channel) to cut the element out with.")
            self._shown = res
            self.draw()
        ui._bg(work, done)

    def alpha(self, folder, frame):
        """The A channel of that frame (float H x W), or None."""
        import numpy as np
        import Imath
        import OpenEXR
        from node_graph import frame_files, window_of_path
        names = frame_files(folder)
        win = window_of_path(folder)
        j = frame - (win[0] if win else 0)
        if not names or not 0 <= j < len(names):
            return None
        try:
            f = OpenEXR.InputFile(os.path.join(folder, names[j]))
            h = f.header()
            if "A" not in h["channels"]:
                return None
            dw = h["dataWindow"]
            w, hh = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
            return np.frombuffer(
                f.channel("A", Imath.PixelType(Imath.PixelType.FLOAT)),
                np.float32).reshape(hh, w)
        except Exception:
            return None

    def _say(self, b, text):
        b["note"].configure(text=text)
        self._shown, self._msg = None, text
        self.draw()

    def picture(self, folder, frame):
        """Frame `frame` of the shot (playhead counting) from a result
        folder, as the viewers show it: uint8 RGB. None if that folder
        does not hold it."""
        import numpy as np
        from node_graph import frame_files, window_of_path
        names = frame_files(folder)
        win = window_of_path(folder)
        j = frame - (win[0] if win else 0)
        if not names or not 0 <= j < len(names):
            return None
        key = (folder, names[j])
        if key in self.pics:
            return self.pics[key]
        app = self.app
        try:
            cs = app._resolve_input_colour(app.CS_AUTO, folder, names)[0]
        except Exception:
            cs = "linear"
        arr = np.asarray(app._ups_raw_float(os.path.join(folder, names[j])),
                         np.float32)[:, :, :3]
        pic = np.asarray(app._e2m_exposed_display(
            app._cs_to_lin709(np.nan_to_num(arr), cs or "linear")))
        if len(self.pics) > 24:
            self.pics.clear()
        self.pics[key] = pic
        return pic

    def _fit(self, cv, shape):
        w, h = max(8, cv.winfo_width()), max(8, cv.winfo_height())
        f = min(w / shape[1], h / shape[0])
        size = (max(1, int(shape[1] * f)), max(1, int(shape[0] * f)))
        return w, h, size, (w - size[0]) // 2, (h - size[1]) // 2

    def draw(self):
        from PIL import Image, ImageTk
        import numpy as np
        key = self._visible_key()
        if key is None or not self.on.get():
            return
        cv = self.bars[key]["cv"]
        if self._shown is None:
            # nothing to compare: say why, in the middle (and again
            # when the viewer is laid out or resized)
            cv.delete("all")
            w, h = max(8, cv.winfo_width()), max(8, cv.winfo_height())
            cv.create_text(w // 2, h // 2, text=getattr(self, "_msg", ""),
                           fill="#888888", font=self.ui.at.FSM,
                           width=max(100, w - 60))
            return
        a, b = self._shown
        w, h, size, ox, oy = self._fit(cv, a.shape)
        A = np.asarray(Image.fromarray(a).resize(size, Image.BILINEAR))
        B = np.asarray(Image.fromarray(b).resize(size, Image.BILINEAR))
        mode = self.mode.get()
        amt = float(self.amount.get()) / 100.0
        out = compose(A, B, mode, self.px, self.py, self.angle,
                      mix=amt, gain=1.0 + amt * 15.0)
        self._photo = ImageTk.PhotoImage(Image.fromarray(out))
        cv.delete("all")
        cv.create_image(ox, oy, image=self._photo, anchor="nw")
        self._box = (ox, oy, size[0], size[1])
        if mode == "Wipe":
            cx, cy = ox + self.px * size[0], oy + self.py * size[1]
            r = math.radians(self.angle)
            dx, dy = -math.sin(r), math.cos(r)
            L = (size[0] ** 2 + size[1] ** 2) ** 0.5
            cv.create_line(cx - dx * L, cy - dy * L, cx + dx * L, cy + dy * L,
                           fill=LINE, width=2)
            cv.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, outline=LINE,
                           width=2)
            nx, ny = math.cos(r), math.sin(r)
            for sign, t in ((-1, "A"), (1, "B")):
                cv.create_text(cx + sign * nx * 26 - dx * 26,
                               cy + sign * ny * 26 - dy * 26, text=t,
                               fill=LINE, font=self.ui.at.FSM)
            # (clipped to the picture)
            cv.create_rectangle(0, 0, w, oy, fill="#050505", width=0)
            cv.create_rectangle(0, oy + size[1], w, h, fill="#050505",
                                width=0)
            cv.create_rectangle(0, 0, ox, h, fill="#050505", width=0)
            cv.create_rectangle(ox + size[0], 0, w, h, fill="#050505",
                                width=0)

    def _drag(self, e):
        if self.mode.get() != "Wipe" or not getattr(self, "_box", None):
            return
        ox, oy, w, h = self._box
        self.px = min(1.0, max(0.0, (e.x - ox) / max(1, w)))
        self.py = min(1.0, max(0.0, (e.y - oy) / max(1, h)))
        self.draw()

    def _rotate(self, e):
        """Right-click on the wipe line: turn it 45 degrees."""
        if self.mode.get() != "Wipe" or not getattr(self, "_box", None):
            return
        ox, oy, w, h = self._box
        if near_line(e.x, e.y, ox + self.px * w, oy + self.py * h,
                     self.angle):
            self.angle = (self.angle + 45.0) % 360.0
            self.draw()
