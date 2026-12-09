"""Show and Compare, in the viewport of every node.

One bar at the top of every node's viewer -- the modules' tabs and the
Input / Output / Merge / Z Depth / Normals panel alike -- and one set
of choices shared by all of them:

  Show     what is in the node's result EXR, at all times: RGB, or
           any other channel or layer it holds (A, Z, depth, N, lens,
           the mattes...). Anything but RGB is drawn over the module's
           own viewer, from the node's rendered frames.
  Compare  on / off
  vs       what the open node (A) is held against (B): "Previous node"
           (whatever feeds it), or any node upstream of it, the Input
           included
  Mode     Wipe        the Selected node on one side of a line, the
                       Other on the other. Drag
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
RGB = "RGB"
# 3-channel layers that are data, not colour: shown as they are
# (normals -1..1 brought to 0..1), not through the display transform.
DATA_LAYERS = {"N", "depth", "normal", "normals", "P", "position", "uv",
               "motion", "velocity"}
PREVIOUS = "Previous node"
# SAM 3 nodes: the node's own cut-out -- the masked element over the
# colour chosen in SAM 3's panel (its Colour swatch) -- against the
# plate. Offered first on those nodes, and chosen when one is opened.
MASKED = "Masked element over colour"
INVERTED = "Inverted mask over colour"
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
ORANGE = "#FF8C1A"
COMPARE_FONT = ("Helvetica Neue", 14, "bold")


def layers_of(path):
    """What an EXR holds, as the Show dropdown lists it: [(label,
    [channel names])] -- "RGB" first (R, G, B), then the other plain
    channels one by one (A, Z...), then each layer: name for its
    R/G/B, name.X for a single channel. [] if it cannot be read."""
    import OpenEXR
    try:
        names = list(OpenEXR.InputFile(path).header()["channels"].keys())
    except Exception:
        return []
    plain = [c for c in names if "." not in c]
    out = []
    if all(c in plain for c in "RGB"):
        out.append((RGB, ["R", "G", "B"]))
    for c in plain:
        if c not in ("R", "G", "B"):
            out.append((c, [c]))
    groups = {}
    for c in names:
        if "." in c:
            layer, ch = c.rsplit(".", 1)
            groups.setdefault(layer, []).append(ch)
    for layer in sorted(groups):
        chs = groups[layer]
        if all(c in chs for c in "RGB"):
            out.append((layer, [f"{layer}.{c}" for c in "RGB"]))
            rest = [c for c in chs if c not in ("R", "G", "B")]
        else:
            rest = chs
        for c in rest:
            out.append((f"{layer}.{c}", [f"{layer}.{c}"]))
    return out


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
        self.layer = tk.StringVar(value=RGB)
        self.amount = tk.DoubleVar(value=50.0)
        self.px, self.py, self.angle = 0.5, 0.5, 0.0
        # the view: zoom (1 = fit), where its middle is in the picture,
        # and the exposure / gamma it is looked at with
        self.zoom, self.cx, self.cy = 1.0, 0.5, 0.5
        self.ev = tk.DoubleVar(value=0.0)
        self.gamma = tk.DoubleVar(value=1.0)
        for v in (self.ev, self.gamma):
            v.trace_add("write", lambda *_: self.draw())
        self.bars = {}            # tab key -> {"bar", "combo", "cv", ...}
        self.pics = {}            # (path, name) -> uint8 picture
        self._token = 0
        self._shown = None        # (a, b) of the last draw
        self._was = None          # the node the last refresh was for
        self._added = {}          # node id -> the layers it was opened on
        self._sam = False         # a SAM 3 node is open
        self.preview = None       # (node id, frame, plate, masked): SAM 3's
                                  # Preview mask, not rendered or cached
        self._on_before = None    # Compare as it was before a SAM 3 node
        col = getattr(self.app, "sam_removal_color", None)
        if col is not None:
            try:                  # the swatch changed: the compare follows
                col.trace_add("write", lambda *_: self.refresh())
            except Exception:
                pass
        for v in (self.on, self.target, self.mode, self.layer):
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
        tk.Label(bar, text="Show", font=fsm, bg=BAR_BG,
                 fg=ui.at.G).pack(side="left", padx=(12, 4), pady=4)
        show = ttk.Combobox(bar, textvariable=self.layer, values=[RGB],
                            state="readonly", font=fsm, width=12)
        show.pack(side="left", padx=(0, 14))
        # The Compare toggle: one tile, box and word together -- grey
        # off, orange on, like Shot Mode. A click anywhere on it flips.
        tile = tk.Frame(bar, bg=BAR_BG, highlightthickness=1,
                        highlightbackground="#333333", cursor="hand2")
        tile.pack(side="left", padx=(0, 10), pady=3)
        box = tk.Label(tile, text="\u2610", font=COMPARE_FONT, bg=BAR_BG,
                       fg="#8A8A8A", padx=4)
        box.pack(side="left", padx=(6, 0))
        word = tk.Label(tile, text="Compare", font=COMPARE_FONT, bg=BAR_BG,
                        fg="#8A8A8A", padx=4, pady=2)
        word.pack(side="left", padx=(0, 8))
        for w in (tile, box, word):
            w.bind("<Button-1>", lambda e: self.on.set(not self.on.get()))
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
        cv.bind("<MouseWheel>",
                lambda e: self.zoom_by(1.15 if e.delta > 0 else 1 / 1.15))
        cv.bind("<Button-4>", lambda e: self.zoom_by(1.15))
        cv.bind("<Button-5>", lambda e: self.zoom_by(1 / 1.15))
        for mod in ("Option", "Alt"):
            cv.bind(f"<{mod}-Button-1>", self._pan_start)
            cv.bind(f"<{mod}-B1-Motion>", self._pan_move)
        # Along the bottom, as under every module's viewer: exposure
        # and gamma; and the view buttons -- out, in, 1:1, home.
        foot = tk.Frame(rf, bg=BAR_BG)
        for text, var, lo, hi in (("Exposure", self.ev, -6.0, 6.0),
                                  ("Gamma", self.gamma, 0.2, 3.0)):
            tk.Label(foot, text=text, font=fsm, bg=BAR_BG,
                     fg=ui.at.G).pack(side="left", padx=(12, 4))
            tk.Scale(foot, variable=var, from_=lo, to=hi, resolution=0.05,
                     orient="horizontal", showvalue=True, length=150,
                     bg=BAR_BG, fg=ui.at.W, troughcolor="#222222",
                     highlightthickness=0, bd=0, sliderlength=12,
                     font=fsm).pack(side="left")
        rst = tk.Label(foot, text="Reset", font=fsm, bg=BAR_BG, fg=ui.at.G,
                       padx=8, cursor="hand2")
        rst.pack(side="left", padx=(8, 0))
        rst.bind("<Button-1>",
                 lambda e: (self.ev.set(0.0), self.gamma.set(1.0)))
        for sym, fn in (("\u2299", self.zoom_home), ("1:1", self.zoom_1to1),
                        ("+", lambda: self.zoom_by(1.25)),
                        ("\u2212", lambda: self.zoom_by(0.8))):
            z = tk.Label(foot, text=sym, font=fsm, bg="#1A1A1A", fg=ui.at.W,
                         padx=9, pady=2, cursor="hand2")
            z.pack(side="right", padx=(2, 0), pady=3)
            z.bind("<Button-1>", lambda e, fn=fn: fn())
        tk.Label(foot, text="scroll to zoom  \u00b7  \u2325-drag to pan",
                 font=fsm, bg=BAR_BG, fg="#555555").pack(side="right",
                                                         padx=(0, 10))
        for seq in ("<Button-2>", "<Button-3>", "<Control-Button-1>"):
            cv.bind(seq, self._rotate)
        self.bars[key] = {"bar": bar, "combo": combo, "show": show,
                          "tile": (tile, box, word), "btns": btns,
                          "amt": amt, "amt_lbl": amt_lbl, "note": note,
                          "cv": cv, "rf": rf, "foot": foot}
        self._style(key)

    def _style(self, key):
        b = self.bars[key]
        mode = self.mode.get()
        on = self.on.get()
        tile, box, word = b["tile"]
        bg = "#2A2110" if on else BAR_BG
        fg = ORANGE if on else "#8A8A8A"
        tile.configure(bg=bg, highlightbackground=ORANGE if on else "#333333")
        box.configure(text="\u2611" if on else "\u2610", bg=bg, fg=fg)
        word.configure(bg=bg, fg=fg)
        for m, w in b["btns"].items():
            w.configure(bg="#1A0808" if m == mode else BAR_BG,
                        fg="#CC4444" if m == mode else self.ui.at.G)
        # (a SAM 3 node compares by wipe alone)
        for m in MODES[1:]:
            b["btns"][m].pack_forget()
            if not self._sam:
                b["btns"][m].pack(side="left", padx=(0, 2), before=b["note"])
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
        if n is not None and n["type"] == "output":
            return self.ui.final_path()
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
            # SAM 3 compares the plate with its own matte only: the
            # element over the colour, or everything but the element.
            labels = [MASKED, INVERTED]
        came, self._was = nid != self._was, nid
        was_sam, self._sam = self._sam, sam
        if came and sam:
            # A SAM 3 node opens comparing: its masked element over
            # the colour, by wipe. (What Compare was is put back when
            # another node is opened.)
            if not was_sam:
                self._on_before = self.on.get()
            if self.target.get() not in (MASKED, INVERTED) \
                    or not self.on.get() or self.mode.get() != "Wipe":
                self.target.set(MASKED)
                self.mode.set("Wipe")
                self.on.set(True)
                return                      # (the traces called again)
        elif came and was_sam and self._on_before is not None:
            before, self._on_before = self._on_before, None
            if self.on.get() != before:
                self.on.set(before)
                return
        if sam and self.mode.get() != "Wipe":
            self.mode.set("Wipe")
            return
        if self.target.get() not in labels:
            self.target.set(MASKED if sam else PREVIOUS)
            return                          # (the trace calls again)
        frame = int(getattr(ui, "_frame", 0) or 0)
        pa = self.result_path(nid) if n is not None else None
        shows = self.shows(pa, frame) if pa else [(RGB, ["R", "G", "B"])]
        key = self._visible_key()
        # A node that only adds to the EXR (Z Depth, Normals...) leaves
        # the picture as it was: open it on what it added, or it looks
        # as if it did nothing. Once per node and per set of layers --
        # after that the Show dropdown is the user's.
        if key == getattr(ui, "BLOCK_TAB", None) and not sam:
            added = self.added(nid, pa, frame, shows) if pa else ()
            if came or self._added.get(nid) != added:
                self._added[nid] = added
                want = added[0] if added else RGB
                if self.layer.get() != want:
                    self.layer.set(want)
                    return                  # (the trace calls again)
        if self.layer.get() not in [l for l, _c in shows]:
            self.layer.set(RGB)
            return                          # (the trace calls again)
        # The Input / Output / Merge / Z Depth / Normals... panel has no
        # viewer of a module's: its picture is always shown here, so it
        # has the same exposure, gamma and view buttons as the rest.
        own = key == getattr(ui, "BLOCK_TAB", None) and bool(pa)
        on = self.on.get() or self.layer.get() != RGB or own
        self._on_now = on
        for k, b in self.bars.items():
            b["combo"].configure(values=labels)
            b["show"].configure(values=[l for l, _c in shows])
            self._style(k)
            if not on or k != key:
                b["cv"].place_forget()
                b["foot"].place_forget()
            if not on:
                b["note"].configure(text="")
        if not on or key is None:
            return
        b = self.bars[key]
        # under the bar (which sits under the node graph's strip), with
        # the exposure / view strip along the bottom
        b["bar"].update_idletasks()
        bh = b["bar"].winfo_y() + max(24, b["bar"].winfo_height())
        fh = self.FOOT_H
        b["cv"].place(in_=b["rf"], x=0, y=bh, relwidth=1, relheight=1,
                      height=-(bh + fh))
        b["foot"].place(in_=b["rf"], x=0, rely=1, y=-fh, relwidth=1,
                        height=fh)
        tk.Misc.lift(b["cv"])
        tk.Misc.lift(b["foot"])
        if not self.on.get():
            return self._show_only(b, n, nid, pa, frame)
        if n is None or n["type"] == "input" and self.target.get() == PREVIOUS:
            return self._say(b, "Open a node to compare it with one before "
                                "it.")
        if self.target.get() in (MASKED, INVERTED):
            return self._masked(b, n, nid,
                                self.target.get() == INVERTED)
        tid = self.target_id(nid)
        if tid is None:
            return self._say(b, "Nothing comes before this node.")
        pa, pb = self.result_path(nid), self.result_path(tid)
        # Expansion Studio with a model's Preview up: that preview is
        # the Selected side (with the settings as they are now), so a
        # look can be judged against another node before any Render.
        pv = self.studio_preview(n, key)
        if pv is not None and pb and self.layer.get() == RGB:
            b["note"].configure(
                text=f"Preview: {pv[0]} (not rendered)  \u00b7  Other: "
                     f"{self._label(node(ui.script, tid))}"
                     f"  \u00b7  frame {frame + 1}")
            self._token += 1
            token = self._token

            def work_pv():
                import numpy as np
                other = self.picture(pb, frame)
                if other is None:
                    return None
                mine = np.asarray(self.app._e2m_exposed_display(
                    np.nan_to_num(np.asarray(pv[1], np.float32))))
                if mine.shape[:2] != other.shape[:2]:
                    import cv2
                    mine = cv2.resize(mine, (other.shape[1], other.shape[0]),
                                      interpolation=cv2.INTER_AREA)
                return mine, other

            def done_pv(res, err):
                if token != self._token:
                    return
                if err or not res:
                    return self._say(b, f"Could not read frame {frame + 1}"
                                        + (f": {err}" if err else "."))
                self._shown = res
                self.draw()
            return ui._bg(work_pv, done_pv)
        missing = [self._label(node(ui.script, i))
                   for i, p in ((nid, pa), (tid, pb)) if not p]
        if missing:
            return self._say(b, " and ".join(missing) + " not rendered "
                             "at this frame — Render it first.")
        layer = self.layer.get()
        b["note"].configure(text=f"Selected: {self._label(n)}  ·  Other: "
                                 f"{self._label(node(ui.script, tid))}"
                                 f"  ·  frame {frame + 1}"
                                 + (f"  ·  {layer}" if layer != RGB
                                    else ""))
        self._token += 1
        token = self._token

        def work():
            return (self.shown(pa, frame, layer),
                    self.shown(pb, frame, layer))

        def done(res, err):
            if token != self._token:
                return
            if err or not res or res[0] is None or res[1] is None:
                return self._say(b, f"Could not read frame {frame + 1}"
                                    + (f": {err}" if err else "."))
            self._shown = res
            self.draw()
        ui._bg(work, done)

    def studio_preview(self, n, key):
        """(model name, scene-linear Rec.709 float) of the preview
        Expansion Studio has up for the frame on screen; None when the
        open node is not one, or nothing is previewed there."""
        app = self.app
        if n is None or n.get("type") != "upscale" or key != "upscale":
            return None
        m = getattr(app, "_usc_view_model", None)
        px = getattr(app, "_usc_up_float", None)
        if not m or px is None:
            return None
        try:
            return app.USC_MODEL_NAMES[m], px
        except Exception:
            return None

    def added(self, nid, pa, frame, shows):
        """The layers this node's result has that its source's has not,
        3-channel ones first: what "Add as EXR layer" (or the node
        itself) put in."""
        from node_graph import source_of
        src = source_of(self.ui.script, nid)
        pb = self.result_path(src) if src else None
        had = {l for l, _c in self.shows(pb, frame)} if pb else {RGB}
        new = [(l, c) for l, c in shows if l not in had and l != RGB]
        new.sort(key=lambda lc: len(lc[1]) != 3)
        return tuple(l for l, _c in new)

    def shows(self, folder, frame):
        """The Show dropdown's entries for that frame of a result."""
        from node_graph import frame_files, window_of_path
        names = frame_files(folder)
        win = window_of_path(folder)
        j = frame - (win[0] if win else 0)
        if not names or not 0 <= j < len(names) \
                or not names[j].lower().endswith(".exr"):
            return [(RGB, ["R", "G", "B"])]
        key = ("layers", folder, names[j])
        if key not in self.pics:
            self.pics[key] = layers_of(os.path.join(folder, names[j])) \
                or [(RGB, ["R", "G", "B"])]
        return self.pics[key]

    def shown(self, folder, frame, layer):
        """Frame `frame` of a result as the viewer shows `layer`: the
        picture for RGB, else that channel or layer as a picture (a
        result without it shows its RGB)."""
        import numpy as np
        import depth_node as dn
        from node_graph import frame_files, window_of_path
        if layer == RGB:
            return self.picture(folder, frame)
        names = frame_files(folder)
        win = window_of_path(folder)
        j = frame - (win[0] if win else 0)
        if not names or not 0 <= j < len(names):
            return None
        chans = dict(self.shows(folder, frame)).get(layer)
        if not chans:
            return self.picture(folder, frame)
        key = (folder, names[j], layer)
        if key in self.pics:
            return self.pics[key]
        path = os.path.join(folder, names[j])
        hdr, data = dn.read_exr(path)
        if len(chans) == 3:
            h2 = dict(hdr)
            h2["channels"] = {c: hdr["channels"][k]
                              for c, k in zip("RGB", chans)}
            a = dn.exr_rgb(h2, {c: data[k] for c, k in zip("RGB", chans)})
            name = layer.rsplit(".", 1)[0]
            if name in DATA_LAYERS:
                if float(np.nanmin(a)) < -0.01:       # normals: -1..1
                    a = a * 0.5 + 0.5
                pic = (np.clip(np.nan_to_num(a), 0, 1) * 255).astype(np.uint8)
            else:                                     # a colour layer
                try:
                    cs = self.app._resolve_input_colour(
                        self.app.CS_AUTO, folder, names)[0]
                except Exception:
                    cs = "linear"
                pic = np.asarray(self.app._e2m_exposed_display(
                    self.app._cs_to_lin709(np.nan_to_num(a), cs or "linear")))
        else:
            h2 = dict(hdr)
            h2["channels"] = {c: hdr["channels"][chans[0]] for c in "RGB"}
            v = dn.exr_rgb(h2, {c: data[chans[0]] for c in "RGB"})[:, :, 0]
            if layer == "Z" or layer.endswith(".Z"):
                u = dn.to_display(v, dn.sidecar(folder))
            else:
                u = np.clip(np.nan_to_num(v), 0, 1)
            pic = np.repeat((u * 255).astype(np.uint8)[..., None], 3, axis=2)
        if len(self.pics) > 24:
            self.pics.clear()
        self.pics[key] = pic
        return pic

    def _show_only(self, b, n, nid, pa, frame):
        """Show (no Compare): the chosen layer of the open node's
        result over the module's viewer."""
        layer = self.layer.get()
        if not pa:
            return self._say(b, f"{self._label(n)} not rendered at this "
                                f"frame \u2014 Render it to see its {layer}.")
        b["note"].configure(text=f"{self._label(n)}  \u00b7  {layer}  "
                                 f"\u00b7  frame {frame + 1}")
        self._token += 1
        token = self._token

        def work():
            return self.shown(pa, frame, layer)

        def done(res, err):
            if token != self._token:
                return
            if err or res is None:
                return self._say(b, f"Could not read frame {frame + 1}"
                                    + (f": {err}" if err else "."))
            self._shown = (res, None)
            self.draw()
        self.ui._bg(work, done)

    def set_preview(self, nid, frame, plate, masked, alpha=None):
        """SAM 3's Preview mask came back: show it (Compare on). alpha:
        its matte (0..1), for the inverted compare."""
        self.preview = (nid, int(frame), plate, masked, alpha)
        if not self.on.get():
            self.on.set(True)               # (the trace refreshes)
        else:
            self.refresh()

    def _masked(self, b, n, nid, invert=False):
        """A SAM 3 node: the plate (A) against its masked element over
        the panel's colour (B) -- from a Preview mask just made, else
        from the node's own rendered frames."""
        ui = self.ui
        pv = self.preview
        what = "inverted mask" if invert else "masked element"
        try:
            colour = self.app.sam_removal_color.get()
        except Exception:
            colour = "Green"
        if pv and pv[0] == nid and pv[1] == int(getattr(ui, "_frame", 0)
                                                or 0):
            other = pv[3]
            if invert and pv[4] is not None:
                a = pv[4]
                other = over_colour(pv[2], 1 - a, colour)
            b["note"].configure(
                text="Preview (not rendered)  \u00b7  Selected: plate  "
                     f"\u00b7  Other: {what} over the colour  "
                     f"\u00b7  frame {pv[1] + 1}")
            self._token += 1
            self._shown = (pv[2], other)
            return self.draw()
        pa = self.result_path(nid)
        if not pa:
            # nothing to compare yet: SAM 3's own viewer stays in view
            # (prompts are placed on it), the bar says what to do
            b["cv"].place_forget()
            b["foot"].place_forget()
            self._shown = None
            b["note"].configure(text=f"{self._label(n)} not rendered at "
                                     "this frame \u2014 Preview mask to "
                                     "tune it, Render to keep it.")
            return
        frame = int(getattr(ui, "_frame", 0) or 0)
        b["note"].configure(text=f"Selected: plate  \u00b7  Other: {what} over "
                                 f"{colour}  \u00b7  frame {frame + 1}")
        self._token += 1
        token = self._token

        def work():
            pic = self.picture(pa, frame)
            alpha = self.alpha(pa, frame)
            if pic is None or alpha is None:
                return pic, None
            return pic, over_colour(pic, 1 - alpha if invert else alpha,
                                    colour)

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

    FOOT_H = 40

    def _fit(self, cv, shape):
        """How the picture (H, W) sits in the canvas at this zoom:
        canvas w, h; the source rectangle in view (x0, y0, x1, y1); the
        size it is drawn at; where its corner goes."""
        w, h = max(8, cv.winfo_width()), max(8, cv.winfo_height())
        H, W = shape[0], shape[1]
        sc = min(w / W, h / H) * max(0.05, self.zoom)
        vw, vh = min(W, w / sc), min(H, h / sc)
        x0 = min(max(0.0, self.cx * W - vw / 2), W - vw)
        y0 = min(max(0.0, self.cy * H - vh / 2), H - vh)
        box = (int(x0), int(y0), max(int(x0) + 1, int(round(x0 + vw))),
               max(int(y0) + 1, int(round(y0 + vh))))
        size = (max(1, int(round(vw * sc))), max(1, int(round(vh * sc))))
        self._sc = sc
        return w, h, box, size, (w - size[0]) // 2, (h - size[1]) // 2

    # ── the view: zoom and pan ───────────────────────────────────────
    def zoom_by(self, f):
        self.zoom = min(64.0, max(1.0, self.zoom * float(f)))
        self.draw()

    def zoom_home(self):
        self.zoom, self.cx, self.cy = 1.0, 0.5, 0.5
        self.draw()

    def zoom_1to1(self):
        """One picture pixel to one screen pixel."""
        key = self._visible_key()
        if key is None or self._shown is None:
            return
        cv = self.bars[key]["cv"]
        a = self._shown[0]
        fit = min(max(8, cv.winfo_width()) / a.shape[1],
                  max(8, cv.winfo_height()) / a.shape[0])
        self.zoom = max(1.0, 1.0 / fit) if fit < 1 else 1.0 / fit
        self.draw()

    def _pan_start(self, e):
        self._pan = (e.x, e.y, self.cx, self.cy)
        return "break"

    def _pan_move(self, e):
        p = getattr(self, "_pan", None)
        if not p or self._shown is None:
            return "break"
        H, W = self._shown[0].shape[:2]
        sc = getattr(self, "_sc", 1.0) or 1.0
        self.cx = min(1.0, max(0.0, p[2] - (e.x - p[0]) / sc / W))
        self.cy = min(1.0, max(0.0, p[3] - (e.y - p[1]) / sc / H))
        self.draw()
        return "break"

    def draw(self):
        from PIL import Image, ImageTk
        import numpy as np
        key = self._visible_key()
        if key is None or not getattr(self, "_on_now", False):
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
        w, h, box, size, ox, oy = self._fit(cv, a.shape)
        how = Image.NEAREST if self._sc > 2 else Image.BILINEAR

        def view(x):
            return np.asarray(Image.fromarray(x).crop(box).resize(size, how))
        A = view(a)
        mode = self.mode.get()
        if b is None:                         # Show alone: no compare
            out, mode = A, None
        else:
            if b.shape != a.shape:
                b = np.asarray(Image.fromarray(b).resize(
                    (a.shape[1], a.shape[0]), Image.BILINEAR))
            B = view(b)
            amt = float(self.amount.get()) / 100.0
            out = compose(A, B, mode, self.px, self.py, self.angle,
                          mix=amt, gain=1.0 + amt * 15.0)
        ev, gm = float(self.ev.get()), max(0.05, float(self.gamma.get()))
        if abs(ev) > 1e-3 or abs(gm - 1.0) > 1e-3:
            f = out.astype(np.float32) / 255.0 * (2.0 ** ev)
            out = (np.clip(f, 0, 1) ** (1.0 / gm) * 255).astype(np.uint8)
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
            for sign, t in ((-1, "Selected"), (1, "Other")):
                cv.create_text(cx + sign * nx * 40 - dx * 26,
                               cy + sign * ny * 40 - dy * 26, text=t,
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
