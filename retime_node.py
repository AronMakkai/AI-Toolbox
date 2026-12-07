"""Retime: change a clip's speed, as a node of the graph.

Made for generations that came out in slow motion (a prompt that asked
for slow motion, or a model that runs slow): Retime speeds them up to
the pace the shot needs -- and slows a clip down as well.

It is ADW-Blur's re-time, on AdjustMotionBlur's engine
(motionblur_node.run_times): output frame j shows the moment j x Speed
of the source, and its shutter is open for Speed x Shutter / 360 of a
source frame -- so a clip sped up 4x with a 180 degree shutter smears
two source frames into each output frame, as a camera running at that
speed would have. RIFE makes every moment that falls between frames;
the average is taken in linear light.

The clip comes out SHORTER (faster) or LONGER (slower): Speed 2 turns
120 frames into 60. The frames are numbered on from the clip's first
frame number. Heads and tails are retimed with the rest.
"""
import math
import os
import re

import motionblur_node as mb

ensure, status = mb.ensure, mb.status
SETUP_ROW, SETUP_NAME = False, "RIFE"

SPEEDS = (("0.25", "0.25× (4× slower)"), ("0.5", "0.5× (2× slower)"),
          ("0.75", "0.75×"), ("1.25", "1.25×"), ("1.5", "1.5×"),
          ("2", "2×"), ("2.5", "2.5× (60 → 24 fps)"),
          ("3", "3×"), ("4", "4×"), ("6", "6×"), ("8", "8×"))
DEFAULTS = {"speed": "2", "shutter": "180", "samples": "5", "weight": "box",
            "scale": "auto", "tta": False, "layer": False}
MAX_SAMPLES = 33


def options(n):
    d = dict(DEFAULTS)
    d.update(((n or {}).get("settings") or {}).get("retime") or {})
    try:
        sp = float(d["speed"])
        d["speed"] = f"{sp:g}" if 0.05 <= sp <= 32 else DEFAULTS["speed"]
    except (TypeError, ValueError):
        d["speed"] = DEFAULTS["speed"]
    m = mb.options({"settings": {"motionblur": {
        k: d[k] for k in ("shutter", "samples", "weight", "scale", "tta")}}})
    layer = bool(d.get("layer"))
    d.update(m)
    d["layer"] = layer
    return d


def out_count(n_src, speed):
    """How many frames n_src source frames make at `speed`."""
    return max(1, int(math.floor((n_src - 1) / float(speed) + 1e-6)) + 1)


def plan(n_src, opts):
    """[[(source time, weight)] per output frame]. The shutter is
    measured in OUTPUT frames, so in the source it spans Speed times
    as much; the samples grow with it (one more per source frame
    crossed) so a long smear stays smooth."""
    sp = float(opts["speed"])
    span = sp * float(opts["shutter"]) / 360.0
    n = int(opts["samples"])
    if span > 1:
        n = min(MAX_SAMPLES, max(n, int(math.ceil(span * (n - 1))) + 1))
    base = mb.sample_plan(360.0 * span, n, opts["weight"]) \
        if span > 0 else [(0.0, 1.0)]
    return [[(j * sp + o, w) for o, w in base]
            for j in range(out_count(n_src, sp))]


def numbered(names, count):
    """count frame names in the source's own pattern, from its first
    number on: sh010.1001.exr, sh010.1002.exr..."""
    m = re.match(r"^(.*?)(\d+)(\.[^.]+)$", names[0])
    if not m:
        return [f"frame.{i + 1:04d}.exr" for i in range(count)]
    head, num, ext = m.groups()
    start = int(num)
    return [f"{head}{start + i:0{len(num)}d}{ext}" for i in range(count)]


def run(app, src, out_dir, opts=None, log=print, frame_files=None,
        root=None, weights=True, progress=None, cancel=None):
    """`src` retimed into `out_dir`. Returns out_dir."""
    import shutil
    opts = dict(DEFAULTS, **(opts or {}))
    if frame_files is None:
        from node_graph import frame_files
    names = frame_files(src)
    if not names:
        raise RuntimeError(f"no frames in {src}")
    if not all(f.lower().endswith(".exr") for f in names):
        raise RuntimeError("the frames are not EXR — put a MOV → "
                           "EXR node before it")
    sp = float(opts["speed"])
    times = plan(len(names), opts)
    outs = numbered(names, len(times))
    near = [min(len(names) - 1, int(round(j * sp)))
            for j in range(len(times))]
    log(f"  speed {sp:g}×: {len(names)} → {len(outs)} frame(s), "
        f"shutter {opts['shutter']}°, {len(times[0])} samples per frame")
    if abs(sp - 1.0) < 1e-6 and len(times[0]) == 1:
        os.makedirs(out_dir, exist_ok=True)
        for f in names:
            shutil.copy2(os.path.join(src, f), os.path.join(out_dir, f))
        return mb._finish(src, out_dir, opts, len(names), log)
    out = mb.run_times(app, src, out_dir, names, times, outs, near, opts,
                       log, progress, cancel, root, weights, "Retime")
    try:
        import json
        with open(os.path.join(out_dir, "_adw_retime.json"), "w") as fh:
            json.dump({"speed": sp, "frames_in": len(names),
                       "frames_out": len(outs),
                       "shutter": float(opts["shutter"])}, fh, indent=1)
    except Exception:
        pass
    return out
