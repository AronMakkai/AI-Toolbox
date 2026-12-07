"""AdjustMotionBlur: add motion blur to a clip, as a node of the graph.

The idea is ADW-Blur's (the original app's re-time and motion blur
module): RIFE makes the frames that lie BETWEEN the clip's frames, and
each output frame is the average of the moments its shutter was open
for. What is new here is how it is done:

  * ONE worker process loads RIFE once and walks the whole clip.
    (ADW-Blur started a process -- and loaded the model -- for every
    pair of frames, and again for every doubling.)
  * It works in float from the EXRs themselves. Scene-linear values
    are squeezed to 0..1 for the model with a curve that can be undone
    (so highlights above 1 survive), and the in-between frames are
    brought back to linear before they are averaged: the blur is an
    average of LIGHT, as a real shutter's is. (ADW-Blur went through
    8-bit PNGs and averaged display values.)
  * Only the moments the shutter needs are made, at exact times where
    the installed RIFE takes a timestep (4.x), and a moment two frames
    share is made once.
  * No PNG cache, no RIFE cache, no re-time: the node writes the same
    frames it was given, blurred. Every other channel of each EXR
    (alpha, Z, mattes, layers) is copied across as it was.

It adds blur; nothing can take away blur that is already in the
picture. The shutter is centred on the frame: 180 degrees averages a
quarter of a frame either side.

It needs RIFE: Setup & Install -> Components -> RIFE (~/RifeApp, the
install Fix Missing Frames uses). RIFE's code and its weights are MIT.
"""
import json
import os
import shutil
import subprocess
import sys
import threading

RIFE_DIR = os.path.expanduser("~/RifeApp/practical-RIFE")
RIFE_PY = os.path.expanduser(
    r"~\RifeApp\venv\Scripts\python.exe" if os.name == "nt"
    else "~/RifeApp/venv/bin/python3")
SETUP_ROW = False          # (its install is the RIFE row Setup already has)
SETUP_NAME = "RIFE"

SHUTTERS = (("45", "45°"), ("90", "90°"), ("180", "180° (film)"),
            ("270", "270°"), ("360", "360° (one frame)"),
            ("540", "540°"), ("720", "720° (two frames)"))
SAMPLES = (("3", "Draft (3)"), ("5", "Standard (5)"), ("9", "Fine (9)"),
           ("17", "Finest (17)"))
WEIGHTS = (("box", "Even (a real shutter)"), ("soft", "Soft (centre-weighted)"))
SCALES = (("auto", "Auto"), ("1.0", "Full"), ("0.5", "Half (4K, big moves)"),
          ("0.25", "Quarter"))
DEFAULTS = {"shutter": "180", "samples": "5", "weight": "box",
            "scale": "auto", "tta": False, "layer": False}
# "Add as EXR layer": the result goes beside the picture under this
# name (<name>.R / .G / .B), by the node that made it.
LAYER = {"AdjustMotionBlur": "motionblur", "Retime": "retime"}
LEGACY_STEPS = 8           # an older RIFE only halves: times snap to 1/8


def options(n):
    d = dict(DEFAULTS)
    d.update(((n or {}).get("settings") or {}).get("motionblur") or {})
    try:                      # any angle (the disk sets it by the degree)
        d["shutter"] = str(int(round(min(720.0, max(0.0, float(d["shutter"]))))))
    except (TypeError, ValueError):
        d["shutter"] = DEFAULTS["shutter"]
    for k, table in (("samples", SAMPLES), ("weight", WEIGHTS),
                     ("scale", SCALES)):
        if str(d[k]) not in dict(table):
            d[k] = DEFAULTS[k]
        d[k] = str(d[k])
    d["tta"] = bool(d["tta"])
    d["layer"] = bool(d.get("layer"))
    return d


def status(root=None):
    """(ready, sentence)."""
    rife = root or RIFE_DIR
    if not os.path.isfile(RIFE_PY) and root is None:
        return False, "RIFE is not installed."
    if not os.path.isdir(os.path.join(rife, "train_log")):
        return False, "RIFE's model is not installed."
    return True, "RIFE is installed."


def ensure(log=print, root=None):
    ready, said = status(root)
    if not ready:
        raise RuntimeError(said + " Setup & Install → Components → "
                           "RIFE → Install.")


def sample_plan(shutter_deg, samples, weight="box"):
    """The moments a frame's shutter is open for: [(offset in frames,
    weight)], centred on the frame, weights summing to 1."""
    s = max(0.0, float(shutter_deg)) / 360.0
    n = max(1, int(samples))
    if s <= 0 or n == 1:
        return [(0.0, 1.0)]
    out = []
    for j in range(n):
        o = -s / 2 + s * j / (n - 1)
        w = 1.0 if weight == "box" else 1.0 - abs(o) / (s / 2) * 0.85
        out.append((o, w))
    tot = sum(w for _o, w in out)
    return [(o, w / tot) for o, w in out]


def moment(i, offset, count, steps=64):
    """Where frame i's sample at `offset` lies: (k, f) -- between
    frames k and k+1, f of the way (f snapped to 1/steps; 0 = frame k
    itself). Past either end of the clip it is the end frame."""
    return moment_at(i + offset, count, steps)


def moment_at(t, count, steps=64):
    """moment() for a time t in source frames."""
    t = min(max(float(t), 0.0), count - 1.0)
    k = int(t)
    f = round((t - k) * steps) / steps
    if f >= 1.0:
        k, f = k + 1, 0.0
    if k >= count - 1:
        k, f = count - 1, 0.0
    return k, f


def encode(x):
    """Scene-linear (>= 0, any height) to 0..1 for the model."""
    import numpy as np
    x = np.maximum(np.nan_to_num(x, posinf=1e4), 0.0)
    return (x / (1.0 + x)) ** (1.0 / 2.2)


def decode(e):
    """encode() undone."""
    import numpy as np
    e = np.clip(e, 0.0, 0.9998) ** 2.2
    return e / (1.0 - e)


# ── the worker process (runs under RIFE's own Python) ───────────────
def _worker(job_path):
    """`python motionblur_node.py --worker job.json`. Talks on stdout:
    "P i n" progress, "L text" log, "F i path" frame i is ready (a
    float16 .npy, linear RGB), "E reason" it cannot go on."""
    import numpy as np
    with open(job_path) as fh:
        job = json.load(fh)

    def say(kind, text):
        sys.stdout.write(f"{kind} {text}\n")
        sys.stdout.flush()
    frames, out_dir = job["frames"], job["out"]
    count = len(frames)
    # what each output frame is made of: [[(source time, weight)...]...]
    times = [[tuple(p) for p in ts] for ts in job["times"]]
    stub = bool(job.get("stub"))

    if job.get("npy"):
        def load(p):
            return np.load(p).astype(np.float32)
    else:
        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        import cv2

        def load(p):
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if im is None or im.ndim != 3:
                raise IOError("cannot read " + p)
            return np.ascontiguousarray(im[:, :, 2::-1]).astype(np.float32)
        try:
            load(frames[0])
        except Exception:
            say("E", "noexr")
            sys.exit(5)

    held = {}

    def read(k):
        if k not in held:
            held[k] = load(frames[k])
            for old in [j for j in held if j > k + 3]:
                del held[old]
        return held[k]

    steps = 64
    if stub:
        def between(k, f):
            return (1.0 - f) * read(k) + f * read(k + 1)
    else:
        import torch
        from torch.nn import functional as F
        import warnings
        warnings.filterwarnings("ignore")
        sys.path.insert(0, job["rife"])
        os.chdir(job["rife"])
        torch.set_grad_enabled(False)
        dev = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available() else "cpu")
        try:
            try:
                from model.RIFE_HDv2 import Model
                model = Model()
                model.load_model("train_log", -1)
            except Exception:
                from train_log.RIFE_HDv3 import Model
                model = Model()
                model.load_model("train_log", -1)
        except Exception:
            from model.RIFE_HD import Model
            model = Model()
            model.load_model("train_log", -1)
        ver = getattr(model, "version", 0)
        model.eval()
        model.device()
        exact = ver >= 3.9
        # RIFE's own code knows two places to run: CUDA, else the CPU
        # (model.device() just put the weights there, and its warp
        # builds its grids there). On a Mac that left the weights on
        # the CPU while the frames went to MPS: "Input type
        # (MPSFloatType) and weight type (torch.FloatTensor)". So the
        # model is MOVED to MPS here -- weights and RIFE's own idea of
        # where it is -- then tried on a small pair against the CPU's
        # answer; anything wrong, and it runs on the CPU as before.
        root = os.path.realpath(job["rife"])

        def place(d):
            for m in list(sys.modules.values()):
                f = getattr(m, "__file__", None)
                if not f or not os.path.realpath(f).startswith(root):
                    continue
                if isinstance(getattr(m, "device", None), torch.device):
                    m.device = d
                if isinstance(getattr(m, "backwarp_tenGrid", None), dict):
                    m.backwarp_tenGrid.clear()
            for part in ("flownet", "contextnet", "fusionnet", "unet"):
                net = getattr(model, part, None)
                if net is not None and hasattr(net, "to"):
                    net.to(d)

        def probe(d):
            g = torch.Generator().manual_seed(7)
            a = torch.rand(1, 3, 128, 128, generator=g).to(d)
            b = torch.rand(1, 3, 128, 128, generator=g).to(d)
            o = model.inference(a, b, 0.5, 1.0) if exact \
                else model.inference(a, b, scale=1.0)
            return o.float().cpu()

        if dev.type == "mps":
            cpu = torch.device("cpu")
            try:
                place(cpu)
                want = probe(cpu)
                place(dev)
                got = probe(dev)
                if not bool(torch.isfinite(got).all()) \
                        or float((got - want).abs().max()) > 0.05:
                    raise RuntimeError("its answer differs from the CPU's")
            except Exception as ex:
                say("L", f"  RIFE does not run on mps here ({ex}) "
                         "\u2014 using the CPU (slower)")
                dev = cpu
                place(dev)
        if not exact:
            steps = LEGACY_STEPS
        h, w = read(0).shape[:2]
        scale = job["scale"]
        ladder = [s for s in (scale, 0.5, 0.25) if s <= scale]
        ladder = sorted(set(ladder), reverse=True)
        say("L", f"  RIFE {ver or '?'} on {dev} — {count} frame(s), "
                 f"{w}×{h}, flow scale {scale:g}"
                 + ("" if exact else "; this RIFE only halves, so times "
                                     "snap to 1/8 of a frame"))
        tens = {}

        def tensor(k):
            if k not in tens:
                e = encode(read(k))
                t = torch.from_numpy(np.ascontiguousarray(
                    e.transpose(2, 0, 1))).to(dev).float().unsqueeze(0)
                tens[k] = t
                for old in [j for j in tens if abs(j - k) > 2]:
                    del tens[old]
            return tens[k]

        def pad(t, s):
            m = max(128, int(128 / s))
            ph, pw = ((h - 1) // m + 1) * m, ((w - 1) // m + 1) * m
            return F.pad(t, (0, pw - w, 0, ph - h), mode="replicate")

        def infer(a, b, t, s):
            def one(a, b):
                if exact:
                    return model.inference(a, b, t, s)
                return model.inference(a, b, scale=s)
            out = one(a, b)
            if job.get("tta"):
                fl = one(torch.flip(a, [3]), torch.flip(b, [3]))
                out = (out + torch.flip(fl, [3])) / 2
            return out

        def at(a, b, q, depth, s):
            """Legacy: the frame q / 2**depth of the way, by halving."""
            if q == 0:
                return a
            if q == 2 ** depth:
                return b
            mid = infer(a, b, 0.5, s)
            half = 2 ** (depth - 1)
            if q == half:
                return mid
            return at(a, mid, q, depth - 1, s) if q < half \
                else at(mid, b, q - half, depth - 1, s)

        def between(k, f):
            nonlocal ladder
            while True:
                s = ladder[0]
                try:
                    a, b = pad(tensor(k), s), pad(tensor(k + 1), s)
                    if exact:
                        o = infer(a, b, float(f), s)
                    else:
                        o = at(a, b, int(round(f * steps)), 3, s)
                    o = o[0, :, :h, :w].clamp(0, 1).float().cpu().numpy()
                    return decode(o.transpose(1, 2, 0))
                except RuntimeError as ex:
                    if "out of memory" not in str(ex).lower() \
                            or len(ladder) < 2:
                        raise
                    ladder = ladder[1:]
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    say("L", f"  out of memory — flow scale down to "
                             f"{ladder[0]:g}")

    made = {}                      # (k, f) -> linear float16, shared moments

    def sample(k, f):
        if f == 0.0:
            return read(k)
        key = (k, f)
        if key not in made:
            made[key] = between(k, f).astype(np.float16)
        return made[key].astype(np.float32)
    os.makedirs(out_dir, exist_ok=True)
    total = len(times)
    for i, ts in enumerate(times):
        acc = None
        for t, wgt in ts:
            k, f = moment_at(t, count, steps)
            x = sample(k, f) * wgt
            acc = x if acc is None else acc + x
        p = os.path.join(out_dir, f"{i:06d}.npy")
        np.save(p, acc.astype(np.float16 if job.get("half") else np.float32))
        lo = min(t for t, _w in ts)
        for key in [key for key in made if key[0] < lo - 1]:
            del made[key]
        for k in [k for k in held if k < lo - 1]:
            del held[k]
        say("F", f"{i} {p}")
        say("P", f"{i + 1} {total}")
    say("L", "  done")


# ── the node's side ─────────────────────────────────────────────────
def _write(src, dst, rgb, layer=None):
    """`src` EXR copied to `dst` with its R, G, B replaced by `rgb`
    (each in the type it had); every other channel and the header as
    they were. With `layer`: R, G, B stay as they were too, and `rgb`
    is added as <layer>.R / .G / .B."""
    import Imath
    import depth_node as dn
    hdr, chans = dn.read_exr(src)
    extra = {}
    for i, c in enumerate("RGB"):
        if c in chans:
            full = hdr["channels"][c].type.v == Imath.PixelType.FLOAT
            extra[f"{layer}.{c}" if layer else c] = (
                rgb[:, :, i], "float" if full else "half")
    dn.add_channels(dst, hdr, chans, extra)


def run(app, src, out_dir, opts=None, log=print, frame_files=None,
        root=None, weights=True, progress=None, cancel=None):
    """`src`'s frames, blurred, into `out_dir`. `weights` False: a
    stand-in for RIFE (a cross-fade) under this Python -- the tests'."""
    opts = dict(DEFAULTS, **(opts or {}))
    if frame_files is None:
        from node_graph import frame_files
    names = frame_files(src)
    if not names:
        raise RuntimeError(f"no frames in {src}")
    if not all(f.lower().endswith(".exr") for f in names):
        raise RuntimeError("the frames are not EXR — put a MOV → "
                           "EXR node before it")

    os.makedirs(out_dir, exist_ok=True)
    plan = sample_plan(opts["shutter"], opts["samples"], opts["weight"])
    if len(plan) == 1 or len(names) < 2:
        log("  nothing to blur — frames pass through")
        for f in names:
            shutil.copy2(os.path.join(src, f), os.path.join(out_dir, f))
        return _finish(src, out_dir, opts, len(names), log)
    log(f"  shutter {opts['shutter']}°, {len(plan)} samples per frame, "
        f"{len(names)} frame(s)")
    times = [[(i + o, w) for o, w in plan] for i in range(len(names))]
    return run_times(app, src, out_dir, names, times, names,
                     list(range(len(names))), opts, log, progress, cancel,
                     root, weights, "AdjustMotionBlur")


def run_times(app, src, out_dir, names, times, outs, chans_from, opts,
              log=print, progress=None, cancel=None, root=None,
              weights=True, label="AdjustMotionBlur"):
    """The engine both nodes share. Output frame j is the weighted sum
    of the clip at the source times times[j] ([(t, w)], t in source
    frames, RIFE making whatever lies between), written as outs[j]
    with every other channel taken from source frame chans_from[j]."""
    import numpy as np

    def tell(f, text):
        if progress:
            progress(f, text)
    os.makedirs(out_dir, exist_ok=True)
    if weights:
        ensure(log, root)
    first = np.asarray(app._ups_raw_float(os.path.join(src, names[0])))
    width = first.shape[1]
    scale = (1.0 if width <= 2300 else 0.5) if opts["scale"] == "auto" \
        else float(opts["scale"])
    work = os.path.join(out_dir, ".work")
    os.makedirs(work, exist_ok=True)
    job = {"frames": [os.path.join(src, f) for f in names], "out": work,
           "times": times, "scale": scale, "tta": opts["tta"],
           "rife": root or RIFE_DIR, "stub": not weights, "half": True}
    py = RIFE_PY if weights else sys.executable

    def launch(job):
        jp = os.path.join(work, "job.json")
        with open(jp, "w") as fh:
            json.dump(job, fh)
        p = subprocess.Popen([py, "-u", os.path.abspath(__file__),
                              "--worker", jp], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True,
                             env=dict(os.environ, PYTHONUNBUFFERED="1",
                                      OPENCV_IO_ENABLE_OPENEXR="1"))
        err = []
        t = threading.Thread(target=lambda: err.extend(p.stderr), daemon=True)
        t.start()
        why = None
        for ln in p.stdout:
            kind, _, rest = ln.rstrip("\n").partition(" ")
            if kind == "L":
                log(rest)
            elif kind == "E":
                why = rest
            elif kind == "P":
                i, n = rest.split()
                tell(int(i) / max(1, int(n)), f"{label}: frame {i}/{n}")
            elif kind == "F":
                i, path = rest.split(" ", 1)
                rgb = np.load(path).astype(np.float32)
                _write(os.path.join(src, names[chans_from[int(i)]]),
                       os.path.join(out_dir, outs[int(i)]), rgb,
                       LAYER.get(label, "motionblur")
                       if opts.get("layer") else None)
                os.remove(path)
            if cancel and cancel():
                p.kill()
                why = "stopped"
                break
        p.wait()
        t.join(2)
        for pipe in (p.stdout, p.stderr):
            try:
                pipe.close()
            except Exception:
                pass
        if why == "stopped":
            raise RuntimeError(f"{label} stopped by you")
        if why == "noexr":
            return False
        if p.returncode != 0:
            tail = "".join(err)[-600:].strip()
            raise RuntimeError("RIFE stopped" + (
                f": {tail.splitlines()[-1]}" if tail
                else f" (exit {p.returncode})"))
        return True
    try:
        if not launch(job):
            # RIFE's Python cannot read EXR: hand it the pixels instead.
            log("  RIFE's Python cannot read EXR — handing it the "
                "frames (slower, needs disk)")
            npys = []
            for i, f in enumerate(names):
                a = np.asarray(app._ups_raw_float(os.path.join(src, f)),
                               np.float32)[:, :, :3]
                q = os.path.join(work, f"in_{i:06d}.npy")
                np.save(q, a.astype(np.float16))
                npys.append(q)
            if not launch(dict(job, frames=npys, npy=True)):
                raise RuntimeError("RIFE could not read the frames")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return _finish(src, out_dir, opts, len(outs), log)


def _finish(src, out_dir, opts, n, log):
    try:                      # the picture's colour is what it was
        for note in os.listdir(src):
            if note.startswith("_adw_") and note.endswith(".json"):
                shutil.copy2(os.path.join(src, note),
                             os.path.join(out_dir, note))
    except Exception:
        pass
    log(f"  {n} frame(s) → {out_dir}")
    return out_dir


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    _worker(sys.argv[2])
