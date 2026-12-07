"""Z Depth: Video Depth Anything - Small, as a node of the graph.

Video Depth Anything (ByteDance; the Small model and its code are
Apache-2.0 -- free for commercial use) estimates depth for every frame
of a clip, steady from frame to frame. It runs on the computer itself:
CUDA, Apple Silicon (MPS) or the CPU. Nothing is sent anywhere.

The model's code and weights are not part of the app. The first run
(or Setup -> Local models, or the node's own button) downloads them
into ~/.ai_toolbox/models/video_depth_anything:
  * the code, from GitHub, at a fixed commit (CODE_SHA) -- only the
    model package, its one helper file and the licence are kept;
  * the weights, video_depth_anything_vits.pth, from Hugging Face;
  * einops / easydict / tqdm / torchvision, with pip, if missing.

How a run goes (run):
  1. the frames are read as they look on screen, at most MAX_SIDE;
  2. the model runs in a worker process of its own (`python
     depth_node.py --worker job.json`): a crash there cannot take the
     app down, and its memory is given back when it ends;
  3. the depth is brought back to the plate's full size -- with "Edge
     refine", by a guided filter that follows the plate's own edges;
  4. it is written in the convention asked for, as a `Z` channel:
     added to the frame itself (its RGB(A) and every other channel
     copied across untouched -- Nuke reads it as depth.Z), or as a
     depth picture of its own (R = G = B, and Z);
  5. `_adw_depth.json` beside the frames says what the numbers mean.

The model gives relative disparity (near is large) with no unit. Over
the whole clip it is scaled to 0..1 (near = 1, the clip's LOW_PCT ..
HIGH_PCT range so a few stray pixels do not squash the rest). From
there: "Normalised" writes it as it is (what ZDefocus's "far = 0"
expects); "1/Z" and "Distance" place the clip's nearest point at Near
and its farthest at Far, in scene units, linear in 1/Z (as disparity
is). These are not measured distances -- the model does not know
metres -- but they are a consistent, plausible depth to grade with.
"""
import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile

# (an op MPS does not have runs on the CPU instead of failing)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

MODEL_DIR = os.path.expanduser("~/.ai_toolbox/models/video_depth_anything")
CODE_SHA = "4f5ae23172ba60fd7bc11ef671cca678842c7072"
CODE_URL = ("https://codeload.github.com/DepthAnything/"
            f"Video-Depth-Anything/zip/{CODE_SHA}")
WEIGHTS_NAME = "video_depth_anything_vits.pth"
WEIGHTS_URL = ("https://huggingface.co/depth-anything/"
               f"Video-Depth-Anything-Small/resolve/main/{WEIGHTS_NAME}")
WEIGHTS_MB = 116
NEEDS = (("einops", "einops"), ("easydict", "easydict"), ("tqdm", "tqdm"),
         ("torchvision", "torchvision"))
CONFIG = {"encoder": "vits", "features": 64,
          "out_channels": [48, 96, 192, 384]}
MODEL_NAME = "Video Depth Anything Small"
LICENCE = "Apache-2.0"

# The node's settings: key -> ((value, what the panel says), ...)
OUTPUTS = (("add_z", "Add Z to the picture"),
           ("depth_only", "Depth picture only"))
CONVENTIONS = (("norm", "Normalised, near = 1"),
               ("norm_inv", "Normalised, near = 0"),
               ("inv_z", "1/Z, from Near and Far"),
               ("distance", "Distance Z, Near to Far"))
QUALITY = (("518", "Standard (518 px)"), ("756", "Fine (756 px)"),
           ("1024", "Finest (1024 px)"))
TEMPORAL = (("on", "On — steady"),
            ("off", "Off — each frame alone"))
SHOWS = (("grey", "Z grey"), ("heat", "Z heat"))
DEPTH_LAYER = "depth"      # depth.R / G / B (grey or heat) beside Z
DEFAULTS = {"layer": True, "show": "grey", "output": "add_z",
            "convention": "norm", "size": "518",
            "near": 1.0, "far": 100.0, "sky_far": True, "edge": True,
            "temporal": "on"}
MAX_SIDE = 1280        # frames are read at most this wide for the model
LOW_PCT, HIGH_PCT = 0.5, 99.5   # the clip's range, outliers left out
FAR_AWAY = 1.0e6       # Distance for "infinitely far", with Sky = far off
SIDECAR = "_adw_depth.json"


def options(n):
    """A node's depth settings, filled in with the defaults (and the
    first version's "look" read as a convention)."""
    d = dict(DEFAULTS)
    st = dict(((n or {}).get("settings") or {}).get("depth") or {})
    look = st.pop("look", None)
    if look and "convention" not in st:
        st["convention"] = {"near_black": "norm_inv"}.get(look, "norm")
        st.setdefault("output", "depth_only")
    # "Add as EXR layer" (the tick) is what decides; an older node
    # that only says "output" is read through it.
    if "layer" not in st and "output" in st:
        st["layer"] = st["output"] == "add_z"
    d.update(st)
    d["layer"] = bool(d["layer"])
    d["output"] = "add_z" if d["layer"] else "depth_only"
    for k in ("near", "far"):
        try:
            d[k] = float(d[k])
        except (TypeError, ValueError):
            d[k] = DEFAULTS[k]
    d["near"] = max(1e-4, d["near"])
    d["far"] = max(d["near"] * 1.001, d["far"])
    d["size"] = str(d["size"]) if str(d["size"]) in dict(QUALITY) else "518"
    d["show"] = d["show"] if d["show"] in dict(SHOWS) else "grey"
    return d


def code_dir(root=None):
    return os.path.join(root or MODEL_DIR, "code")


def weights_path(root=None):
    return os.path.join(root or MODEL_DIR, WEIGHTS_NAME)


def missing_packages():
    import importlib.util
    out = []
    for mod, pkg in NEEDS:
        try:
            if importlib.util.find_spec(mod) is None:
                out.append(pkg)
        except Exception:
            out.append(pkg)
    return out


def status(root=None):
    """(ready, sentence) -- what the first run will have to fetch."""
    todo = []
    if not os.path.isfile(os.path.join(code_dir(root), "video_depth_anything",
                                       "video_depth.py")):
        todo.append("the model's code (GitHub, < 1 MB)")
    if not os.path.isfile(weights_path(root)):
        todo.append(f"the weights ({WEIGHTS_MB} MB, Hugging Face)")
    pk = missing_packages()
    if pk:
        todo.append("the Python packages " + ", ".join(pk))
    if not todo:
        return True, "Installed — runs on this computer (" + device() + ")."
    return False, "The first run downloads " + " and ".join(todo) + "."


def device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None \
                and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _download(url, dst, log, label):
    """url -> dst, through a .part file, saying how far it has got."""
    import urllib.request
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "StudioToolbox"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        got, said = 0, -1
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            got += len(chunk)
            if total:
                pct = int(got * 100 / total) // 20 * 20
                if pct != said:
                    said = pct
                    log(f"  {label}: {pct}%  ({got >> 20} of "
                        f"{total >> 20} MB)")
    os.replace(part, dst)


def ensure(log=print, root=None):
    """Fetch whatever is missing. Safe to call every run."""
    root = root or MODEL_DIR
    cd = code_dir(root)
    if not os.path.isfile(os.path.join(cd, "video_depth_anything",
                                       "video_depth.py")):
        log("Z Depth: downloading Video Depth Anything's code…")
        z = os.path.join(root, "code.zip")
        _download(CODE_URL, z, log, "code")
        tmp = cd + ".new"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                rel = m.split("/", 1)[1] if "/" in m else ""
                keep = (rel.startswith("video_depth_anything/")
                        or rel in ("utils/util.py", "LICENSE"))
                if not keep or m.endswith("/") or ".." in rel:
                    continue
                out = os.path.join(tmp, *rel.split("/"))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with zf.open(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        open(os.path.join(tmp, "utils", "__init__.py"), "a").close()
        shutil.rmtree(cd, ignore_errors=True)
        os.replace(tmp, cd)
        os.remove(z)
    if not os.path.isfile(weights_path(root)):
        log(f"Z Depth: downloading the Small model ({WEIGHTS_MB} MB)…")
        _download(WEIGHTS_URL, weights_path(root), log, "weights")
    pk = missing_packages()
    if pk:
        import subprocess
        log("Z Depth: installing " + ", ".join(pk) + "…")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q"]
                           + pk, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("pip could not install " + ", ".join(pk)
                               + ": " + (r.stderr or r.stdout)[-300:])


def _import(root=None):
    """The model class, imported from the downloaded code. Its helper
    package is called "utils": a module of that name already loaded
    (someone else's) is put aside while it is imported."""
    cd = code_dir(root)
    keep = {k: v for k, v in sys.modules.items()
            if k == "utils" or k.startswith("utils.")}
    for k in keep:
        del sys.modules[k]
    sys.path.insert(0, cd)
    try:
        import logging
        logging.getLogger("dinov2").setLevel(logging.ERROR)
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            from video_depth_anything.video_depth import VideoDepthAnything
            from video_depth_anything.dinov2_layers import attention as _att
        _lean_attention(_att.Attention)
    finally:
        sys.path.remove(cd)
        for k in [k for k in sys.modules
                  if k == "utils" or k.startswith("utils.")]:
            mod = sys.modules[k]
            if str(getattr(mod, "__file__", "") or "").startswith(cd):
                sys.modules["_vda_" + k] = mod   # (the model keeps its own)
            del sys.modules[k]
        sys.modules.update(keep)
    return VideoDepthAnything


def _lean_attention(cls):
    """The encoder's attention, without its full attention matrix.

    Without xFormers (never on a Mac) DINOv2 computes softmax(q k^T)
    whole: for the 32 frames the model reads at once that is 32 x 6
    heads x ~2,400^2 floats -- 4-5 GB, which is what ran a 7 GB machine
    out of memory. torch's scaled_dot_product_attention gives the same
    result in pieces (flash / memory-efficient kernels on CUDA and MPS,
    a chunked loop on the CPU)."""
    import torch.nn.functional as F
    if getattr(cls, "_lean", False):
        return

    def forward(self, x, *a, **k):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, kk, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, kk, v, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))
    cls.forward = forward
    cls._lean = True




def build(root=None, dev="cpu", weights=True):
    """The network on `dev`. `weights` False: untrained (the tests')."""
    import torch
    cls = _import(root)
    net = cls(**CONFIG)
    if weights:
        sd = torch.load(weights_path(root), map_location="cpu")
        net.load_state_dict(sd, strict=True)
    return net.to(dev).eval()


def _quiet_autocast(fp32):
    """torch.autocast kept out of the way off CUDA (MPS / CPU builds
    differ in what autocast they accept)."""
    import torch
    plain = torch.autocast
    if fp32:
        torch.autocast = lambda *a, **k: contextlib.nullcontext()
    return plain


def estimate(net, frames, size=518, dev="cpu", temporal=True,
             progress=None):
    """Relative disparity, (N, h, w) float32, for frames (N, h, w, 3)
    uint8 RGB. `temporal`: the model's own overlapping 32-frame windows
    (steady); off: every frame on its own. `progress(i, n)`."""
    import numpy as np
    import torch
    fp32 = dev != "cuda"
    plain = _quiet_autocast(fp32)
    try:
        if temporal:
            import video_depth_anything.video_depth as vd
            n_win = max(1, -(-len(frames) // (32 - 10)))
            orig = vd.tqdm

            def counting(it, *a, **k):
                for i, x in enumerate(it):
                    if progress:
                        progress(min(i, n_win), n_win)
                    yield x
            vd.tqdm = counting
            try:
                with contextlib.redirect_stderr(open(os.devnull, "w")):
                    d, _fps = net.infer_video_depth(
                        frames, 24, input_size=int(size), device=dev,
                        fp32=fp32)
            finally:
                vd.tqdm = orig
            return np.asarray(d, np.float32)
        import cv2
        import torch.nn.functional as F
        h, w = frames.shape[1:3]
        s = int(size) / min(h, w)
        mh, mw = (max(14, int(round(h * s / 14)) * 14),
                  max(14, int(round(w * s / 14)) * 14))
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        out = []
        for i, f in enumerate(frames):
            x = cv2.resize(f, (mw, mh), interpolation=cv2.INTER_CUBIC)
            x = (x.astype(np.float32) / 255.0 - mean) / std
            t = torch.from_numpy(x.transpose(2, 0, 1)[None, None]).to(dev)
            with torch.no_grad():
                d = net.forward(t)[0]                # (1, mh, mw)
            d = F.interpolate(d[None].float(), size=(h, w), mode="bilinear",
                              align_corners=True)[0, 0]
            out.append(d.cpu().numpy())
            if progress:
                progress(i + 1, len(frames))
        return np.stack(out, 0).astype(np.float32)
    finally:
        torch.autocast = plain


# ── the worker process ──────────────────────────────────────────────
def _worker(job_path):
    """`python depth_node.py --worker job.json`: the model on the frames
    in job["frames"] (.npy), disparity to job["out"] (.npy). Talks on
    stdout, one line at a time: "P i n" (progress), "L text" (log)."""
    import numpy as np
    with open(job_path) as fh:
        job = json.load(fh)

    def say(kind, text):
        sys.stdout.write(f"{kind} {text}\n")
        sys.stdout.flush()
    frames = np.load(job["frames"], mmap_mode="r")
    frames = np.ascontiguousarray(frames)
    dev = job.get("device") or device()

    def go(dev):
        net = build(job.get("root"), dev, weights=bool(job.get("weights")))
        say("L", f"  model on {dev} — {len(frames)} frame(s), "
                 f"{frames.shape[2]}×{frames.shape[1]} → "
                 f"{job['size']} px, temporal {job['temporal']}")
        return estimate(net, frames, job["size"], dev,
                        temporal=job["temporal"] == "on",
                        progress=lambda i, n: say("P", f"{i} {n}"))
    try:
        d = go(dev)
    except Exception as ex:
        if dev == "cpu":
            raise
        say("L", f"  {dev} failed ({str(ex)[:120]}) — on the CPU "
                 "instead")
        d = go("cpu")
    np.save(job["out"], d)
    say("L", "  depth estimated")


def estimate_in_worker(frames, size, temporal, work, log, progress=None,
                       cancel=None, root=None, weights=True):
    """Run the model in a process of its own (see _worker). `cancel()`
    True stops it. Returns disparity (N, h, w) float32."""
    import numpy as np
    os.makedirs(work, exist_ok=True)
    fr, out = os.path.join(work, "frames.npy"), os.path.join(work, "disp.npy")
    np.save(fr, frames)
    job = os.path.join(work, "job.json")
    with open(job, "w") as fh:
        json.dump({"frames": fr, "out": out, "size": str(size),
                   "temporal": temporal, "root": root or MODEL_DIR,
                   "weights": bool(weights)}, fh)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__),
                          "--worker", job], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env,
                         cwd=os.path.dirname(os.path.abspath(__file__)))
    err = []
    t = threading.Thread(target=lambda: err.extend(p.stderr), daemon=True)
    t.start()
    stopped = False
    for ln in p.stdout:
        kind, _, rest = ln.rstrip("\n").partition(" ")
        if kind == "P" and progress:
            try:
                i, n = rest.split()
                progress(int(i), int(n))
            except ValueError:
                pass
        elif kind == "L":
            log(rest)
        if cancel and cancel():
            stopped = True
            p.kill()
            break
    p.wait()
    t.join(2)
    for pipe in (p.stdout, p.stderr):
        try:
            pipe.close()
        except Exception:
            pass
    if stopped or (cancel and cancel()):
        raise RuntimeError("Z Depth stopped by you")
    if p.returncode != 0 or not os.path.isfile(out):
        tail = "".join(err)[-600:].strip()
        raise RuntimeError("the depth model stopped"
                           + (f": {tail.splitlines()[-1]}" if tail else
                              f" (exit {p.returncode})"))
    d = np.load(out)
    for f in (fr, out, job):
        try:
            os.remove(f)
        except OSError:
            pass
    return d


# ── from disparity to what is written ───────────────────────────────
def clip_range(disp):
    """The clip's disparity range (lo, hi), outliers left out."""
    import numpy as np
    lo, hi = np.percentile(np.asarray(disp, np.float32), [LOW_PCT, HIGH_PCT])
    return float(lo), float(hi)


def to_unit(d, lo, hi):
    """Disparity to 0..1, near = 1; the clip's lo..hi. Below lo (the
    sky, the very far) stays below 0 -- convert() decides."""
    import numpy as np
    if hi - lo < 1e-9:
        return np.zeros_like(d, np.float32)
    return ((np.asarray(d, np.float32) - lo) / (hi - lo)).astype(np.float32)


def convert(u, opts):
    """0..1 (near = 1) to the convention asked for. With Sky = far the
    values are kept between Near and Far; without, what lies beyond
    the clip's far end is infinitely far (normalised 0, 1/Z 0,
    Distance FAR_AWAY)."""
    import numpy as np
    c = opts["convention"]
    u = np.minimum(u, 1.0)
    if opts.get("sky_far", True):
        u = np.maximum(u, 0.0)
    if c == "norm":
        return np.maximum(u, 0.0)
    if c == "norm_inv":
        return 1.0 - np.maximum(u, 0.0)
    near, far = float(opts["near"]), float(opts["far"])
    inv = 1.0 / far + u * (1.0 / near - 1.0 / far)
    inv = np.maximum(inv, 0.0)
    if c == "inv_z":
        return inv.astype(np.float32)
    return np.where(inv > 1.0 / FAR_AWAY, 1.0 / np.maximum(inv, 1e-12),
                    FAR_AWAY).astype(np.float32)


def to_display(z, meta):
    """A Z channel (as written, per its sidecar) back to 0..1, near = 1,
    for the viewer."""
    import numpy as np
    c = (meta or {}).get("convention", "norm")
    z = np.asarray(z, np.float32)
    if c == "norm":
        return np.clip(z, 0, 1)
    if c == "norm_inv":
        return np.clip(1.0 - z, 0, 1)
    near, far = float(meta.get("near", 1.0)), float(meta.get("far", 100.0))
    inv = z if c == "inv_z" else 1.0 / np.maximum(z, 1e-12)
    return np.clip((inv - 1.0 / far) / (1.0 / near - 1.0 / far), 0, 1)


def depth_picture(z, meta, show="grey"):
    """What depth.R/G/B hold: the Z channel as a picture, 0..1 float
    (H, W, 3) -- grey (near white) or a heat map (near red), scaled by
    the convention in `meta`."""
    import numpy as np
    u = np.clip(to_display(z, meta), 0, 1).astype(np.float32)
    if show == "heat":
        import cv2
        g = (u * 255).astype(np.uint8)
        heat = cv2.cvtColor(cv2.applyColorMap(g, cv2.COLORMAP_TURBO),
                            cv2.COLOR_BGR2RGB)
        return heat.astype(np.float32) / 255.0
    return np.repeat(u[..., None], 3, axis=2)


def guided(guide, src, radius, eps=1e-3):
    """He et al.'s guided filter: `src` smoothed so that its edges fall
    where the guide's do (both (H, W) float32, guide 0..1)."""
    import cv2
    import numpy as np
    r = (2 * int(radius) + 1,) * 2

    def box(x):
        return cv2.boxFilter(x, cv2.CV_32F, r, borderType=cv2.BORDER_REFLECT)
    I = np.asarray(guide, np.float32)
    p = np.asarray(src, np.float32)
    mI, mp = box(I), box(p)
    a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps)
    b = mp - a * mI
    return (box(a) * I + box(b)).astype(np.float32)


def guide_from(rgb):
    """The plate's brightness, roughly as seen (0..1), as a guide."""
    import numpy as np
    a = np.nan_to_num(np.asarray(rgb, np.float32)[:, :, :3])
    y = a[:, :, 0] * 0.2126 + a[:, :, 1] * 0.7152 + a[:, :, 2] * 0.0722
    return np.clip(np.maximum(y, 0.0) ** (1 / 2.2), 0.0, 1.0)


def edge_radius(full_w, model_w):
    """How far the guided filter looks: a few model pixels, in plate
    pixels."""
    return max(2, int(round(2.0 * full_w / max(1, model_w))))


# ── EXR in and out ──────────────────────────────────────────────────
def read_exr(path):
    """(header, {channel: raw bytes}) of an EXR, every channel."""
    import OpenEXR
    f = OpenEXR.InputFile(path)
    try:
        h = f.header()
        names = list(h["channels"].keys())
        return h, dict(zip(names, f.channels(names)))
    finally:
        f.close()


def exr_rgb(header, chans):
    """The RGB of read_exr() as float32 (H, W, 3)."""
    import numpy as np
    import Imath
    dw = header["dataWindow"]
    w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    out = []
    for c in ("R", "G", "B"):
        if c not in chans:
            c = next(iter(chans))
        pt = header["channels"][c].type
        dt = {Imath.PixelType.HALF: np.float16,
              Imath.PixelType.FLOAT: np.float32,
              Imath.PixelType.UINT: np.uint32}[pt.v]
        out.append(np.frombuffer(chans[c], dt).reshape(h, w)
                   .astype(np.float32))
    return np.stack(out, -1)


def add_z(src_path, dst_path, z, header=None, chans=None):
    """`src_path` copied to `dst_path` with Z (float32) added: every
    channel it had, and its header, untouched. A Z it already had is
    replaced."""
    import numpy as np
    if header is None:
        header, chans = read_exr(src_path)
    dw = header["dataWindow"]
    w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    z = np.ascontiguousarray(z, np.float32)
    if z.shape != (h, w):
        raise ValueError(f"Z is {z.shape[1]}×{z.shape[0]}, the frame "
                         f"{w}×{h}")
    add_channels(dst_path, header, chans, {"Z": (z, "float")})


def add_channels(dst_path, header, chans, extra):
    """An EXR written from read_exr()'s (header, chans) -- every
    channel and the header as they were -- plus `extra`:
    {name: ((H, W) array, "half" | "float")}. A channel of the same
    name is replaced."""
    import numpy as np
    import Imath
    import OpenEXR
    hdr = dict(header)
    ch = dict(header["channels"])
    data = dict(chans)
    for name, (arr, kind) in extra.items():
        full = kind == "float"
        ch[name] = Imath.Channel(Imath.PixelType(
            Imath.PixelType.FLOAT if full else Imath.PixelType.HALF))
        data[name] = np.ascontiguousarray(np.asarray(arr, np.float32).astype(
            np.float32 if full else np.float16)).tobytes()
    hdr["channels"] = ch
    f = OpenEXR.OutputFile(dst_path, hdr)
    try:
        f.writePixels(data)
    finally:
        f.close()


def write_depth_only(path, shown, z, aspect=None):
    """A depth picture: R, G, B = `shown` (half; (H, W) grey or
    (H, W, 3)), Z = `z` (float)."""
    import numpy as np
    import OpenEXR
    import Imath
    d = np.ascontiguousarray(shown, np.float32)
    if d.ndim == 2:
        d = np.repeat(d[..., None], 3, axis=2)
    h, w = d.shape[:2]
    hdr = OpenEXR.Header(w, h)
    half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
    full = Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
    hdr["channels"] = {"R": half, "G": half, "B": half, "Z": full}
    if aspect:
        hdr["pixelAspectRatio"] = float(aspect)
    hdr["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    f = OpenEXR.OutputFile(path, hdr)
    try:
        f.writePixels({c: np.ascontiguousarray(d[:, :, k]).astype(
            np.float16).tobytes() for k, c in enumerate("RGB")}
                      | {"Z": np.ascontiguousarray(z, np.float32).tobytes()})
    finally:
        f.close()


def write_frame(path, depth, aspect=None):
    """The first version's depth picture: R = G = B = Z = depth."""
    write_depth_only(path, depth, depth, aspect)


def read_z(path):
    """The Z channel of an EXR, float32 (H, W), or None."""
    import numpy as np
    import Imath
    import OpenEXR
    try:
        f = OpenEXR.InputFile(path)
        h = f.header()
        if "Z" not in h["channels"]:
            return None
        dw = h["dataWindow"]
        w, hh = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        pt = Imath.PixelType(Imath.PixelType.FLOAT)
        return np.frombuffer(f.channel("Z", pt), np.float32).reshape(hh, w)
    except Exception:
        return None


def sidecar(folder):
    """What _adw_depth.json beside a folder's frames says ({} if none)."""
    try:
        with open(os.path.join(folder, SIDECAR)) as fh:
            return json.load(fh)
    except Exception:
        return {}


def normalise(depths, look):
    """The first version's whole-clip 0..1 (kept for its callers)."""
    import numpy as np
    d = np.asarray(depths, np.float32)
    if look == "raw":
        return d
    lo, hi = clip_range(d)
    u = np.clip(to_unit(d, lo, hi), 0.0, 1.0)
    return 1.0 - u if look == "near_black" else u


def run(app, src, out_dir, opts=None, log=print, frame_files=None,
        root=None, weights=True, progress=None, cancel=None):
    """The depth of every frame in `src`, into `out_dir`. Returns
    out_dir. `progress(fraction, text)`; `cancel()` True stops it."""
    import cv2
    opts = dict(DEFAULTS, **(opts or {}))
    if frame_files is None:
        from node_graph import frame_files
    names = frame_files(src)
    if not names:
        raise RuntimeError(f"no frames in {src}")

    def tell(f, text):
        if progress:
            progress(f, text)
    if weights:
        tell(None, "Z Depth: checking the model…")
        ensure(log, root)
    log(f"  reading {len(names)} frame(s)")
    tell(0.0, "Z Depth: reading frames")
    pics, (fw, fh) = read_pictures(app, src, names, log=log)
    mw = pics.shape[2]
    work = os.path.join(out_dir, ".work")
    try:
        disp = estimate_in_worker(
            pics, opts["size"], opts["temporal"], work, log,
            progress=lambda i, n: tell(0.05 + 0.75 * i / max(1, n),
                                       f"Z Depth: estimating ({i}/{n})"),
            cancel=cancel, root=root, weights=weights)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    del pics
    each = opts["temporal"] == "off"
    lo, hi = clip_range(disp)
    exr_in = any(f.lower().endswith(".exr") for f in names)
    mode = "add_z" if opts.get("layer", opts.get("output") == "add_z") \
        else "depth_only"
    if not exr_in:
        log("  the frames are not EXR — writing depth pictures")
        mode = "depth_only"
    aspect = _aspect(os.path.join(src, names[0])) if exr_in else None
    log(f"  writing {len(names)} frame(s): "
        + dict(CONVENTIONS)[opts["convention"]]
        + ("; edges refined on the plate" if opts["edge"] else ""))
    os.makedirs(out_dir, exist_ok=True)
    for i, f in enumerate(names):
        if cancel and cancel():
            raise RuntimeError("Z Depth stopped by you")
        d = disp[i]
        a, b = clip_range(d) if each else (lo, hi)
        hdr = chans = rgb = None
        exr_f = f.lower().endswith(".exr")
        if exr_f:
            # the source frame, every channel of it: the output is the
            # source plus the depth (RGB replaced by it with the layer
            # off) -- a node adds to the stream, it never strips it
            hdr, chans = read_exr(os.path.join(src, f))
            rgb = exr_rgb(hdr, chans)
            fh, fw = rgb.shape[:2]
        u = to_unit(d, a, b)
        if u.shape != (fh, fw):
            u = cv2.resize(u, (fw, fh), interpolation=cv2.INTER_LINEAR)
        if opts["edge"]:
            g = guide_from(rgb) if rgb is not None else cv2.resize(
                u, (fw, fh))
            u = guided(g, u, edge_radius(fw, mw))
        z = convert(u, opts)
        out = os.path.join(out_dir, os.path.splitext(f)[0] + ".exr")
        pic = depth_picture(z, opts, opts["show"])
        if exr_f:
            extra = {"Z": (z, "float")}
            if mode == "add_z":
                # the frame as it was + Z, and depth.R/G/B grey or heat
                for k, c in enumerate("RGB"):
                    extra[f"{DEPTH_LAYER}.{c}"] = (pic[:, :, k], "half")
            else:
                # the depth picture in R, G, B; everything else kept
                for k, c in enumerate("RGB"):
                    extra[c] = (pic[:, :, k], "half")
            add_channels(out, hdr, chans, extra)
        else:
            write_depth_only(out, pic, z, aspect)
        if i % 10 == 0 or i == len(names) - 1:
            tell(0.8 + 0.2 * (i + 1) / len(names),
                 f"Z Depth: writing ({i + 1}/{len(names)})")
    try:
        if mode == "add_z":
            # the picture is the picture it was: its colour note too
            for note in os.listdir(src):
                if note.startswith("_adw_") and note.endswith(".json"):
                    shutil.copy2(os.path.join(src, note),
                                 os.path.join(out_dir, note))
        else:                   # data, not colour: nothing converts it
            from node_graph import WORKING_CS
            app._adw_write_colorspace(out_dir, *app._cs_sidecar(WORKING_CS))
    except Exception:
        pass
    meta = {"model": MODEL_NAME, "licence": LICENCE, "channel": "Z",
            "output": mode, "convention": opts["convention"],
            "units": ("scene units" if opts["convention"] == "distance" else
                      "1 / scene units" if opts["convention"] == "inv_z" else
                      "relative, 0..1"),
            "show": opts["show"], "layer": DEPTH_LAYER if mode == "add_z"
            else None, "near": opts["near"], "far": opts["far"],
            "sky_far": bool(opts["sky_far"]), "size": int(opts["size"]),
            "temporal": opts["temporal"], "edge_refine": bool(opts["edge"]),
            "note": "relative depth from the picture, not measured"}
    with open(os.path.join(out_dir, SIDECAR), "w") as fh:
        json.dump(meta, fh, indent=1)
    log(f"  {len(names)} frame(s) with Z → {out_dir}")
    tell(1.0, "Z Depth: done")
    return out_dir


def read_pictures(app, folder, names, max_side=MAX_SIDE, log=None):
    """The frames as the model wants them: 8-bit RGB as they look on
    screen (their colour space read from the folder's note, through
    the app's display transform), at most max_side wide or high.
    Returns (N, h, w, 3) uint8 and the frames' full (w, h)."""
    import cv2
    import numpy as np
    try:
        key = app._resolve_input_colour(app.CS_AUTO, folder, names)[0]
    except Exception:
        key = "linear"
    out, full = [], None
    for i, f in enumerate(names):
        a = np.asarray(app._ups_raw_float(os.path.join(folder, f)),
                       np.float32)[:, :, :3]
        if full is None:
            full = (a.shape[1], a.shape[0])
        lin = app._cs_to_lin709(np.nan_to_num(a), key)
        pic = np.ascontiguousarray(app._organic_linear_to_display(lin))
        h, w = pic.shape[:2]
        s = min(1.0, float(max_side) / max(h, w))
        if s < 1.0:
            pic = cv2.resize(pic, (max(14, int(w * s)), max(14, int(h * s))),
                             interpolation=cv2.INTER_AREA)
        if out and pic.shape != out[0].shape:
            pic = cv2.resize(pic, (out[0].shape[1], out[0].shape[0]),
                             interpolation=cv2.INTER_AREA)
        out.append(pic)
        if log and (i + 1) % 50 == 0:
            log(f"  read {i + 1} of {len(names)} frame(s)")
    return np.stack(out, 0), full




def _aspect(path):
    try:
        import OpenEXR
        return float(OpenEXR.InputFile(path).header().get(
            "pixelAspectRatio", 1.0)) or None
    except Exception:
        return None




if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    _worker(sys.argv[2])
