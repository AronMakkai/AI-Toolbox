"""Z Depth: Video Depth Anything - Small, as a node of the graph.

Video Depth Anything (ByteDance, Apache-2.0) estimates a depth map for
every frame of a clip, consistent from frame to frame. The Small model
(ViT-S, 116 MB) runs on the computer itself: CUDA, Apple Silicon (MPS)
or the CPU. Nothing is sent anywhere.

The model's code and weights are not part of the app. The first run
downloads them into ~/.ai_toolbox/models/video_depth_anything:
  * the code, from GitHub, at a fixed commit (CODE_SHA) -- only the
    model package, its one helper file and the licence are kept;
  * the weights, video_depth_anything_vits.pth, from Hugging Face;
  * einops / easydict / tqdm / torchvision, with pip, if missing.

What the node writes (run): one EXR per frame, named like the frame it
came from, with the depth in R, G and B (a grey picture the rest of
the graph can show, branch and merge as a layer) and again in Z, as
32-bit float. The model gives relative disparity -- near is large --
with no unit; it is normalised over the whole clip (not frame by
frame, which would flicker) to 0..1, near white or near black.
"""
import contextlib
import os
import shutil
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

# How the depth is written.
LOOKS = (("near_white", "Near white, far black"),
         ("near_black", "Near black, far white"),
         ("raw", "Raw model values (relative disparity)"))
QUALITY = (("518", "Standard (518 px)"), ("756", "Fine (756 px)"))
DEFAULTS = {"look": "near_white", "size": "518"}
MAX_SIDE = 1280        # frames are read at most this wide for the model
LOW_PCT, HIGH_PCT = 0.5, 99.5   # the clip's range, outliers left out

_model = {"dev": None, "net": None}
_lock = threading.Lock()


def options(n):
    """A node's depth settings, filled in with the defaults."""
    d = dict(DEFAULTS)
    d.update(((n or {}).get("settings") or {}).get("depth") or {})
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


def load(log=print, root=None, dev=None, weights=True):
    """The model on `dev`, loaded once and kept. `weights` False: the
    network with untrained weights (the tests' stand-in)."""
    import torch
    dev = dev or device()
    with _lock:
        if _model["net"] is not None and _model["dev"] == dev:
            return _model["net"]
        cls = _import(root)
        net = cls(**CONFIG)
        if weights:
            sd = torch.load(weights_path(root), map_location="cpu")
            net.load_state_dict(sd, strict=True)
        net = net.to(dev).eval()
        _model.update(dev=dev, net=net)
        log(f"Z Depth: model loaded on {dev}")
        return net


def estimate(net, frames, size=518, dev=None):
    """Relative disparity, (N, H, W) float32, for frames (N, H, W, 3)
    uint8 RGB. Half precision only on CUDA; elsewhere full precision,
    with torch.autocast kept out of the way (MPS / CPU builds differ in
    what autocast they accept)."""
    import torch
    dev = dev or _model["dev"] or device()
    fp32 = dev != "cuda"
    plain = torch.autocast
    if fp32:
        torch.autocast = lambda *a, **k: contextlib.nullcontext()
    try:
        with contextlib.redirect_stderr(open(os.devnull, "w")):
            depths, _fps = net.infer_video_depth(
                frames, 24, input_size=int(size), device=dev, fp32=fp32)
    finally:
        torch.autocast = plain
    return depths.astype("float32")


def normalise(depths, look):
    """The clip's depth as written: 0..1 over the whole clip (its
    LOW_PCT..HIGH_PCT range, so a few stray pixels do not squash the
    rest), near white or near black; or the model's values as they are."""
    import numpy as np
    d = np.asarray(depths, np.float32)
    if look == "raw":
        return d
    lo, hi = np.percentile(d, [LOW_PCT, HIGH_PCT])
    if hi - lo < 1e-6:
        out = np.zeros_like(d)
    else:
        out = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    return 1.0 - out if look == "near_black" else out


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


def write_frame(path, depth, aspect=None):
    """One depth EXR: R = G = B = depth (half float), Z = depth (float)."""
    import numpy as np
    import OpenEXR
    import Imath
    d = np.ascontiguousarray(depth, np.float32)
    h, w = d.shape
    hdr = OpenEXR.Header(w, h)
    half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
    full = Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
    hdr["channels"] = {"R": half, "G": half, "B": half, "Z": full}
    if aspect:
        hdr["pixelAspectRatio"] = float(aspect)
    hdr["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    h16 = d.astype(np.float16).tobytes()
    f = OpenEXR.OutputFile(path, hdr)
    try:
        f.writePixels({"R": h16, "G": h16, "B": h16, "Z": d.tobytes()})
    finally:
        f.close()


def _aspect(path):
    try:
        import OpenEXR
        return float(OpenEXR.InputFile(path).header().get(
            "pixelAspectRatio", 1.0)) or None
    except Exception:
        return None


def run(app, src, out_dir, opts=None, log=print, frame_files=None,
        root=None, weights=True):
    """The depth of every frame in `src` into `out_dir`. Returns
    out_dir."""
    import cv2
    opts = dict(DEFAULTS, **(opts or {}))
    if frame_files is None:
        from node_graph import frame_files
    names = frame_files(src)
    if not names:
        raise RuntimeError(f"no frames in {src}")
    if weights:
        ensure(log, root)
    net = load(log, root, weights=weights)
    log(f"  reading {len(names)} frame(s)")
    pics, (fw, fh) = read_pictures(app, src, names, log=log)
    dev = _model["dev"]
    log(f"  estimating depth on {dev} ({len(names)} frame(s), "
        f"{pics.shape[2]}×{pics.shape[1]} → model "
        f"{opts['size']} px)")
    try:
        depths = estimate(net, pics, opts["size"], dev)
    except Exception as ex:
        if dev == "cpu":
            raise
        log(f"  {dev} failed ({str(ex)[:120]}) — on the CPU instead")
        with _lock:
            _model.update(dev=None, net=None)
        net = load(log, root, dev="cpu", weights=weights)
        depths = estimate(net, pics, opts["size"], "cpu")
    del pics
    depths = normalise(depths, opts["look"])
    os.makedirs(out_dir, exist_ok=True)
    aspect = _aspect(os.path.join(src, names[0])) \
        if names[0].lower().endswith(".exr") else None
    for i, f in enumerate(names):
        d = depths[i]
        if d.shape != (fh, fw):
            d = cv2.resize(d, (fw, fh), interpolation=cv2.INTER_LINEAR)
        write_frame(os.path.join(out_dir, os.path.splitext(f)[0] + ".exr"),
                    d, aspect)
    try:                      # data, not colour: nothing converts it
        from node_graph import WORKING_CS
        app._adw_write_colorspace(out_dir, *app._cs_sidecar(WORKING_CS))
    except Exception:
        pass
    log(f"  {len(names)} depth frame(s) → {out_dir}")
    return out_dir
