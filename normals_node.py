"""Normals: MoGe-2 (ViT-S, normal head), as a node of the graph.

MoGe-2 (Microsoft Research, MIT licence -- code and weights) estimates
a surface normal for every pixel of a picture. The small model (35 M
parameters, ~140 MB) runs on the computer itself: CUDA, Apple Silicon
(MPS) or the CPU. Nothing is sent anywhere.

The model's code and weights are not part of the app. The first run
downloads them into ~/.ai_toolbox/models/moge2_normals:
  * the code, from GitHub, at a fixed commit (CODE_SHA) -- only the
    model and its geometry helpers are kept, with the licence;
  * the weights, model.pt, from Hugging Face (Ruicheng/moge-2-vits-normal);
  * huggingface_hub / scipy / torchvision, with pip, if missing.
MoGe's own `utils3d` dependency is used only for its point-map output,
which this node does not ask for; when it is not installed a stand-in
is put in its place.

MoGe-2 looks at one frame at a time, so a little frame-to-frame
shimmer is possible; "Steady" averages each frame's normals with its
neighbours' (and re-normalises) to calm it.

What the node writes (run): one EXR per frame, named like the frame it
came from, the normal in R, G, B (half float). The model gives camera-
space normals in OpenCV's axes (x right, y down, z away from the
camera); written by default as a renderer's camera-space N pass
(x right, y up, z towards the camera, -1..1).
"""
import contextlib
import os
import shutil
import sys
import threading
import types
import zipfile

import depth_node            # device, _download, read_pictures, _aspect

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

MODEL_DIR = os.path.expanduser("~/.ai_toolbox/models/moge2_normals")
CODE_SHA = "74fbce054ebed49800de42d0ad0e83495065719a"
CODE_URL = ("https://codeload.github.com/microsoft/MoGe/zip/" + CODE_SHA)
WEIGHTS_NAME = "model.pt"
WEIGHTS_URL = ("https://huggingface.co/Ruicheng/moge-2-vits-normal/"
               "resolve/main/model.pt")
WEIGHTS_MB = 140
NEEDS = (("huggingface_hub", "huggingface_hub"), ("scipy", "scipy"),
         ("torchvision", "torchvision"))
# Kept from the code zip: the package root, the model, the geometry
# helpers the v2 model imports, and the licence.
KEEP_DIRS = ("moge/model/",)
KEEP_FILES = ("moge/__init__.py", "moge/utils/__init__.py",
              "moge/utils/geometry_torch.py", "moge/utils/geometry_numpy.py",
              "moge/utils/tools.py", "LICENSE")
LOOKS = (("camera_gl", "Camera space, y up, z to camera (render N)"),
         ("camera_cv", "Camera space, y down, z away (OpenCV)"),
         ("picture", "Normal-map picture (0..1, facing = blue)"))
QUALITY = (("1200", "Fast"), ("2400", "Standard"), ("3600", "Fine"))
STEADY = (("0", "Off"), ("1", "Light (±1 frame)"), ("2", "Strong (±2 frames)"))
DEFAULTS = {"look": "camera_gl", "tokens": "3600", "steady": "1",
            "layer": True}
LAYER = "N"            # "Add as EXR layer": N.R / N.G / N.B
MAX_SIDE = 1280
BATCH = 4

# A random-weight stand-in's shape (the tests'). The real model's
# shape comes from its checkpoint.
_STAND_IN = {
    "encoder": {"backbone": "dinov2_vits14", "intermediate_layers": 4,
                "dim_out": 384},
    "neck": {"dim_in": [386, 2, 2, 2, 2], "dim_out": None,
             "dim_res_blocks": [384, 128, 64, 32, 16],
             "num_res_blocks": [0, 1, 1, 1, 0],
             "res_block_in_norm": "none", "res_block_hidden_norm": "none",
             "resamplers": ["conv_transpose", "conv_transpose",
                            "conv_transpose", "bilinear"]},
    "normal_head": {"dim_in": [384, 128, 64, 32, 16],
                    "dim_out": [None, None, None, None, 3],
                    "dim_res_blocks": [384, 128, 64, 32, 16],
                    "num_res_blocks": [0, 1, 1, 1, 0],
                    "res_block_in_norm": "none",
                    "res_block_hidden_norm": "none",
                    "resamplers": ["conv_transpose", "conv_transpose",
                                   "conv_transpose", "bilinear"]},
    "remap_output": "exp", "num_tokens_range": [1200, 3600]}

_model = {"dev": None, "net": None}
_lock = threading.Lock()


def options(n):
    d = dict(DEFAULTS)
    d.update(((n or {}).get("settings") or {}).get("normals") or {})
    d["layer"] = bool(d["layer"])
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
    todo = []
    if not os.path.isfile(os.path.join(code_dir(root), "moge", "model",
                                       "v2.py")):
        todo.append("the model's code (GitHub, < 1 MB)")
    if not os.path.isfile(weights_path(root)):
        todo.append(f"the weights ({WEIGHTS_MB} MB, Hugging Face)")
    pk = missing_packages()
    if pk:
        todo.append("the Python packages " + ", ".join(pk))
    if not todo:
        return True, ("Installed — runs on this computer ("
                      + depth_node.device() + ").")
    return False, "The first run downloads " + " and ".join(todo) + "."


def ensure(log=print, root=None):
    root = root or MODEL_DIR
    cd = code_dir(root)
    if not os.path.isfile(os.path.join(cd, "moge", "model", "v2.py")):
        log("Normals: downloading MoGe-2's code…")
        z = os.path.join(root, "code.zip")
        depth_node._download(CODE_URL, z, log, "code")
        tmp = cd + ".new"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                rel = m.split("/", 1)[1] if "/" in m else ""
                keep = rel in KEEP_FILES or any(rel.startswith(d)
                                                for d in KEEP_DIRS)
                if not keep or m.endswith("/") or ".." in rel:
                    continue
                out = os.path.join(tmp, *rel.split("/"))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with zf.open(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        shutil.rmtree(cd, ignore_errors=True)
        os.replace(tmp, cd)
        os.remove(z)
    if not os.path.isfile(weights_path(root)):
        log(f"Normals: downloading MoGe-2 small ({WEIGHTS_MB} MB)…")
        depth_node._download(WEIGHTS_URL, weights_path(root), log, "weights")
    pk = missing_packages()
    if pk:
        import subprocess
        log("Normals: installing " + ", ".join(pk) + "…")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q"]
                           + pk, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("pip could not install " + ", ".join(pk)
                               + ": " + (r.stderr or r.stdout)[-300:])


def _utils3d_stand_in():
    """`utils3d` for an import that never calls it: any use says so."""
    def missing(*_a, **_k):
        raise RuntimeError("utils3d is not installed (MoGe point maps "
                           "need it; normals do not)")

    class _Any(types.ModuleType):
        def __getattr__(self, name):
            return missing
    m = types.ModuleType("utils3d")
    m.np, m.pt, m.__stand_in__ = _Any("utils3d.np"), _Any("utils3d.pt"), True
    return m


def _import(root=None):
    import importlib.util
    cd = code_dir(root)
    stood_in = False
    if importlib.util.find_spec("utils3d_moge") is None \
            and importlib.util.find_spec("utils3d") is None:
        sys.modules["utils3d"] = _utils3d_stand_in()
        stood_in = True
    sys.path.insert(0, cd)
    try:
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            from moge.model.v2 import MoGeModel
    finally:
        sys.path.remove(cd)
        if stood_in:
            sys.modules.pop("utils3d", None)
    return MoGeModel


def load(log=print, root=None, dev=None, weights=True):
    import torch
    dev = dev or depth_node.device()
    with _lock:
        if _model["net"] is not None and _model["dev"] == dev:
            return _model["net"]
        cls = _import(root)
        if weights:
            ck = torch.load(weights_path(root), map_location="cpu",
                            weights_only=True)
            net = cls(**ck["model_config"])
            net.load_state_dict(ck["model"], strict=False)
            if not hasattr(net, "normal_head"):
                raise RuntimeError("these weights have no normal head")
        else:
            net = cls(**_STAND_IN)
        net = net.to(dev).eval()
        _model.update(dev=dev, net=net)
        log(f"Normals: model loaded on {dev}")
        return net


def estimate(net, pics, tokens, dev):
    """Unit normals (N, h, w, 3) float32, OpenCV camera axes, for
    pictures (N, h, w, 3) uint8. Full precision off CUDA."""
    import numpy as np
    import torch
    import warnings
    out = []
    use_half = dev == "cuda"
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(0, len(pics), BATCH):
            x = torch.from_numpy(np.ascontiguousarray(pics[i:i + BATCH]))
            x = x.to(dev).permute(0, 3, 1, 2).float() / 255.0
            ctx = (torch.autocast("cuda", dtype=torch.float16) if use_half
                   else contextlib.nullcontext())
            with ctx:
                o = net.forward(x, num_tokens=int(tokens))
            out.append(o["normal"].float().cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)


def steady(normals, radius):
    """Each frame's normals averaged with its neighbours' (weights
    falling off with distance), then made unit length again."""
    import numpy as np
    r = int(radius)
    if r <= 0 or len(normals) < 2:
        return normals
    n = len(normals)
    out = np.empty_like(normals)
    for i in range(n):
        acc = np.zeros_like(normals[0])
        for k in range(-r, r + 1):
            j = min(max(i + k, 0), n - 1)
            acc += normals[j] * float(r + 1 - abs(k))
        ln = np.linalg.norm(acc, axis=-1, keepdims=True)
        out[i] = acc / np.maximum(ln, 1e-6)
    return out


def convert(nrm, look):
    """OpenCV camera normals to what is written."""
    import numpy as np
    if look == "camera_cv":
        return nrm
    gl = nrm * np.array([1.0, -1.0, -1.0], np.float32)
    if look == "picture":
        return gl * 0.5 + 0.5
    return gl


def write_frame(path, rgb, aspect=None):
    import numpy as np
    import OpenEXR
    import Imath
    a = np.ascontiguousarray(rgb, np.float32)
    h, w = a.shape[:2]
    hdr = OpenEXR.Header(w, h)
    half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
    hdr["channels"] = {"R": half, "G": half, "B": half}
    if aspect:
        hdr["pixelAspectRatio"] = float(aspect)
    hdr["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    f = OpenEXR.OutputFile(path, hdr)
    try:
        f.writePixels({c: np.ascontiguousarray(a[:, :, i]).astype(
            np.float16).tobytes() for i, c in enumerate("RGB")})
    finally:
        f.close()


def run(app, src, out_dir, opts=None, log=print, frame_files=None,
        root=None, weights=True):
    """The normals of every frame in `src` into `out_dir`."""
    import cv2
    import numpy as np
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
    pics, (fw, fh) = depth_node.read_pictures(app, src, names,
                                              max_side=MAX_SIDE, log=log)
    dev = _model["dev"]
    log(f"  estimating normals on {dev} ({len(names)} frame(s), "
        f"{pics.shape[2]}×{pics.shape[1]}, {opts['tokens']} tokens)")
    try:
        nrm = estimate(net, pics, opts["tokens"], dev)
    except Exception as ex:
        if dev == "cpu":
            raise
        log(f"  {dev} failed ({str(ex)[:120]}) — on the CPU instead")
        with _lock:
            _model.update(dev=None, net=None)
        net = load(log, root, dev="cpu", weights=weights)
        nrm = estimate(net, pics, opts["tokens"], "cpu")
    del pics
    nrm = steady(nrm, opts["steady"])
    os.makedirs(out_dir, exist_ok=True)
    exr_in = any(f.lower().endswith(".exr") for f in names)
    layer = bool(opts.get("layer", True))
    if not exr_in:
        log("  the frames are not EXR \u2014 writing normal pictures")
        layer = False
    aspect = depth_node._aspect(os.path.join(src, names[0])) \
        if exr_in else None
    for i, f in enumerate(names):
        exr_f = f.lower().endswith(".exr")
        if exr_f:
            # the source frame, every channel of it, is kept: the node
            # adds the normals (as a layer, or in place of R, G, B)
            hdr, chans = depth_node.read_exr(os.path.join(src, f))
            dw = hdr["dataWindow"]
            fw, fh = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        a = nrm[i]
        if a.shape[:2] != (fh, fw):
            a = cv2.resize(a, (fw, fh), interpolation=cv2.INTER_LINEAR)
            a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True),
                               1e-6)
        out = os.path.join(out_dir, os.path.splitext(f)[0] + ".exr")
        c = convert(a, opts["look"])
        if exr_f:
            names_ = ([f"{LAYER}.{ch}" for ch in "RGB"] if layer
                      else list("RGB"))
            depth_node.add_channels(out, hdr, chans, {
                nm: (c[:, :, k], "half") for k, nm in enumerate(names_)})
        else:
            write_frame(out, c, aspect)
    try:
        if layer:             # the picture is the picture it was
            for note in os.listdir(src):
                if note.startswith("_adw_") and note.endswith(".json"):
                    shutil.copy2(os.path.join(src, note),
                                 os.path.join(out_dir, note))
        else:                 # data, not colour: nothing converts it
            from node_graph import WORKING_CS
            app._adw_write_colorspace(out_dir, *app._cs_sidecar(WORKING_CS))
        import json
        with open(os.path.join(out_dir, "_adw_normals.json"), "w") as fh:
            json.dump({"model": "MoGe-2 small", "licence": "MIT",
                       "layer": LAYER if layer else None,
                       "look": opts["look"]}, fh, indent=1)
    except Exception:
        pass
    log(f"  {len(names)} normal frame(s) → {out_dir}")
    return out_dir
