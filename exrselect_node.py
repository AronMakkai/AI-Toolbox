"""EXR Select: one layer of the EXR that arrives becomes the picture.

The frames keep everything they hold -- every channel and layer as it
was -- and the chosen layer (Z, N, a matte, lens, tonemap...) is copied
into the main R, G, B. On a branch, with an EXR Merge after it, that
layer comes back into the stream under a name of its own; on the
stream, the nodes after it work on it as the picture.

Nothing to install: it only reads and writes EXR.
"""
import os
import shutil

DEFAULTS = {"layer": ""}
SETUP_ROW, SETUP_NAME = False, "EXR Select"
RGB = "RGB"


def options(n):
    d = dict(DEFAULTS)
    d.update(((n or {}).get("settings") or {}).get("exrselect") or {})
    d["layer"] = str(d.get("layer") or "")
    return d


def status(root=None):
    return True, "Nothing to install."


def ensure(log=print, root=None):
    return None


def layers(path):
    """[(label, [channel names])] of an EXR, as the viewport's Show
    dropdown lists them ("RGB" first)."""
    import compare_view
    return compare_view.layers_of(path)


def pick(found, want):
    """(label, channels) to use: the one asked for; with nothing asked
    for, the first that is not the picture itself. None: not there."""
    table = dict(found)
    if want:
        return (want, table[want]) if want in table else None
    for label, chans in found:
        if label != RGB:
            return label, chans
    return (RGB, table[RGB]) if RGB in table else None


def run(app, src, out_dir, opts=None, log=print, frame_files=None,
        root=None, weights=True, progress=None, cancel=None):
    import numpy as np
    import Imath
    import depth_node as dn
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
    want = opts["layer"]
    said = False
    for i, f in enumerate(names):
        if cancel and cancel():
            raise RuntimeError("stopped")
        p = os.path.join(src, f)
        got = pick(layers(p), want)
        if got is None:
            have = ", ".join(l for l, _c in layers(p)) or "nothing readable"
            raise RuntimeError(f"{f} has no layer “{want}” "
                               f"(it holds: {have})")
        label, chans = got
        if not said:
            log(f"  {label} → the main R, G, B"
                + ("" if want else "  (no layer chosen: the first one "
                                   "that is not the picture)"))
            said = True
        dst = os.path.join(out_dir, f)
        if label == RGB:
            shutil.copy2(p, dst)
        else:
            header, data = dn.read_exr(p)
            dw = header["dataWindow"]
            w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
            use = chans if len(chans) == 3 else [chans[0]] * 3
            extra = {}
            for c, k in zip("RGB", use):
                pt = header["channels"][k].type.v
                dt = {Imath.PixelType.HALF: np.float16,
                      Imath.PixelType.FLOAT: np.float32,
                      Imath.PixelType.UINT: np.uint32}[pt]
                a = np.frombuffer(data[k], dt).reshape(h, w)
                extra[c] = (a.astype(np.float32),
                            "half" if pt == Imath.PixelType.HALF else "float")
            dn.add_channels(dst, header, data, extra)
        if progress:
            progress((i + 1) / len(names),
                     f"EXR Select: frame {i + 1}/{len(names)}")
    try:                      # the colour notes travel with the frames
        for note in os.listdir(src):
            if note.startswith("_adw_") and note.endswith(".json"):
                shutil.copy2(os.path.join(src, note),
                             os.path.join(out_dir, note))
    except Exception:
        pass
    log(f"  {len(names)} frame(s) → {out_dir}")
    return out_dir
