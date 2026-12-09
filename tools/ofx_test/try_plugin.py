"""Try an OpenFX plugin in the app's host, outside the app:

    python tools/ofx_test/try_plugin.py <bundle> [name=value ...]

Describes it, renders one synthetic frame with the given values (the
plugin's defaults otherwise) and prints what changed. Exit 0: it ran.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import ofx_node     # noqa: E402


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    import numpy as np
    import OpenEXR
    import Imath
    bundle = argv[1]
    values = {}
    for kv in argv[2:]:
        k, v = kv.split("=", 1)
        values[k] = [float(x) for x in v.split(",")]
    got = ofx_node.describe(bundle)
    for p in got["plugins"]:
        print(f"{p['id']}  \"{p.get('label')}\"  context {p.get('context')}  "
              f"{len(p['params'])} parameter(s)"
              + (f"  PROBLEMS: {p['problems']}" if p["problems"] else ""))
    p = got["plugins"][0]
    if p["problems"]:
        return 1
    tmp = tempfile.mkdtemp()
    ofx_node.STORE = os.path.join(tmp, "store")
    ofx_node.LIST = os.path.join(ofx_node.STORE, "plugins.json")
    ofx_node._save([dict(q, bundle=got["bundle"]) for q in got["plugins"]])
    src, out = os.path.join(tmp, "in"), os.path.join(tmp, "out")
    os.makedirs(src)
    w, h = 64, 36
    ramp = np.linspace(0.05, 0.9, w, dtype=np.float32)[None, :].repeat(h, 0)
    hdr = OpenEXR.Header(w, h)
    hdr["channels"] = {c: Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
                       for c in "RGB"}
    f = OpenEXR.OutputFile(os.path.join(src, "t.0001.exr"), hdr)
    f.writePixels({"R": ramp.tobytes(), "G": (ramp * 0.8).tobytes(),
                   "B": (ramp * 0.6).tobytes()})
    f.close()
    ofx_node.run(None, src, out, {"id": p["id"], "bundle": got["bundle"],
                                  "label": p.get("label"), "values": values},
                 log=print, frame_files=lambda d: sorted(
                     x for x in os.listdir(d) if x.endswith(".exr")))
    g = OpenEXR.InputFile(os.path.join(out, "t.0001.exr"))
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    res = [float(np.frombuffer(g.channel(c, pt), np.float32).mean())
           for c in "RGB"]
    print("mean in  R G B: %.4f %.4f %.4f" % (ramp.mean(), ramp.mean() * 0.8,
                                              ramp.mean() * 0.6))
    print("mean out R G B: %.4f %.4f %.4f" % tuple(res))
    if not all(np.isfinite(res)):
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
