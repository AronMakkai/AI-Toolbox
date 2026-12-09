"""OpenFX plugins as nodes.

Setup -> "Install OpenFX plugin..." takes a plugin (.ofx.bundle),
asks it what it is (ofx_host.py, in a process of its own -- a plugin is
somebody else's compiled code) and lists it; from then on it is in the
+ Node menu under OpenFX, with a panel made from the parameters the
plugin declares. A run hands the frames to the same host program.

What is kept:  ~/.ai_toolbox/ofx/<name>.ofx.bundle   the plugin (a copy;
                                 one in the system's OFX folder is used
                                 where it is)
               ~/.ai_toolbox/ofx/plugins.json         what each one said
"""
import json
import os
import re
import shutil
import subprocess
import sys

STORE = os.path.join(os.path.expanduser("~"), ".ai_toolbox", "ofx")
LIST = os.path.join(STORE, "plugins.json")
SETUP_ROW, SETUP_NAME = False, "OpenFX"
HOST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ofx_host.py")
DEFAULTS = {"bundle": "", "id": "", "label": "", "values": {}, "layer": False}


def system_dirs():
    """Where plugin installers put OpenFX plugins on this system."""
    if sys.platform == "win32":
        base = os.environ.get("CommonProgramFiles",
                              r"C:\Program Files\Common Files")
        return [os.path.join(base, "OFX", "Plugins")]
    if sys.platform == "darwin":
        return ["/Library/OFX/Plugins"]
    return ["/usr/OFX/Plugins"]


def python():
    """The Python to run the host with: this one, the console build
    on Windows (the app itself runs windowless)."""
    exe = sys.executable or "python"
    if sys.platform == "win32" and os.path.basename(exe).lower() == "pythonw.exe":
        alt = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.exists(alt):
            return alt
    return exe


def options(n):
    d = dict(DEFAULTS)
    d.update(((n or {}).get("settings") or {}).get("ofx") or {})
    d["values"] = dict(d.get("values") or {})
    d["layer"] = bool(d.get("layer"))
    return d


def status(root=None):
    return True, "Nothing to install."


def ensure(log=print, root=None):
    return None


# ── the list ─────────────────────────────────────────────────────────

def installed():
    """[{"bundle", "id", "label", "group", "params", "problems", ...}]"""
    try:
        with open(LIST, encoding="utf-8") as fh:
            got = json.load(fh)
        return [p for p in got if isinstance(p, dict) and p.get("id")]
    except Exception:
        return []


def _save(plugins):
    os.makedirs(STORE, exist_ok=True)
    tmp = LIST + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(plugins, fh, indent=1)
    os.replace(tmp, LIST)


def find(ident, bundle=None):
    hit = None
    for p in installed():
        if p["id"] == ident:
            if bundle and p.get("bundle") == bundle:
                return p
            hit = hit or p
    return hit


def bundle_of(path):
    """The .ofx.bundle a chosen path belongs to (the bundle itself, or
    anything inside it); a bare .ofx file is its own."""
    path = os.path.abspath(os.path.expanduser(path)).rstrip("/\\")
    p = path
    for _k in range(5):
        if p.lower().endswith(".bundle") and os.path.isdir(p):
            return p
        p = os.path.dirname(p)
    return path


def describe(path, timeout=120):
    """Ask the host program what a plugin is. Raises with what the
    plugin (or the loader) said when it cannot be read."""
    r = subprocess.run([python(), HOST, "describe", path],
                       capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    i = r.stdout.rfind("OFXJSON ")
    if i < 0:
        tail = (r.stderr or r.stdout or "").strip().splitlines()
        why = tail[-1] if tail else f"it stopped (exit {r.returncode})"
        if r.returncode < 0 or r.returncode > 128:
            why = "the plugin crashed while loading"
        raise RuntimeError(why)
    return json.loads(r.stdout[i + 8:].splitlines()[0])


def install(path, log=print):
    """Add the plugin(s) of a bundle. Returns what was added."""
    src = bundle_of(path)
    if not os.path.exists(src):
        raise RuntimeError(f"not found: {src}")
    in_system = any(os.path.abspath(src).startswith(os.path.abspath(d) + os.sep)
                    for d in system_dirs())
    if in_system or os.path.abspath(src).startswith(os.path.abspath(STORE)):
        dst = src                      # used where it is
    else:
        os.makedirs(STORE, exist_ok=True)
        name = os.path.basename(src)
        if os.path.isfile(src):        # a bare .ofx: give it a bundle
            import ofx_host
            dst = os.path.join(STORE, os.path.splitext(name)[0] + ".ofx.bundle")
            d = os.path.join(dst, "Contents", ofx_host.arch_dirs()[-1])
            os.makedirs(d, exist_ok=True)
            shutil.copy2(src, os.path.join(d, name))
        else:
            dst = os.path.join(STORE, name)
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst, symlinks=True)
        if sys.platform == "darwin":
            # a downloaded plugin carries the quarantine flag, and macOS
            # will not load an unsigned library that has it
            subprocess.run(["xattr", "-dr", "com.apple.quarantine", dst],
                           capture_output=True)
    try:
        got = describe(dst)
    except Exception:
        if dst != src:
            shutil.rmtree(dst, ignore_errors=True)
        raise
    new = []
    for p in got.get("plugins") or []:
        p["bundle"] = dst
        new.append(p)
    if not new:
        if dst != src:
            shutil.rmtree(dst, ignore_errors=True)
        raise RuntimeError("no image-effect plugin in it")
    keep = [p for p in installed()
            if not (p.get("bundle") == dst
                    or p["id"] in {q["id"] for q in new})]
    _save(keep + new)
    for p in new:
        log(f"  {p.get('label') or p['id']}  ({p['id']})"
            + ("  \u2014 will not run: " + "; ".join(p["problems"])
               if p.get("problems") else ""))
    return new


def remove(bundle):
    keep = [p for p in installed() if p.get("bundle") != bundle]
    _save(keep)
    if os.path.abspath(bundle).startswith(os.path.abspath(STORE) + os.sep):
        shutil.rmtree(bundle, ignore_errors=True)


def layer_name(opts):
    """The EXR layer an "Add as EXR layer" result goes under."""
    base = (opts.get("label") or opts.get("id") or "ofx").split(".")[-1]
    return re.sub(r"[^0-9a-z_]+", "_", base.lower()).strip("_") or "ofx"


def first_number(name):
    m = re.findall(r"(\d+)", os.path.splitext(name)[0])
    return int(m[-1]) if m else 1


def run(app, src, out_dir, opts=None, log=print, frame_files=None,
        root=None, weights=True, progress=None, cancel=None):
    opts = dict(DEFAULTS, **(opts or {}))
    if frame_files is None:
        from node_graph import frame_files
    names = frame_files(src)
    if not names:
        raise RuntimeError(f"no frames in {src}")
    if not all(f.lower().endswith(".exr") for f in names):
        raise RuntimeError("the frames are not EXR \u2014 put a MOV \u2192 "
                           "EXR node before it")
    if not opts["id"]:
        raise RuntimeError("no plugin chosen \u2014 pick one in the node's "
                           "settings")
    info = find(opts["id"], opts.get("bundle"))
    bundle = (info or {}).get("bundle") or opts.get("bundle")
    if not bundle or not os.path.exists(bundle):
        raise RuntimeError(
            f"the OpenFX plugin \u201c{opts.get('label') or opts['id']}\u201d "
            "is not installed on this machine \u2014 Setup \u2192 Install "
            "OpenFX plugin\u2026")
    if info and info.get("problems"):
        raise RuntimeError("this plugin cannot run here: "
                           + "; ".join(info["problems"]))
    os.makedirs(out_dir, exist_ok=True)
    job = {"plugin": bundle, "id": opts["id"], "src": src, "out": out_dir,
           "frames": names, "all": names, "first": first_number(names[0]),
           "values": opts["values"],
           "layer": layer_name(opts) if opts["layer"] else ""}
    try:
        job["fps"] = float(app._adw_fps(src)) if hasattr(app, "_adw_fps") \
            else 24.0
    except Exception:
        job["fps"] = 24.0
    jf = os.path.join(out_dir, "_ofx_job.json")
    with open(jf, "w", encoding="utf-8") as fh:
        json.dump(job, fh)
    log(f"  {opts.get('label') or opts['id']}: {len(names)} frame(s)"
        + (f", as layer \u201c{job['layer']}\u201d" if job["layer"] else ""))
    proc = subprocess.Popen([python(), HOST, "render", jf],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    err, done = None, False
    try:
        for line in proc.stdout:
            if cancel and cancel():
                proc.kill()
                raise RuntimeError("stopped")
            line = line.rstrip("\n")
            if line.startswith("P "):
                try:
                    _p, k, n = line.split()
                    if progress:
                        progress(int(k) / max(1, int(n)),
                                 f"OpenFX: frame {k}/{n}")
                except Exception:
                    pass
            elif line.startswith("L "):
                log("  " + line[2:])
            elif line.startswith("E "):
                err = line[2:]
            elif line == "D":
                done = True
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            os.remove(jf)
        except Exception:
            pass
    if err:
        raise RuntimeError(err)
    if not done or proc.returncode != 0:
        tail = (proc.stderr.read() or "").strip().splitlines()
        raise RuntimeError(
            "the plugin crashed (the app is fine; it ran in a process of "
            "its own)" + (f" \u2014 {tail[-1]}" if tail else ""))
    try:                      # the colour notes travel with the frames
        for note in os.listdir(src):
            if note.startswith("_adw_") and note.endswith(".json"):
                shutil.copy2(os.path.join(src, note),
                             os.path.join(out_dir, note))
    except Exception:
        pass
    log(f"  {len(names)} frame(s) \u2192 {out_dir}")
    return out_dir
