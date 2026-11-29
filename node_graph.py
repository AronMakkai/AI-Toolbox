"""Studio Toolbox Nodes — a node graph in place of the tab bar.

Present beside ai_toolbox.py only on the "studio-toolbox-nodes" branch;
ai_toolbox.App._node_graph_install() imports it when it is there.

The idea: instead of ticking modules in a Batch tab, each module is a
node. Nodes are wired left to right into a chain (or a tree: one output
can feed several nodes), each node keeps its OWN copy of its module's
settings -- so the same module can appear twice with different settings
-- and the whole graph is saved as a Studio Toolbox script
(*.stscript, JSON) that pipeline.py runs without the UI.

Wires are coloured by what flows through them:
    red     a movie file (MOV / MP4 / MXF ...)
    yellow  an image sequence (EXR, or PNG / TIFF / DPX frames)
    grey    not known yet (an Input node with nothing chosen)
Only the "MOV -> EXR" node takes a red wire; wiring a movie into any
other node drops a MOV -> EXR node in between automatically.

Two layers, kept apart on purpose:
  * the script functions at the top (new_script, kind_of, order,
    run_script ...) work on a plain dict and an App, with no widgets,
    so the CLI and the tests use exactly what the window uses;
  * NodeGraphUI draws the strip and edits that dict.

Running goes through App._pipeline_launch -- the same accept + Run the
tabs' own buttons use -- so a node renders exactly what its tab would.
"""
import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox

SCRIPT_KIND = "studio-toolbox-script"
SCRIPT_EXT = ".stscript"
SCRIPT_DIR = os.path.expanduser("~/.ai_toolbox/scripts")

MOVIE_EXTS = (".mov", ".mp4", ".mxf", ".avi", ".mkv", ".m4v", ".webm")

# type -> (label, App module key or None). The module key is both the
# tab that shows when the node is clicked and what _pipeline_launch runs.
NODE_TYPES = (
    ("input",     "Input",              None),
    ("exr",       "MOV → EXR",     "exr"),
    ("fixframes", "Fix Missing Frames", "fixframes"),
    ("upstudio",  "Upscale Studio",     "upstudio"),
    ("detail",    "Detail Studio",      "detail"),
    ("upscale",   "Expansion Studio",   "upscale"),
    ("organic",   "Lens Studio",        "organic"),
    ("output",    "Output",             None),
)
_LABEL = {t: l for t, l, _m in NODE_TYPES}
_MODULE = {t: m for t, _l, m in NODE_TYPES}

# The Output node: the one place a script's result lands. Every module
# still writes where it always has while the chain runs (their Run
# buttons are what a node presses), then Output moves the last node's
# frames into ONE folder, named for the script's result rather than
# for whichever module happened to be last, and the folders the run
# made on the way are removed -- no ADW/EXPAND_v02 beside
# ADW/Lens_Studio_v01 beside EXR left to pick through.
OUT_NAME = "StudioToolbox"          # folder StudioToolbox_vNN, files StudioToolbox.####.exr
FRAME_EXTS = (".exr", ".png", ".tif", ".tiff", ".dpx", ".jpg", ".jpeg")

# A node can hand its INPUT down the line as an EXR layer of the final
# frames: Lens Studio does by default, so comp has the image from
# before the lens effects beside the result and can dial the amount.
# type -> layer name (a second node of the same type gets a number).
INPUT_LAYER = {"organic": "lens_in", "upscale": "expansion_in",
               "detail": "detail_in", "upstudio": "upscale_in",
               "fixframes": "fix_in"}
INPUT_LAYER_DEFAULT_ON = ("organic",)

COL_MOV = "#D04545"      # red: a movie stream
COL_EXR = "#E0C040"      # yellow: an image-sequence stream
COL_UNK = "#666666"      # grey: nothing chosen yet


# ══ the script: a plain dict ═════════════════════════════════════════

def new_script(name="untitled"):
    return {"kind": SCRIPT_KIND, "version": 1, "name": name,
            "nodes": [], "edges": []}


def add_node(script, ntype, x=40, y=40, **extra):
    if ntype not in _LABEL:
        raise ValueError(f"unknown node type {ntype!r}")
    used = {n["id"] for n in script["nodes"]}
    i = 1
    while f"n{i}" in used:
        i += 1
    node = {"id": f"n{i}", "type": ntype, "x": int(x), "y": int(y)}
    if ntype in INPUT_LAYER_DEFAULT_ON:
        node["keep_input"] = True
    node.update(extra)
    script["nodes"].append(node)
    return node


def node(script, nid):
    for n in script["nodes"]:
        if n["id"] == nid:
            return n
    return None


def source_of(script, nid):
    """The node feeding `nid`, or None (a node has one input)."""
    for a, b in script["edges"]:
        if b == nid:
            return a
    return None


def targets_of(script, nid):
    return [b for a, b in script["edges"] if a == nid]


def remove_node(script, nid):
    script["nodes"] = [n for n in script["nodes"] if n["id"] != nid]
    script["edges"] = [e for e in script["edges"] if nid not in e]


def disconnect(script, a, b):
    script["edges"] = [e for e in script["edges"] if list(e) != [a, b]]


def is_upstream(script, a, b):
    """True when `a` is `b` or feeds it, however far up."""
    seen = set()
    cur = b
    while cur is not None and cur not in seen:
        if cur == a:
            return True
        seen.add(cur)
        cur = source_of(script, cur)
    return False


def path_kind(path):
    """"mov", "exr" (any frame folder) or None for a path on disk."""
    if not path:
        return None
    if os.path.splitext(str(path))[1].lower() in MOVIE_EXTS:
        return "mov"
    return "exr"


def kind_of(script, nid):
    """What comes OUT of a node: "mov", "exr" or None (unknown).
    An Input is whatever was chosen; MOV -> EXR always gives frames;
    every other module gives frames."""
    n = node(script, nid)
    if n is None:
        return None
    if n["type"] == "input":
        return path_kind(n.get("path"))
    return "exr"


def connect(script, a, b):
    """Wire a -> b. Returns the list of node ids inserted on the way
    (a MOV -> EXR when a movie is wired into anything else). Raises
    ValueError for a wire that cannot exist."""
    na, nb = node(script, a), node(script, b)
    if na is None or nb is None or a == b:
        raise ValueError("no such connection")
    if nb["type"] == "input":
        raise ValueError("An Input has no input.")
    if na["type"] == "output":
        raise ValueError("An Output is the end of a chain.")
    if is_upstream(script, b, a):
        raise ValueError("That would make a loop.")
    script["edges"] = [e for e in script["edges"] if e[1] != b]   # one input
    script["edges"].append([a, b])
    return enforce_converters(script)


def enforce_converters(script):
    """Every movie wire that does not end at a MOV -> EXR node gets one
    put in the middle. Returns the ids of the nodes added."""
    added = []
    for a, b in [list(e) for e in script["edges"]]:
        nb = node(script, b)
        if kind_of(script, a) != "mov" or nb is None or nb["type"] == "exr":
            continue
        # The converter takes b's place and b, with everything after
        # it, moves one slot to the right -- the chain stays a line.
        bx, by = nb["x"], nb["y"]
        shift_downstream(script, b, NODE_STEP)
        conv = add_node(script, "exr", bx, by)
        disconnect(script, a, b)
        script["edges"].append([a, conv["id"]])
        script["edges"].append([conv["id"], b])
        added.append(conv["id"])
    return added


NODE_STEP = 190          # one node plus its gap, in pixels


def shift_downstream(script, nid, dx):
    """Move `nid` and every node it feeds `dx` pixels right."""
    seen, todo = set(), [nid]
    while todo:
        cur = todo.pop()
        if cur in seen:
            continue
        seen.add(cur)
        n = node(script, cur)
        if n is not None:
            n["x"] += dx
        todo.extend(targets_of(script, cur))


def order(script):
    """Nodes in the order they run: each after the node that feeds it,
    left-most chains first. Only nodes that hang off an Input are
    included -- an island of unconnected nodes has nothing to work on."""
    out = []
    roots = sorted((n for n in script["nodes"] if n["type"] == "input"),
                   key=lambda n: (n["x"], n["y"]))

    def walk(nid):
        out.append(nid)
        for t in sorted(targets_of(script, nid),
                        key=lambda t: (node(script, t)["x"], node(script, t)["y"])):
            walk(t)
    for r in roots:
        walk(r["id"])
    return out


def root_of(script, nid):
    cur, seen = nid, set()
    while source_of(script, cur) is not None and cur not in seen:
        seen.add(cur)
        cur = source_of(script, cur)
    return cur


def check(script, input_override=None):
    """Problems that stop a run, as a list of sentences (empty = ok)."""
    probs = []
    inputs = [n for n in script["nodes"] if n["type"] == "input"]
    if not inputs:
        probs.append("Add an Input node.")
    if input_override and len(inputs) > 1:
        probs.append("--input needs a script with one Input node; this "
                     f"one has {len(inputs)}.")
    for n in inputs:
        p = input_override or n.get("path")
        if not p:
            probs.append("An Input node has no movie or folder chosen.")
        elif not os.path.exists(p):
            probs.append(f"Input not found: {p}")
    ordered = order(script)
    if inputs and not [i for i in ordered if node(script, i)["type"] != "input"]:
        probs.append("Nothing is connected to the Input.")
    return probs


# ── the Output node ──────────────────────────────────────────────────

def upstream_chain(script, nid):
    """The nodes feeding `nid`, nearest first, back to its Input."""
    out, cur, seen = [], source_of(script, nid), set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        out.append(cur)
        cur = source_of(script, cur)
    return out


def input_layers(script, out_id):
    """[(layer name, node id)] for the nodes up the chain from an
    Output that hand their input down as a layer, in chain order."""
    names, counts = [], {}
    for nid in reversed(upstream_chain(script, out_id)):
        n = node(script, nid)
        if not n.get("keep_input") or n["type"] not in INPUT_LAYER:
            continue
        base = INPUT_LAYER[n["type"]]
        counts[base] = counts.get(base, 0) + 1
        name = base if counts[base] == 1 else \
            base.replace("_in", f"{counts[base]}_in")
        names.append((name, nid))
    return names


def frame_files(folder):
    try:
        return sorted(f for f in os.listdir(folder)
                      if os.path.splitext(f)[1].lower() in FRAME_EXTS)
    except Exception:
        return []


def frame_number(name, index):
    """The frame number in a file name (the digits before the
    extension), else its place in the folder."""
    import re
    m = re.search(r"(\d+)\.[^.]+$", name)
    return int(m.group(1)) if m else index + 1


def default_output_dir(root_input, name=OUT_NAME):
    """<shot>/<name>_vNN beside the chain's input, next free version."""
    p = os.path.abspath(str(root_input))
    shot = os.path.dirname(p.rstrip(os.sep))
    v = 1
    while os.path.exists(os.path.join(shot, f"{name}_v{v:02d}")):
        v += 1
    return os.path.join(shot, f"{name}_v{v:02d}")


def collect_output(app, final_dir, out_dir, name=OUT_NAME, layers=(),
                   move=True, log=None):
    """The last node's frames into `out_dir` as <name>.####.<ext>.
    `layers`: [(layer name, folder)] -- each folder's frames are added
    to the matching final EXR as <layer>.R/G/B, every channel the final
    frame already has kept (App._organic_write_layered). A layer whose
    frames do not line up (count or size) is left out, with a note.
    Whatever else sits in the final folder (the colourspace note, a
    Rec.709 preview movie) comes along. Returns out_dir."""
    import shutil
    say = log or (lambda m: None)
    frames = frame_files(final_dir)
    if not frames:
        raise RuntimeError(f"no frames in {final_dir}")
    os.makedirs(out_dir, exist_ok=True)
    usable = []
    for lname, folder in layers:
        lf = frame_files(folder)
        if os.path.abspath(folder) == os.path.abspath(final_dir):
            continue                  # the node passed its input through
        if len(lf) != len(frames):
            say(f"  layer {lname}: {len(lf)} frame(s) against "
                f"{len(frames)} \u2014 left out")
            continue
        usable.append((lname, folder, lf))
    dropped = set()
    for i, f in enumerate(frames):
        src = os.path.join(final_dir, f)
        ext = os.path.splitext(f)[1].lower()
        dst = os.path.join(out_dir, f"{name}.{frame_number(f, i):04d}{ext}")
        cur = src
        if ext == ".exr":
            for lname, folder, lf in usable:
                if lname in dropped:
                    continue
                try:
                    rgb = app._ff_read_frame(os.path.join(folder, lf[i]))
                    tmp = dst + f".{lname}.tmp"
                    app._organic_write_layered(tmp, cur, rgb, half=True,
                                               layer=lname)
                    if cur != src:
                        os.remove(cur)
                    cur = tmp
                except Exception as ex:
                    dropped.add(lname)
                    say(f"  layer {lname}: {ex} \u2014 left out")
        if cur != src:
            os.replace(cur, dst)
            if move:
                os.remove(src)
        elif move:
            shutil.move(src, dst)
        else:
            shutil.copy2(src, dst)
    for f in os.listdir(final_dir):                 # sidecars, preview movie
        p = os.path.join(final_dir, f)
        if os.path.isfile(p) and f not in frames and not f.startswith("."):
            q = os.path.join(out_dir, f)
            try:
                (shutil.move if move else shutil.copy2)(p, q)
            except Exception:
                pass
    kept = [l for l, _f, _x in usable if l not in dropped]
    say(f"  {len(frames)} frame(s) \u2192 {out_dir}"
        + (f"  (layers: {', '.join(kept)})" if kept else ""))
    return out_dir


def remove_made_folders(folders, keep=(), since=0.0, log=None):
    """Delete the folders a run made on its way to the Output. Only a
    folder born during the run goes (`since`), never one in `keep`
    (inputs, outputs) or one that holds a kept path; an ADW folder left
    empty goes too. Returns the folders removed."""
    import shutil
    gone = []
    keep = [os.path.abspath(k) for k in keep if k]
    for d in dict.fromkeys(os.path.abspath(f) for f in folders if f):
        if not os.path.isdir(d) or d in keep:
            continue
        if any(k == d or k.startswith(d + os.sep) for k in keep):
            continue
        try:
            st = os.stat(d)
            born = getattr(st, "st_birthtime", None) or st.st_mtime
        except Exception:
            continue
        if born < since - 2:
            continue                  # it was there before this run
        try:
            shutil.rmtree(d)
            gone.append(d)
        except Exception as ex:
            if log:
                log(f"  could not remove {d}: {ex}")
            continue
        parent = os.path.dirname(d)
        try:
            if os.path.basename(parent) == "ADW" and not os.listdir(parent):
                os.rmdir(parent)
        except Exception:
            pass
    return gone


def read_script(path):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if not isinstance(d, dict) or d.get("kind") != SCRIPT_KIND:
        raise ValueError("not a Studio Toolbox script")
    d.setdefault("nodes", [])
    d.setdefault("edges", [])
    d["edges"] = [list(e) for e in d["edges"]]
    return d


def write_script(script, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(script, fh, indent=1)
    return path


# ── a node's own settings ────────────────────────────────────────────

def collect_settings(app, module):
    """One module's settings as the tab holds them now -- the same
    {"vars": ..., "state": ...} a Batch preset stores per module."""
    v = {}
    for pre in app._pipeline_prefixes(module):
        v.update(app._project_collect_vars(pre))
    d = {"vars": v}
    st = app._pipeline_state_collect(module)
    if st:
        d["state"] = st
    return d


def apply_settings(app, module, settings):
    if not settings:
        return
    app._project_restore_vars(settings.get("vars") or {})
    app._pipeline_state_apply(module, settings.get("state") or {})


# ══ running a script ═════════════════════════════════════════════════

def run_script(app, script, input_override=None, on_log=None, on_done=None,
               on_node=None, output_override=None):
    """Run every node that hangs off an Input, in order(). Asynchronous,
    on the Tk loop. on_node(node_id, status) with status "running",
    "done", "skipped" or "failed"; on_done(ok, {node_id: output path}).
    Each node's settings are put into its tab before it starts."""
    if app._pipeline_state is not None:
        raise RuntimeError("Something is already running.")
    probs = check(script, input_override)
    if probs:
        raise ValueError(" ".join(probs))
    import time
    st = dict(queue=order(script), outputs={}, on_log=on_log, on_done=on_done,
              on_node=on_node, script=script, override=input_override,
              out_override=output_override, input=None, node=None,
              convert_for=None, started=time.time(), made=[], out_err=None)
    app._slow_notice_heard = True
    app._pipeline_active = True
    app._pipeline_state = st
    for bst in (app.__dict__.get("_batch_d") or {}).values():
        try:
            bst["var"].set(False)        # one shot at a time
        except Exception:
            pass
    app._pipeline_log(f"Script '{script.get('name', '?')}': "
                      f"{len(st['queue'])} node(s)")
    app.after(50, lambda: _next(app))


def _mark(st, nid, status):
    if st.get("on_node"):
        try:
            st["on_node"](nid, status)
        except Exception:
            pass


def _finish(app, ok, err=None):
    st = app._pipeline_state
    if st is None:
        return
    if err:
        app._pipeline_log(f"✖ {err}")
        if st.get("node"):
            _mark(st, st["node"], "failed")
    if ok:
        _tidy(app, st)
    app._pipeline_log("✓ Script done." if ok else "✖ Script stopped.")
    app._pipeline_state = None
    app._pipeline_active = False
    if st.get("on_done"):
        try:
            st["on_done"](ok, dict(st["outputs"]))
        except Exception:
            pass


def _tidy(app, st):
    """After a clean run with an Output node: the folders the modules
    made on the way are removed, unless an Output says to keep them.
    A failed run keeps everything, to be looked at."""
    script = st["script"]
    outs = [n for n in script["nodes"]
            if n["type"] == "output" and n["id"] in st["outputs"]]
    if not outs or any(n.get("keep_intermediates") for n in outs):
        return
    keep = [st["outputs"][n["id"]] for n in script["nodes"]
            if n["type"] in ("input", "output") and n["id"] in st["outputs"]]
    keep += [n.get("path") for n in script["nodes"] if n["type"] == "input"]
    keep.append(st.get("override"))
    keep.append(st.get("root_input"))
    gone = remove_made_folders(st["made"], keep=keep, since=st["started"],
                               log=app._pipeline_log)
    if gone:
        app._pipeline_log(f"  removed {len(gone)} working folder(s)")


def _start_output(app, st, n, cur):
    """The Output node: collect in a thread (it is file copying), with
    the same busy/result pair a module gives the poller."""
    import threading
    script = st["script"]
    nid = n["id"]
    name = (n.get("name") or OUT_NAME).strip() or OUT_NAME
    out_dir = st.get("out_override") or n.get("path") or \
        default_output_dir(st.get("root_input") or cur, name)
    if os.path.isfile(cur):
        raise RuntimeError("a movie arrived \u2014 an Output collects frames; "
                           "put a module before it")
    layers = [(lname, st["outputs"].get(source_of(script, lid)))
              for lname, lid in input_layers(script, nid)]
    layers = [(l, f) for l, f in layers if f and os.path.isdir(f)]
    # Frames another branch still needs, or the user's own Input, are
    # copied; frames only this Output uses are moved.
    src_id = source_of(script, nid)
    mine = [os.path.abspath(p) for p in
            [st.get("root_input"), st.get("override")]
            + [x.get("path") for x in script["nodes"] if x["type"] == "input"]
            if p]
    shared = len(targets_of(script, src_id)) > 1 \
        or node(script, src_id)["type"] == "input" \
        or os.path.abspath(cur) in mine \
        or cur not in st["made"] or bool(n.get("keep_intermediates"))
    box = {"out": None}

    def work():
        try:
            box["out"] = collect_output(app, cur, out_dir, name, layers,
                                        move=not shared,
                                        log=app._pipeline_log)
        except Exception as ex:
            st["out_err"] = str(ex)
    t = threading.Thread(target=work, daemon=True)
    t.start()
    st["busy"] = t.is_alive

    def result():
        if st.get("out_err"):
            raise RuntimeError(st["out_err"])
        return box["out"]
    st["result"] = result


def _next(app):
    st = app._pipeline_state
    if st is None:
        return
    if not st["queue"]:
        return _finish(app, True)
    script = st["script"]
    nid = st["queue"][0]
    n = node(script, nid)
    st["node"] = nid
    label = _LABEL[n["type"]]
    if n["type"] == "input":
        p = os.path.abspath(str(st["override"] or n.get("path")))
        st["outputs"][nid] = p
        st["root_input"] = p
        app._pipeline_log(f"── Input: {p}")
        _mark(st, nid, "done")
        st["queue"].pop(0)
        return app.after(10, lambda: _next(app))
    src = source_of(script, nid)
    cur = st["outputs"].get(src)
    if not cur:
        return _finish(app, False, f"{label}: nothing arrived from the node before it")
    st["input"] = st["outputs"].get(root_of(script, nid)) or cur
    if n["type"] == "output":
        app._pipeline_log(f"\u2500\u2500 Output: {os.path.basename(cur)}")
        _mark(st, nid, "running")
        try:
            _start_output(app, st, n, cur)
        except Exception as ex:
            return _finish(app, False, f"Output: {ex}")
        return app.after(200, lambda: _wait(app))
    module = _MODULE[n["type"]]
    # A movie reaching a node that works on frames is converted first,
    # with the MOV -> EXR tab's settings -- the wire should have had a
    # converter on it, this is the net under it.
    if module != "exr" and os.path.isfile(cur):
        app._pipeline_log(f"── {label}: a movie arrived — "
                          "converting with MOV → EXR first")
        st["convert_for"] = nid
        module = "exr"
    else:
        st["convert_for"] = None
        apply_settings(app, module, n.get("settings"))
        app._pipeline_log(f"── {label}: {os.path.basename(cur)}")
    _mark(st, nid, "running")
    try:
        skip = app._pipeline_launch(module, cur, st)
    except Exception as ex:
        return _finish(app, False, f"{label}: {ex}")
    if skip is not None:
        return _landed(app, skip, skipped=True)
    app.after(400, lambda: _wait(app))


def _wait(app):
    st = app._pipeline_state
    if st is None:
        return
    try:
        if st["busy"]():
            return app.after(400, lambda: _wait(app))
        res = st["result"]()
    except Exception as ex:
        return _finish(app, False, str(ex))
    if res is app._PIPELINE_WAIT_MORE:
        return app.after(400, lambda: _wait(app))
    if not res:
        n = node(st["script"], st["node"])
        return _finish(app, False, f"{_LABEL[n['type']]}: no output was "
                                   "written (see that module's log)")
    _landed(app, res)


def _landed(app, out, skipped=False):
    st = app._pipeline_state
    nid = st["node"]
    app._pipeline_log(f"  → {out}")
    if st.get("convert_for") == nid:
        # That was the implicit conversion; the node itself runs next,
        # on the frames, from the same queue slot.
        st["outputs"][source_of(st["script"], nid)] = out
        if not skipped:
            st["made"].append(out)
        st["convert_for"] = "done:" + nid
        n = node(st["script"], nid)
        module = _MODULE[n["type"]]
        apply_settings(app, module, n.get("settings"))
        app._pipeline_log(f"── {_LABEL[n['type']]}: {os.path.basename(out)}")
        try:
            skip = app._pipeline_launch(module, out, st)
        except Exception as ex:
            return _finish(app, False, f"{_LABEL[n['type']]}: {ex}")
        if skip is not None:
            return _landed(app, skip, skipped=True)
        return app.after(400, lambda: _wait(app))
    st["outputs"][nid] = out
    came_in = st["outputs"].get(source_of(st["script"], nid))
    if not skipped and node(st["script"], nid)["type"] != "output" \
            and (not came_in
                 or os.path.abspath(out) != os.path.abspath(came_in)):
        st["made"].append(out)      # a folder this node wrote, not one it passed on
    _mark(st, nid, "skipped" if skipped else "done")
    st["queue"].pop(0)
    app.after(50, lambda: _next(app))


# ══ the strip ════════════════════════════════════════════════════════

NODE_W, NODE_H, PORT_R = 152, 42, 6
STRIP_H = 150


class NodeGraphUI:
    """The strip that replaces the tab bar: a toolbar row and a wide,
    low canvas of nodes. Clicking a node shows its module underneath,
    with that node's own settings loaded into it."""

    def __init__(self, app):
        import ai_toolbox as at
        self.app = app
        self.at = at
        self.script = new_script()
        self.path = None                 # the .stscript on disk, if any
        self.sel = None                  # selected node id
        self.sel_edge = None             # selected [a, b]
        self.status = {}                 # node id -> run status
        self.log_lines = []
        self._drag = None
        self._loaded_preview = {}        # module -> path previewed
        self._outputs = {}               # node id -> last run's output
        self._build()
        self._default_graph()
        self.redraw()

    # ── widgets ──────────────────────────────────────────────────────
    def _build(self):
        app, at = self.app, self.at
        BG, G, W, BD = at.BG, at.G, at.W, at.BD
        self.frame = tk.Frame(app, bg=BG)
        self.frame.pack(fill="x", after=app.bar)
        app.bar.pack_forget()
        top = tk.Frame(self.frame, bg=BG)
        top.pack(fill="x")

        def link(parent, text, cmd, side="left", fg=G):
            b = tk.Label(parent, text=text, font=at.FSM, bg=BG, fg=fg,
                         cursor="hand2", padx=10, pady=6)
            b.pack(side=side)
            b.bind("<Button-1>", lambda e: cmd(e))
            b.bind("<Enter>", lambda e: b.configure(fg=W))
            b.bind("<Leave>", lambda e: b.configure(fg=fg))
            return b
        link(top, "+ Node ▾", self._add_menu, fg=W)
        self.run_btn = link(top, "▶ Run script", lambda e: self.run(),
                            fg="#66CC66")
        link(top, "Save script", lambda e: self.save())
        link(top, "Save as…", lambda e: self.save(ask=True))
        link(top, "Load script", lambda e: self.load())
        link(top, "New", lambda e: self.new())
        link(top, "Log", lambda e: self.show_log())
        self.name_lbl = tk.Label(top, text="", font=at.FM, bg=BG, fg=G,
                                 padx=10)
        self.name_lbl.pack(side="left")
        # The modules that are not steps in a chain stay one click away.
        for text, key in (("SAM 3", "sam"), ("Paint Studio", "smudge"),
                          ("Setup & Install", "setup")):
            link(top, text, lambda e, k=key: self.show_tool(k), side="right")
        link(top, "Project ▾", self._project_menu, side="right")
        self.cv = tk.Canvas(self.frame, bg="#0D0D0D", height=STRIP_H,
                            highlightthickness=0, bd=0)
        self.cv.pack(fill="x")
        tk.Frame(self.frame, bg=BD, height=1).pack(fill="x")
        self.status_lbl = tk.Label(
            self.frame, font=at.FSM, bg=BG, fg=G, anchor="w", padx=10,
            text="Drag from a node's right dot to the next node's left dot "
                 "to connect.  Click a node to edit its settings below.  "
                 "Right-click for more.")
        self.status_lbl.pack(fill="x")
        tk.Frame(self.frame, bg=BD, height=1).pack(fill="x")
        cv = self.cv
        cv.bind("<Button-1>", self._press)
        cv.bind("<B1-Motion>", self._motion)
        cv.bind("<ButtonRelease-1>", self._release)
        cv.bind("<Double-Button-1>", self._double)
        for ev in ("<Button-3>", "<Button-2>", "<Control-Button-1>"):
            cv.bind(ev, self._context)
        cv.bind("<Delete>", lambda e: self.delete_selected())
        cv.bind("<BackSpace>", lambda e: self.delete_selected())
        cv.bind("<Configure>", lambda e: self.redraw())

    def _default_graph(self):
        s = self.script
        a = add_node(s, "input", 30, 50)
        b = add_node(s, "fixframes", 30 + NODE_STEP, 50)
        c = add_node(s, "upscale", 30 + 2 * NODE_STEP, 50)
        d = add_node(s, "output", 30 + 3 * NODE_STEP, 50)
        connect(s, a["id"], b["id"])
        connect(s, b["id"], c["id"])
        connect(s, c["id"], d["id"])

    # ── drawing ──────────────────────────────────────────────────────
    def _ports(self, n):
        y = n["y"] + NODE_H // 2
        return (n["x"], y), (n["x"] + NODE_W, y)

    def _wire_colour(self, a):
        return {"mov": COL_MOV, "exr": COL_EXR}.get(kind_of(self.script, a),
                                                    COL_UNK)

    def _wire_points(self, x0, y0, x1, y1):
        # Turn inside the gap between two columns of nodes, so a wire
        # to a lower row drops beside its source instead of running
        # behind the next node and seeming to come out of it.
        dx = 18
        return (x0, y0, x0 + dx, y0, x0 + dx, y1, x1 - dx, y1, x1, y1) \
            if abs(y1 - y0) > 4 else (x0, y0, x1, y1)

    def redraw(self):
        cv, at, s = self.cv, self.at, self.script
        cv.delete("all")
        for a, b in s["edges"]:
            na, nb = node(s, a), node(s, b)
            if na is None or nb is None:
                continue
            x0, y0 = self._ports(na)[1]
            x1, y1 = self._ports(nb)[0]
            sel = self.sel_edge == [a, b]
            cv.create_line(*self._wire_points(x0, y0, x1, y1), smooth=True,
                           fill=self._wire_colour(a), width=4 if sel else 2,
                           tags=("edge", f"e:{a}:{b}"))
        for n in s["nodes"]:
            self._draw_node(n)
        name = s.get("name") or "untitled"
        self.name_lbl.configure(
            text=(os.path.basename(self.path) if self.path else name + " (unsaved)"))
        cv.create_text(cv.winfo_width() - 8, STRIP_H - 6, anchor="se",
                       font=at.FSM, fill="#444444",
                       text="red = movie    yellow = image sequence")

    def _draw_node(self, n):
        cv, at = self.cv, self.at
        x, y, nid = n["x"], n["y"], n["id"]
        stt = self.status.get(nid)
        outline = {"running": "#DDAA44", "done": "#4A8A4A",
                   "skipped": "#4A8A4A", "failed": "#C04040"}.get(stt, at.BD)
        if nid == self.sel:
            outline = "#C04040" if stt is None else outline
        fill = {"input": "#16202A", "output": "#1F2A16"}.get(n["type"], "#1E1E1E")
        cv.create_rectangle(x, y, x + NODE_W, y + NODE_H, fill=fill,
                            outline=outline, width=2 if (nid == self.sel or stt) else 1,
                            tags=("node", f"n:{nid}"))
        cv.create_text(x + 10, y + 13, anchor="w", text=_LABEL[n["type"]],
                       font=at.FSM, fill=at.W, tags=("node", f"n:{nid}"))
        if n["type"] == "input":
            p = n.get("path")
            sub = (os.path.basename(str(p).rstrip(os.sep)) if p
                   else "double-click to choose")
        elif n["type"] == "output":
            p = n.get("path")
            sub = {"running": "collecting\u2026", "done": "done",
                   "failed": "failed"}.get(stt) or (
                os.path.basename(str(p).rstrip(os.sep)) if p
                else (n.get("name") or OUT_NAME) + "_v##")
        else:
            sub = {"running": "running…", "done": "done",
                   "skipped": "nothing to do", "failed": "failed"}.get(stt, "")
            if not sub:
                sub = "configured" if n.get("settings") else "click to set up"
            if n.get("keep_input") and n["type"] in INPUT_LAYER:
                sub += "  +layer"
        if len(sub) > 22:
            sub = sub[:10] + "…" + sub[-10:]
        cv.create_text(x + 10, y + 29, anchor="w", text=sub, font=at.FSM,
                       fill=at.G, tags=("node", f"n:{nid}"))
        (ix, iy), (ox, oy) = self._ports(n)
        if n["type"] != "input":
            src = source_of(self.script, nid)
            c = self._wire_colour(src) if src else "#333333"
            cv.create_oval(ix - PORT_R, iy - PORT_R, ix + PORT_R, iy + PORT_R,
                           fill=c, outline="#0D0D0D", tags=("in", f"i:{nid}"))
        if n["type"] != "output":
            cv.create_oval(ox - PORT_R, oy - PORT_R, ox + PORT_R, oy + PORT_R,
                           fill=self._wire_colour(nid), outline="#0D0D0D",
                           tags=("out", f"o:{nid}"))

    # ── hit testing ──────────────────────────────────────────────────
    def _at(self, x, y):
        """("out"|"in"|"node"|"edge", id...) under the pointer, or None."""
        s = self.script
        for n in reversed(s["nodes"]):
            (ix, iy), (ox, oy) = self._ports(n)
            if n["type"] != "output" and abs(x - ox) <= PORT_R + 3 \
                    and abs(y - oy) <= PORT_R + 3:
                return ("out", n["id"])
            if n["type"] != "input" and abs(x - ix) <= PORT_R + 3 \
                    and abs(y - iy) <= PORT_R + 3:
                return ("in", n["id"])
        for n in reversed(s["nodes"]):
            if n["x"] <= x <= n["x"] + NODE_W and n["y"] <= y <= n["y"] + NODE_H:
                return ("node", n["id"])
        for item in self.cv.find_overlapping(x - 4, y - 4, x + 4, y + 4):
            for t in self.cv.gettags(item):
                if t.startswith("e:"):
                    _e, a, b = t.split(":")
                    return ("edge", a, b)
        return None

    # ── mouse ────────────────────────────────────────────────────────
    def _press(self, e):
        self.cv.focus_set()
        hit = self._at(e.x, e.y)
        self._drag = None
        if hit is None:
            self.sel_edge = None
            return self.redraw()
        if hit[0] == "out":
            self._drag = {"what": "wire", "from": hit[1]}
        elif hit[0] in ("node", "in"):
            n = node(self.script, hit[1])
            self._drag = {"what": "move", "id": hit[1], "dx": e.x - n["x"],
                          "dy": e.y - n["y"], "moved": False}
        elif hit[0] == "edge":
            self.sel_edge = [hit[1], hit[2]]
            self.redraw()

    def _motion(self, e):
        d = self._drag
        if not d:
            return
        if d["what"] == "move":
            n = node(self.script, d["id"])
            nx = max(4, e.x - d["dx"])
            ny = max(4, min(STRIP_H - NODE_H - 4, e.y - d["dy"]))
            if abs(nx - n["x"]) + abs(ny - n["y"]) > 2:
                d["moved"] = True
            n["x"], n["y"] = nx, ny
            self.redraw()
        elif d["what"] == "wire":
            self.redraw()
            _i, (x0, y0) = self._ports(node(self.script, d["from"]))
            self.cv.create_line(*self._wire_points(x0, y0, e.x, e.y),
                                smooth=True, fill=self._wire_colour(d["from"]),
                                width=2, dash=(4, 3))

    def _release(self, e):
        d, self._drag = self._drag, None
        if not d:
            return
        if d["what"] == "wire":
            hit = self._at(e.x, e.y)
            if hit and hit[0] in ("node", "in", "out") and hit[1] != d["from"]:
                self.connect(d["from"], hit[1])
            return self.redraw()
        if d["what"] == "move" and not d["moved"]:
            self.select(d["id"])
        self.redraw()

    def _double(self, e):
        hit = self._at(e.x, e.y)
        if not hit or hit[0] != "node":
            return
        t = node(self.script, hit[1])["type"]
        if t == "input":
            self._input_menu(hit[1], e)
        elif t == "output":
            self.choose_output(hit[1])

    def _context(self, e):
        hit = self._at(e.x, e.y)
        m = tk.Menu(self.app, tearoff=0)
        if hit and hit[0] in ("node", "in", "out"):
            nid = hit[1]
            n = node(self.script, nid)
            if n["type"] == "input":
                m.add_command(label="Choose movie…",
                              command=lambda: self.choose_input(nid, movie=True))
                m.add_command(label="Choose frame folder…",
                              command=lambda: self.choose_input(nid, movie=False))
            elif n["type"] == "output":
                m.add_command(label="Choose output folder\u2026",
                              command=lambda: self.choose_output(nid))
                m.add_command(
                    label="Use the default folder (StudioToolbox_v## by the input)",
                    command=lambda: self.set_node(nid, path=None))
                m.add_command(label="Name\u2026 (now: "
                              + (n.get("name") or OUT_NAME) + ")",
                              command=lambda: self.name_output(nid))
                keep = tk.BooleanVar(value=bool(n.get("keep_intermediates")))
                m.add_checkbutton(
                    label="Keep each module's own folder too", variable=keep,
                    command=lambda: self.set_node(
                        nid, keep_intermediates=keep.get()))
                m._keep = keep
                if source_of(self.script, nid):
                    m.add_command(label="Disconnect input",
                                  command=lambda: self.disconnect_input(nid))
            else:
                m.add_command(label="Edit settings",
                              command=lambda: self.select(nid))
                if n["type"] in INPUT_LAYER:
                    lay = tk.BooleanVar(value=bool(n.get("keep_input")))
                    m.add_checkbutton(
                        label="Keep this node's input as an EXR layer in "
                              f"the Output ({INPUT_LAYER[n['type']]})",
                        variable=lay,
                        command=lambda: self.set_node(nid, keep_input=lay.get()))
                    m._lay = lay
                if source_of(self.script, nid):
                    m.add_command(label="Disconnect input",
                                  command=lambda: self.disconnect_input(nid))
            m.add_separator()
            m.add_command(label="Delete node",
                          command=lambda: self.delete_node(nid))
        elif hit and hit[0] == "edge":
            m.add_command(label="Delete connection",
                          command=lambda: self.delete_edge(hit[1], hit[2]))
        else:
            for t, label, _m in NODE_TYPES:
                m.add_command(label="Add " + label,
                              command=lambda t=t, x=e.x, y=e.y: self.add(t, x, y))
        try:
            m.tk_popup(e.x_root, e.y_root)
        finally:
            m.grab_release()
        return "break"

    def _add_menu(self, e):
        m = tk.Menu(self.app, tearoff=0)
        for t, label, _m in NODE_TYPES:
            m.add_command(label=label, command=lambda t=t: self.add(t))
        try:
            m.tk_popup(e.x_root, e.y_root + 12)
        finally:
            m.grab_release()

    def _input_menu(self, nid, e):
        m = tk.Menu(self.app, tearoff=0)
        m.add_command(label="Movie file…",
                      command=lambda: self.choose_input(nid, movie=True))
        m.add_command(label="Frame folder…",
                      command=lambda: self.choose_input(nid, movie=False))
        try:
            m.tk_popup(e.x_root, e.y_root)
        finally:
            m.grab_release()

    def _project_menu(self, e):
        m = tk.Menu(self.app, tearoff=0)
        m.add_command(label="Save Project", command=self.app._project_save)
        m.add_command(label="Save Version", command=self.app._project_save_version)
        m.add_command(label="Load Project", command=self.app._project_load)
        try:
            m.tk_popup(e.x_root, e.y_root + 12)
        finally:
            m.grab_release()

    # ── editing ──────────────────────────────────────────────────────
    def say(self, text, err=False):
        self.status_lbl.configure(text=text, fg="#FF6666" if err else self.at.G)

    def add(self, ntype, x=None, y=None):
        """A new node. Dropped where asked (right-click on the canvas),
        it is left unwired. From "+ Node" it joins the chain: it goes
        in just before the Output -- taking the Output's place, which
        moves one slot right -- wired after the selected node, or after
        whatever fed the Output."""
        s = self.script
        if x is not None:
            n = add_node(s, ntype, max(4, x - NODE_W // 2),
                         max(4, min(STRIP_H - NODE_H - 4, y - NODE_H // 2)))
            self.redraw()
            return n
        outs = [o for o in s["nodes"] if o["type"] == "output"]
        out = max(outs, key=lambda o: o["x"]) if outs else None
        if ntype in ("input", "output") or out is None:
            nx = max([m["x"] for m in s["nodes"]] or [30 - NODE_STEP]) + NODE_STEP
            ny = 50 if ntype != "input" or not s["nodes"] else \
                min(STRIP_H - NODE_H - 4, max(m["y"] for m in s["nodes"]) + NODE_H + 12)
            if ntype == "input" and s["nodes"]:
                nx = 30
            n = add_node(s, ntype, nx, ny)
            self.redraw()
            return n
        src = source_of(s, out["id"])
        sel = node(s, self.sel) if self.sel else None
        if sel and sel["type"] != "output" and \
                not [t for t in targets_of(s, sel["id"]) if t != out["id"]]:
            src = sel["id"]
        if src is None:
            ins = [m for m in s["nodes"] if m["type"] == "input"]
            src = ins[0]["id"] if len(ins) == 1 else None
        n = add_node(s, ntype, out["x"], out["y"])
        out["x"] += NODE_STEP
        try:
            # Output first: a MOV -> EXR dropped in by the second wire
            # then pushes the new node AND the Output along together.
            feeds_out = source_of(s, out["id"])
            if feeds_out is None or feeds_out == src:
                connect(s, n["id"], out["id"])
            if src:
                connect(s, src, n["id"])
        except ValueError:
            pass
        self.redraw()
        return n

    def connect(self, a, b, quiet=False):
        try:
            added = connect(self.script, a, b)
        except ValueError as ex:
            self.say(str(ex), err=True)
            return False
        if added and not quiet:
            self.say("A movie was wired into a node that works on frames — "
                     "a MOV → EXR node was added in between.")
        self.redraw()
        return True

    def disconnect_input(self, nid):
        src = source_of(self.script, nid)
        if src:
            disconnect(self.script, src, nid)
        self.redraw()

    def delete_edge(self, a, b):
        disconnect(self.script, a, b)
        self.sel_edge = None
        self.redraw()

    def delete_node(self, nid):
        if self.sel == nid:
            self.sel = None
        remove_node(self.script, nid)
        self.status.pop(nid, None)
        self.redraw()

    def delete_selected(self):
        if self.sel_edge:
            return self.delete_edge(*self.sel_edge)
        if self.sel:
            return self.delete_node(self.sel)

    def choose_input(self, nid, movie=True):
        if movie:
            p = filedialog.askopenfilename(
                title="Movie for this Input",
                filetypes=[("Movies", " ".join("*" + e for e in MOVIE_EXTS)),
                           ("All files", "*")])
        else:
            p = filedialog.askdirectory(title="Frame folder for this Input")
        if not p:
            return
        self.set_input(nid, p)

    def set_node(self, nid, **fields):
        """Set (or, with None / False, clear) fields of a node."""
        n = node(self.script, nid)
        if n is None:
            return
        for k, v in fields.items():
            if v is None or v is False:
                n.pop(k, None)
            else:
                n[k] = v
        self.redraw()

    def choose_output(self, nid):
        p = filedialog.askdirectory(
            title="Folder for the script's output (the frames go straight in)")
        if p:
            self.set_node(nid, path=p)

    def name_output(self, nid):
        from tkinter import simpledialog
        n = node(self.script, nid)
        v = simpledialog.askstring(
            "Output name", "Files are written as NAME.####.exr, in a folder "
            "NAME_v## unless you chose one:",
            initialvalue=n.get("name") or OUT_NAME, parent=self.app)
        if v is not None:
            v = "".join(c for c in v.strip() if c.isalnum() or c in "_-")
            self.set_node(nid, name=v or None)

    def set_input(self, nid, path):
        n = node(self.script, nid)
        n["path"] = path
        added = enforce_converters(self.script)
        if added:
            self.say("That is a movie — a MOV → EXR node was added "
                     "after the Input.")
        self._loaded_preview.clear()
        self.redraw()

    # ── selection: a node's settings live in its tab while it is open ─
    def stash(self):
        """The open node's tab settings back into the node."""
        n = node(self.script, self.sel) if self.sel else None
        if n and _MODULE.get(n["type"]):
            n["settings"] = collect_settings(self.app, _MODULE[n["type"]])

    def select(self, nid):
        if self.app._pipeline_state is not None:
            return self.say("Wait for the run to finish.", err=True)
        n = node(self.script, nid)
        if n is None:
            return
        self.stash()
        self.sel, self.sel_edge = nid, None
        module = _MODULE[n["type"]]
        if module:
            apply_settings(self.app, module, n.get("settings"))
            if not n.get("settings"):
                # First visit: the tab as it stands becomes this node's.
                n["settings"] = collect_settings(self.app, module)
            self.app.show(module)
            self._preview(n, module)
            self.say(f"{_LABEL[n['type']]} — its settings are below and "
                     "belong to this node.")
        elif n["type"] == "output":
            self.say("Output \u2014 the script's one result folder. "
                     "Double-click to choose where; right-click for its name "
                     "and whether the modules' own folders are kept.")
        else:
            self.say("Input \u2014 double-click it to choose a movie or a "
                     "frame folder.")
        self.redraw()

    def show_tool(self, key):
        self.stash()
        self.sel = None
        self.app.show(key)
        self.redraw()

    def _upstream_path(self, nid):
        """What this node would work on, if it is on disk already: the
        last run's output of the node before it, else the Input."""
        cur = source_of(self.script, nid)
        seen = set()
        while cur and cur not in seen:
            seen.add(cur)
            n = node(self.script, cur)
            p = self._outputs.get(cur)
            if not p and n["type"] == "input":
                p = n.get("path")
            if p and os.path.exists(p):
                return p
            if n["type"] == "exr":
                return None         # frames do not exist until it runs
            cur = source_of(self.script, cur)
        return None

    def _preview(self, n, module):
        """Load what the node will work on into its tab, so settings are
        tuned looking at the footage. Skipped when nothing fitting is on
        disk yet."""
        p = self._upstream_path(n["id"])
        if not p or self._loaded_preview.get(module) == p:
            return
        is_movie = os.path.isfile(p)
        if module != "exr" and module != "fixframes" and is_movie:
            return
        if module == "exr" and not is_movie:
            return
        app = self.app
        accept = {"exr": "_e_accept", "fixframes": "_ff_accept",
                  "upstudio": "_ups_accept", "detail": "_det_accept",
                  "upscale": "_usc_accept",
                  "organic": "_organic_load_folder"}[module]
        try:
            getattr(app, accept)(p)
            self._loaded_preview[module] = p
        except Exception as ex:
            self.say(f"Could not preview {os.path.basename(p)}: {ex}", err=True)

    # ── script files ─────────────────────────────────────────────────
    def new(self):
        self.script = new_script()
        self.path, self.sel, self.sel_edge = None, None, None
        self.status.clear()
        add_node(self.script, "input", 30, 50)
        add_node(self.script, "output", 30 + NODE_STEP, 50)
        self.redraw()

    def save(self, ask=False):
        self.stash()
        p = self.path
        if ask or not p:
            os.makedirs(SCRIPT_DIR, exist_ok=True)
            p = filedialog.asksaveasfilename(
                title="Save the Studio Toolbox script",
                initialdir=os.path.dirname(self.path) if self.path else SCRIPT_DIR,
                initialfile=(self.script.get("name") or "untitled") + SCRIPT_EXT,
                defaultextension=SCRIPT_EXT,
                filetypes=[("Studio Toolbox script", "*" + SCRIPT_EXT),
                           ("All files", "*")])
            if not p:
                return None
        self.script["name"] = os.path.splitext(os.path.basename(p))[0]
        try:
            write_script(self.script, p)
        except Exception as ex:
            messagebox.showerror("Script", f"Could not save:\n{ex}")
            return None
        self.path = p
        self.say(f"Saved {p}   —   run without the UI:  "
                 f"pipeline.py run --script \"{p}\"")
        self.redraw()
        return p

    def load(self, path=None):
        if not path:
            os.makedirs(SCRIPT_DIR, exist_ok=True)
            path = filedialog.askopenfilename(
                title="Load a Studio Toolbox script", initialdir=SCRIPT_DIR,
                filetypes=[("Studio Toolbox script", "*" + SCRIPT_EXT),
                           ("All files", "*")])
        if not path:
            return False
        try:
            self.script = read_script(path)
        except Exception as ex:
            messagebox.showerror("Script", f"Could not load:\n{ex}")
            return False
        self.path, self.sel, self.sel_edge = path, None, None
        self.status.clear()
        self._loaded_preview.clear()
        self.say(f"Loaded {os.path.basename(path)} — click a node to "
                 "see its settings.")
        self.redraw()
        return True

    # ── running ──────────────────────────────────────────────────────
    def show_log(self):
        at = self.at
        w = tk.Toplevel(self.app)
        w.title("Script log")
        w.configure(bg=at.BG)
        w.geometry("760x360")
        t = tk.Text(w, bg=at.S2, fg=at.W, font=at.FM, bd=0,
                    highlightthickness=0, wrap="word", padx=8, pady=6)
        t.pack(fill="both", expand=True)
        t.insert("end", "\n".join(self.log_lines) or "Nothing has run yet.")
        t.configure(state="disabled")
        t.see("end")

    def run(self):
        self.stash()
        self.status.clear()
        self.log_lines = []
        self.redraw()

        def on_log(msg):
            self.log_lines.append(msg)
            self.say(msg.strip().splitlines()[-1][:200],
                     err=msg.startswith("✖"))

        def on_node(nid, status):
            self.status[nid] = status
            self.redraw()

        def on_done(ok, outputs):
            self._outputs = outputs
            self.redraw()
            if ok and outputs:
                ids = [i for i in order(self.script) if i in outputs]
                outs = [i for i in ids
                        if node(self.script, i)["type"] == "output"]
                last = outputs[(outs or ids)[-1]]
                self.say(f"✓ Done — {last}")
                try:
                    self.app._reveal(last)
                except Exception:
                    pass
        try:
            run_script(self.app, self.script, on_log=on_log, on_done=on_done,
                       on_node=on_node)
        except Exception as ex:
            self.say(str(ex), err=True)


def install(app):
    """Called by App._node_graph_install: put the strip where the tab
    bar was. The Batch tab stays built (its engine is what runs the
    nodes) but nothing points at it any more."""
    return NodeGraphUI(app)
