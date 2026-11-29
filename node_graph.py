"""Studio Toolbox Nodes — a node graph in place of the tab bar.

Present beside ai_toolbox.py only on the "studio-toolbox-nodes" branch;
ai_toolbox.App._node_graph_install() imports it when it is there.

The strip always starts with the Input and ends with the Output: two
blocks, one at either end, that are not nodes to add or delete. Between
them each module is a node. Nodes are not placed by hand -- layout()
works out where everything sits from the wires alone: evenly spaced
columns, the stream from Input to Output on the top row, and every
branch on a row of its own underneath.

A node can branch: its output feeds a second (third...) node on the
next row down. An EXR Merge node brings a branch back into the stream
as a named EXR layer -- so one Lens Studio branch can become the layer
"lens_smudge" and another, with different settings, "aberration", both
riding in the same final EXR beside the main image. Each node keeps its
OWN copy of its module's settings, so a module can appear any number
of times. The whole graph is saved as a Studio Toolbox script
(*.stscript, JSON) that pipeline.py runs without the UI.

Wires are coloured by what flows through them:
    red     a movie file (MOV / MP4 / MXF ...)
    yellow  an image sequence (EXR, or PNG / TIFF / DPX frames)
    grey    not known yet (nothing chosen for the Input)
Only the "MOV -> EXR" node takes a red wire; a movie reaching any
other node gets a MOV -> EXR node dropped in before it automatically.

Two layers, kept apart on purpose:
  * the script functions at the top (new_script, insert_after,
    branch_from, merge_back, layout, order, run_script ...) work on a
    plain dict and an App, with no widgets, so the CLI and the tests
    use exactly what the window uses;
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
    ("merge",     "EXR Merge",          None),
    ("output",    "Output",             None),
)
# Input and Output are not nodes to add or remove: there is always one
# of each, a block at either end of the strip. These are what a user
# can put between them.
ADDABLE = tuple(t for t, _l, _m in NODE_TYPES if t not in ("input", "output"))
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
COL_EXR = "#C6A455"      # gold, as the Amazon MGM Studios logo: an image-sequence stream
COL_UNK = "#666666"      # grey: nothing chosen yet


# ══ the script: a plain dict ═════════════════════════════════════════

def new_script(name="untitled"):
    """An empty script: the Input and the Output, joined."""
    s = {"kind": SCRIPT_KIND, "version": 2, "name": name,
         "nodes": [], "edges": []}
    a = add_node(s, "input")
    b = add_node(s, "output")
    s["edges"].append([a["id"], b["id"]])
    return s


def add_node(script, ntype, **extra):
    if ntype not in _LABEL:
        raise ValueError(f"unknown node type {ntype!r}")
    used = {n["id"] for n in script["nodes"]}
    i = 1
    while f"n{i}" in used:
        i += 1
    node = {"id": f"n{i}", "type": ntype}
    if ntype in INPUT_LAYER_DEFAULT_ON:
        node["keep_input"] = True
    if ntype == "merge":
        node["layer"] = "layer"
    node.update(extra)
    script["nodes"].append(node)
    return node


def node(script, nid):
    for n in script["nodes"]:
        if n["id"] == nid:
            return n
    return None


def the(script, ntype):
    """The script's one Input or Output."""
    for n in script["nodes"]:
        if n["type"] == ntype:
            return n
    return None


# An edge is [src, dst] for a node's main input, or [src, dst, "layer"]
# for the second input of an EXR Merge: the branch whose image becomes
# a layer of the stream passing through the merge.

def _port(e):
    return e[2] if len(e) > 2 else "in"


def source_of(script, nid):
    """The node feeding `nid`'s main input, or None."""
    for e in script["edges"]:
        if e[1] == nid and _port(e) == "in":
            return e[0]
    return None


def layer_source_of(script, nid):
    """The node feeding an EXR Merge's layer input, or None."""
    for e in script["edges"]:
        if e[1] == nid and _port(e) == "layer":
            return e[0]
    return None


def sources_of(script, nid):
    return [e[0] for e in script["edges"] if e[1] == nid]


def targets_of(script, nid, port=None):
    return [e[1] for e in script["edges"]
            if e[0] == nid and (port is None or _port(e) == port)]


def disconnect(script, a, b, port=None):
    script["edges"] = [e for e in script["edges"]
                       if not (e[0] == a and e[1] == b
                               and (port is None or _port(e) == port))]


def remove_node(script, nid):
    """Take a node out and close the gap: whatever fed its main input
    now feeds whatever it fed. The Input and Output cannot go."""
    n = node(script, nid)
    if n is None or n["type"] in ("input", "output"):
        return False
    src = source_of(script, nid)
    outs = [e for e in script["edges"] if e[0] == nid]
    script["nodes"] = [m for m in script["nodes"] if m["id"] != nid]
    edges = []
    for e in script["edges"]:
        if e[0] == nid:
            continue
        if e[1] == nid:
            # The wire into the node becomes the wires out of it, in the
            # same place in the list: the order of a node's wires is
            # what decides which one stays on its row.
            if _port(e) == "in" and src:
                edges.extend([src, o[1]] + list(o[2:]) for o in outs)
            continue
        edges.append(e)
    script["edges"] = edges
    enforce_converters(script)
    return True


def is_upstream(script, a, b):
    """True when `a` is `b` or feeds it, by any input, however far up."""
    seen, todo = set(), [b]
    while todo:
        cur = todo.pop()
        if cur == a:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        todo.extend(sources_of(script, cur))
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


def connect(script, a, b, port="in"):
    """Wire a -> b (b's main input, or port="layer" on an EXR Merge).
    Returns the ids of nodes inserted on the way (a MOV -> EXR when a
    movie is wired into anything else). Raises ValueError for a wire
    that cannot exist."""
    na, nb = node(script, a), node(script, b)
    if na is None or nb is None or a == b:
        raise ValueError("no such connection")
    if nb["type"] == "input":
        raise ValueError("The Input has no input.")
    if na["type"] == "output":
        raise ValueError("The Output is the end of the chain.")
    if port == "layer" and nb["type"] != "merge":
        raise ValueError("Only an EXR Merge has a layer input.")
    if is_upstream(script, b, a):
        raise ValueError("That would make a loop.")
    script["edges"] = [e for e in script["edges"]
                       if not (e[1] == b and _port(e) == port)]   # one per port
    script["edges"].append([a, b] if port == "in" else [a, b, port])
    return enforce_converters(script)


def insert_after(script, after_id, ntype, **extra):
    """A new node on the stream right after `after_id`: it takes over
    that node's main-stream target (the next node along its row)."""
    nxt = main_target_of(script, after_id)
    n = add_node(script, ntype, **extra)
    if nxt:
        # In place, so the new node keeps the old wire's turn (and with
        # it the row) among whatever else after_id feeds.
        i = [k for k, e in enumerate(script["edges"])
             if e[0] == after_id and e[1] == nxt and _port(e) == "in"][0]
        script["edges"][i] = [after_id, n["id"]]
        script["edges"].append([n["id"], nxt])
    else:
        script["edges"].append([after_id, n["id"]])
    enforce_converters(script)
    return n


def branch_from(script, from_id, ntype, **extra):
    """A new node fed by `from_id` beside whatever it already feeds:
    the start of a branch, drawn on a row of its own underneath."""
    n = add_node(script, ntype, **extra)
    script["edges"].append([from_id, n["id"]])
    enforce_converters(script)
    return n


def merge_back(script, branch_end, layer="layer"):
    """Bring a branch back: an EXR Merge goes onto the stream the
    branch left -- at the end of that stream, just before whatever it
    reaches last -- with the branch on its layer input."""
    row = layout(script)["row"]
    # The stream the branch left: walk up the branch to where the row changes.
    cur = branch_end
    while source_of(script, cur) and row[source_of(script, cur)] == row[cur]:
        cur = source_of(script, cur)
    parent = source_of(script, cur)
    if parent is None:
        raise ValueError("That node is not on a branch.")
    # ...and along that stream to its last node before the Output/merge-in.
    tail = parent
    while True:
        nxt = main_target_of(script, tail)
        if nxt is None or node(script, nxt)["type"] == "output" \
                or row[nxt] != row[parent]:
            break
        tail = nxt
    m = insert_after(script, tail, "merge", layer=clean_layer(layer))
    script["edges"].append([branch_end, m["id"], "layer"])
    return m


def clean_layer(name):
    """A layer name EXR channel names can carry: letters, digits and
    underscores ("lens smudge" -> "lens_smudge")."""
    import re
    v = re.sub(r"[^A-Za-z0-9_]+", "_", str(name or "").strip()).strip("_")
    return v or "layer"


def enforce_converters(script):
    """Every movie wire that does not end at a MOV -> EXR node (or run
    straight into the Output) gets one put in the middle. Returns the
    ids of the nodes added."""
    added = []
    for e in list(script["edges"]):
        a, b = e[0], e[1]
        na, nb = node(script, a), node(script, b)
        if na is None or nb is None or kind_of(script, a) != "mov":
            continue
        if nb["type"] in ("exr", "output"):
            continue
        conv = add_node(script, "exr")
        i = script["edges"].index(e)
        script["edges"][i] = [a, conv["id"]]          # in place: keeps its row
        script["edges"].append([conv["id"], b] + e[2:])
        added.append(conv["id"])
    return added


# ── layout: nothing is placed by hand ────────────────────────────────

def main_target_of(script, nid):
    """Of the nodes `nid` feeds, the one that carries its stream on
    (stays on its row): the first it was wired to by a main input."""
    t = targets_of(script, nid, "in")
    return t[0] if t else None


def layout(script):
    """Where everything sits, worked out from the wires alone:
    {"col": {id: column}, "row": {id: row}, "cols": n, "rows": n}.
    Column = how many steps from the Input (an EXR Merge sits after
    both of its inputs); the Output is always the last column. Row 0 is
    the stream from the Input; every branch gets the next row down, and
    a node carries on along the row of the node feeding its main input."""
    col, row = {}, {}
    inp = the(script, "input")
    out = the(script, "output")
    next_row = [1]

    def depth(nid, seen=()):
        if nid in col:
            return col[nid]
        if nid in seen:
            return 0
        srcs = sources_of(script, nid)
        col[nid] = (max(depth(x, seen + (nid,)) for x in srcs) + 1) if srcs else 0
        return col[nid]
    for n in script["nodes"]:
        depth(n["id"])

    def walk(nid, r):
        if nid in row:
            return
        row[nid] = r
        first = True
        for t in targets_of(script, nid, "in"):
            if t in row:
                continue
            if first:
                walk(t, r)
                first = False
            else:
                r2 = next_row[0]
                next_row[0] += 1
                walk(t, r2)
    if inp:
        walk(inp["id"], 0)
    for n in script["nodes"]:              # islands: a row each, at the bottom
        if n["id"] not in row:
            r2 = next_row[0]
            next_row[0] += 1
            walk(n["id"], r2)
    if out:
        others = [c for i, c in col.items() if i != out["id"]]
        col[out["id"]] = max(others + [0]) + 1
        row[out["id"]] = 0
    return {"col": col, "row": row, "cols": max(col.values() or [0]) + 1,
            "rows": max(row.values() or [0]) + 1}


def order(script):
    """Nodes in the order they run: each after everything that feeds
    it (an EXR Merge after both the stream and its branch), upper rows
    and earlier columns first. Only nodes the Input reaches are run."""
    inp = the(script, "input")
    if inp is None:
        return []
    reach, todo = set(), [inp["id"]]
    while todo:
        cur = todo.pop()
        if cur in reach:
            continue
        reach.add(cur)
        todo.extend(targets_of(script, cur))
    lay = layout(script)
    pending = sorted(reach, key=lambda i: (lay["col"].get(i, 0), lay["row"].get(i, 0)))
    done, out = set(), []
    while pending:
        for i in pending:
            if all(x in done or x not in reach for x in sources_of(script, i)):
                out.append(i)
                done.add(i)
                pending.remove(i)
                break
        else:
            break                       # a loop: cannot happen via connect()
    return out


def root_of(script, nid):
    cur, seen = nid, set()
    while source_of(script, cur) is not None and cur not in seen:
        seen.add(cur)
        cur = source_of(script, cur)
    return cur


def normalise(script):
    """Bring any script to the shape the strip draws: exactly one Input
    and one Output (older scripts could hold several, or none), no
    hand-placed positions, edges as lists."""
    script["edges"] = [list(e) for e in script.get("edges", [])]
    for kind in ("input", "output"):
        same = [n for n in script["nodes"] if n["type"] == kind]
        for extra in same[1:]:
            script["nodes"].remove(extra)
            script["edges"] = [e for e in script["edges"]
                               if extra["id"] not in e[:2]]
        if not same:
            add_node(script, kind)
    ids = {n["id"] for n in script["nodes"]}
    script["edges"] = [e for e in script["edges"]
                       if e[0] in ids and e[1] in ids]
    for n in script["nodes"]:
        n.pop("x", None)
        n.pop("y", None)
        if n["type"] == "merge":
            n["layer"] = clean_layer(n.get("layer"))
    out = the(script, "output")
    if source_of(script, out["id"]) is None:
        # Join the Output to the end of the Input's stream.
        tail = the(script, "input")["id"]
        seen = set()
        while main_target_of(script, tail) and tail not in seen:
            seen.add(tail)
            tail = main_target_of(script, tail)
        if tail != out["id"]:
            script["edges"].append([tail, out["id"]])
    script["version"] = 2
    return script


def check(script, input_override=None):
    """Problems that stop a run, as a list of sentences (empty = ok)."""
    probs = []
    inp, out = the(script, "input"), the(script, "output")
    if inp is None or out is None:
        return ["The script has no Input or no Output."]
    p = input_override or inp.get("path")
    if not p:
        probs.append("Choose a movie or a frame folder for the Input.")
    elif not os.path.exists(p):
        probs.append(f"Input not found: {p}")
    ordered = order(script)
    if out["id"] not in ordered:
        probs.append("Nothing reaches the Output.")
    for nid in ordered:
        n = node(script, nid)
        if n["type"] == "merge" and layer_source_of(script, nid) is None:
            probs.append(f"EXR Merge \u201c{n.get('layer')}\u201d has nothing "
                         "wired to its layer input.")
    names = [node(script, i).get("layer") for i in ordered
             if node(script, i)["type"] == "merge"]
    for nm in sorted({x for x in names if names.count(x) > 1}):
        probs.append(f"Two EXR Merges both write the layer \u201c{nm}\u201d "
                     "\u2014 give one another name.")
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
    return normalise(d)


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


def _start_merge(app, st, n, cur):
    """An EXR Merge: the stream's frames, each with the branch's frame
    added as <layer>.R/G/B. Every channel the stream already carries is
    kept (App._organic_write_layered), so merges stack. In a thread,
    with the busy/result pair the poller expects."""
    import threading
    script = st["script"]
    nid = n["id"]
    layer = clean_layer(n.get("layer"))
    side = st["outputs"].get(layer_source_of(script, nid))
    if not side or not os.path.isdir(side):
        raise RuntimeError("nothing arrived on the layer input")
    if os.path.isfile(cur):
        raise RuntimeError("a movie arrived \u2014 an EXR Merge works on frames")
    root = os.path.join(app._adw_output_root(cur), "MERGE")
    v = 1
    while os.path.exists(f"{root}_v{v:02d}"):
        v += 1
    out_dir = f"{root}_v{v:02d}"
    box = {"out": None}

    def work():
        try:
            box["out"] = merge_layer(app, cur, side, out_dir, layer)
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


def merge_layer(app, main_dir, layer_dir, out_dir, layer):
    """main_dir's EXR frames into out_dir, each with layer_dir's
    matching frame as <layer>.R/G/B. The two must hold the same number
    of frames at the same size -- a branch that changed the resolution
    cannot be a layer of a stream that did not."""
    import shutil
    frames = [f for f in frame_files(main_dir) if f.lower().endswith(".exr")]
    side = frame_files(layer_dir)
    if not frames:
        raise RuntimeError(f"no EXR frames in {main_dir}")
    if len(side) != len(frames):
        raise RuntimeError(f"layer \u201c{layer}\u201d: the branch has "
                           f"{len(side)} frame(s), the stream {len(frames)}")
    os.makedirs(out_dir, exist_ok=True)
    for i, f in enumerate(frames):
        rgb = app._ff_read_frame(os.path.join(layer_dir, side[i]))
        try:
            app._organic_write_layered(os.path.join(out_dir, f),
                                       os.path.join(main_dir, f), rgb,
                                       half=True, layer=layer)
        except ValueError as ex:
            raise RuntimeError(f"layer \u201c{layer}\u201d does not fit "
                               f"the stream: {ex}")
    for f in os.listdir(main_dir):                  # the colourspace note
        p = os.path.join(main_dir, f)
        if os.path.isfile(p) and f not in frames and f.endswith(".json"):
            shutil.copy2(p, os.path.join(out_dir, f))
    return out_dir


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
    if n["type"] == "merge":
        app._pipeline_log(f"\u2500\u2500 EXR Merge \u201c{n.get('layer')}\u201d: "
                          f"{os.path.basename(cur)}")
        _mark(st, nid, "running")
        try:
            _start_merge(app, st, n, cur)
        except Exception as ex:
            return _finish(app, False, f"EXR Merge: {ex}")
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

# Nodes are near-square: the name goes on two lines ("Detail" over
# "Studio") with the state under it, so a node takes little width and
# more of them fit across the strip before anything has to shrink.
NODE_H, PORT_R = 62, 6
NODE_W_MAX = 96            # a node is this wide, or narrower when crowded
BLOCK_W = 112              # the Input and Output blocks at either end
ROW_GAP, TOP = 12, 12
STRIP_MIN_H = 92

# The two lines of a node's name.
NODE_NAME = {"exr": ("MOV \u2192", "EXR"),
             "fixframes": ("Fix Missing", "Frames"),
             "upstudio": ("Upscale", "Studio"),
             "detail": ("Detail", "Studio"),
             "upscale": ("Expansion", "Studio"),
             "organic": ("Lens", "Studio"),
             "merge": ("EXR", "Merge")}


class NodeGraphUI:
    """The strip that replaces the tab bar. The Input is a block at the
    left end and the Output a block at the right; the nodes between
    them are laid out by the wires alone (layout()): evenly spaced
    columns, the stream on the top row, each branch on a row beneath.
    Nothing is dragged into place. Clicking a node shows its module
    underneath, with that node's own settings loaded into it."""

    def __init__(self, app):
        import ai_toolbox as at
        self.app = app
        self.at = at
        self.script = new_script()
        self.path = None                 # the .stscript on disk, if any
        self.sel = None                  # selected node id
        self.sel_edge = None             # selected edge (a list from the script)
        self.status = {}                 # node id -> run status
        self.log_lines = []
        self._drag = None
        self._content_h = STRIP_MIN_H    # height the graph needs
        self._docked = None              # tab the strip is placed in
        self._geo = {}                   # node id -> (x, y, w, h)
        self._loaded_preview = {}        # module -> path previewed
        self._outputs = {}               # node id -> last run's output
        self._build()
        self._default_graph()
        self.redraw()

    # ── widgets ──────────────────────────────────────────────────────
    def _build(self):
        app, at = self.app, self.at
        BG, G, W, BD = at.BG, at.G, at.W, at.BD
        # The strip is ONE widget, but it does not span the window: it
        # sits over the viewer column of whichever tab is showing, so
        # the parameter column keeps the full height of the window.
        # Every tab's right pane gets a holder (an empty frame of the
        # strip's height) and a sash under it; the strip is place()d
        # into the showing tab's holder (dock()). See _make_holders.
        self.frame = tk.Frame(app, bg=BG)
        app.bar.pack_forget()
        top = tk.Frame(self.frame, bg=BG)
        top.pack(fill="x", side="top")

        def link(parent, text, cmd, side="left", fg=G):
            b = tk.Label(parent, text=text, font=at.FSM, bg=BG, fg=fg,
                         cursor="hand2", padx=10, pady=6)
            b.pack(side=side)
            b.bind("<Button-1>", lambda e: cmd(e))
            b.bind("<Enter>", lambda e: b.configure(fg=W))
            b.bind("<Leave>", lambda e: b.configure(fg=fg))
            return b
        link(top, "+ Node ▾", self._add_menu, fg=W)
        link(top, "+ Branch ▾", self._branch_menu, fg=W)
        self.run_btn = link(top, "▶ Run script", lambda e: self.run(),
                            fg="#66CC66")
        link(top, "Save", lambda e: self.save())
        link(top, "Save as\u2026", lambda e: self.save(ask=True))
        link(top, "Load", lambda e: self.load())
        link(top, "New", lambda e: self.new())
        link(top, "Log", lambda e: self.show_log())
        self.name_lbl = tk.Label(top, text="", font=at.FM, bg=BG, fg=G,
                                 padx=10)
        self.name_lbl.pack(side="left")
        # The modules that are not steps in a chain stay one click away.
        for text, key in (("SAM 3", "sam"), ("Paint", "smudge"),
                          ("Setup", "setup")):
            link(top, text, lambda e, k=key: self.show_tool(k), side="right")
        link(top, "Project ▾", self._project_menu, side="right")
        self.status_lbl = tk.Label(
            self.frame, font=at.FSM, bg=BG, fg=G, anchor="w", padx=10,
            text="Click a node to edit its settings on the left.  + Node "
                 "adds after the selected node, + Branch starts a row "
                 "under it.  Drag a right dot onto a node or the OUTPUT "
                 "to rewire.  Right-click for more.")
        self.status_lbl.pack(fill="x", side="bottom")
        tk.Frame(self.frame, bg=BD, height=1).pack(fill="x", side="bottom")
        self.cv = tk.Canvas(self.frame, bg="#0D0D0D", height=STRIP_MIN_H,
                            highlightthickness=0, bd=0)
        self.cv.pack(fill="both", expand=True, side="top")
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
        cv.bind("<MouseWheel>", self._wheel)
        self._make_holders()
        # Follow the tabs: whatever shows a tab re-docks the strip.
        orig_show = app.show

        def show(key):
            orig_show(key)
            self.dock(key)
        app.show = show

    # ── docking over the viewer column ───────────────────────────────
    CHROME_H = 56            # toolbar + status line around the canvas
    MIN_H, SASH_H = 96, 10

    def _make_holders(self):
        """In every tab, at the top of its right (viewer) pane: a holder
        the strip is placed into, and a sash under it to drag -- the
        same grey bar with a dotted grip the other panels have. A tab
        whose right pane cannot take them (not laid out with pack) gets
        them across its top instead."""
        app = self.app
        self._holders, self.height, self._manual_h = {}, 0, False
        for key, tab in app.tabs.items():
            host, before = tab, None
            try:
                pw = [c for c in tab.winfo_children()
                      if isinstance(c, tk.PanedWindow)][0]
                rf = app.nametowidget(pw.panes()[1])
                if not rf.grid_slaves():
                    host = rf
            except Exception:
                pass
            packed = host.pack_slaves()
            before = packed[0] if packed else None
            holder = tk.Frame(host, bg="#0D0D0D", height=self.MIN_H)
            holder.pack_propagate(False)
            sash = tk.Frame(host, bg="#1C1C1C", height=self.SASH_H,
                            cursor="sb_v_double_arrow")
            sash.pack_propagate(False)
            grip = tk.Label(sash, text="\u00b7\u00b7\u00b7",
                            font=("Helvetica Neue", 7), bg="#2A2A2A",
                            fg="#666666", cursor="sb_v_double_arrow")
            grip.place(relx=0.5, y=0, anchor="n", width=28, height=self.SASH_H)
            kw = {"before": before} if before is not None else {}
            holder.pack(side="top", fill="x", **kw)
            sash.pack(side="top", fill="x", after=holder)
            for w in (sash, grip):
                w.bind("<Button-1>", self._sash_press)
                w.bind("<B1-Motion>", self._sash_drag)
                w.bind("<Double-Button-1>", lambda e: self.set_height(None))
                w.bind("<Enter>", lambda e, g=grip: g.configure(bg="#383838", fg="#AAAAAA"))
                w.bind("<Leave>", lambda e, g=grip: g.configure(bg="#2A2A2A", fg="#666666"))
            self._holders[key] = holder

    def dock(self, key=None):
        """Put the strip over the viewer column of tab `key`."""
        key = key or self._docked
        holder = self._holders.get(key)
        if holder is None:
            return
        self._docked = key
        self.frame.place(in_=holder, x=0, y=0, relwidth=1, relheight=1)
        self.frame.lift()
        self.app.after(30, self.redraw)

    def set_height(self, h, manual=True):
        """The strip's height in every tab. None = fit the graph again
        (also what a double-click on the sash does). A height set by
        hand stays until then; otherwise the strip follows the graph."""
        self._manual_h = manual and h is not None
        if h is None:
            h = self._content_h + self.CHROME_H
        top = max(self.MIN_H, self.app.winfo_height() - 260)
        h = int(max(self.MIN_H, min(h, top)))
        if h != self.height:
            self.height = h
            for holder in self._holders.values():
                holder.configure(height=h)
        return h

    def _sash_press(self, e):
        self._sash_y0, self._sash_h0 = e.y_root, self.height

    def _sash_drag(self, e):
        self.set_height(self._sash_h0 + (e.y_root - self._sash_y0))
        self.redraw()

    def _wheel(self, e):
        """Scroll the rows when the strip is shorter than the graph."""
        if self._content_h <= self.cv.winfo_height():
            return
        d = e.delta
        self.cv.yview_scroll(int(-d / 120) or (-1 if d > 0 else 1), "units")

    def _default_graph(self):
        s = self.script
        a = insert_after(s, the(s, "input")["id"], "fixframes")
        insert_after(s, a["id"], "upscale")

    # ── geometry: from layout(), never from the mouse ────────────────
    def _place(self):
        """node id -> (x, y, w, h) for the current canvas width."""
        s, cv = self.script, self.cv
        lay = layout(s)
        W = max(cv.winfo_width(), 560)
        rows = lay["rows"]
        H = max(STRIP_MIN_H, TOP + rows * (NODE_H + ROW_GAP) + 8)
        self._content_h = H
        if not self._manual_h:
            self.set_height(H + self.CHROME_H, manual=False)   # fit the graph, until dragged
        # Taller than the strip was dragged to: the rows scroll.
        cv.configure(scrollregion=(0, 0, W, H))
        if H <= cv.winfo_height():
            cv.yview_moveto(0)
            H = max(H, cv.winfo_height())
        mid = max(lay["cols"] - 2, 0)             # columns between the blocks
        left, right = 10 + BLOCK_W + 14, W - 10 - BLOCK_W - 14
        slot = (right - left) / mid if mid else 0
        nw = int(max(62, min(NODE_W_MAX, slot - 22))) if mid else NODE_W_MAX
        geo = {}
        for n in s["nodes"]:
            nid = n["id"]
            y = TOP + lay["row"].get(nid, 0) * (NODE_H + ROW_GAP)
            if n["type"] == "input":
                geo[nid] = (10, 6, BLOCK_W, H - 12)
            elif n["type"] == "output":
                geo[nid] = (W - 10 - BLOCK_W, 6, BLOCK_W, H - 12)
            else:
                c = lay["col"].get(nid, 1)
                cx = left + slot * (c - 1) + slot / 2
                geo[nid] = (int(cx - nw / 2), y, nw, NODE_H)
        self._geo, self._H = geo, H
        return geo

    def _port_out(self, nid):
        x, y, w, h = self._geo[nid]
        if node(self.script, nid)["type"] == "input":
            return x + w, TOP + NODE_H // 2
        return x + w, y + h // 2

    def _port_in(self, nid, port="in"):
        x, y, w, h = self._geo[nid]
        t = node(self.script, nid)["type"]
        if t == "output":
            return x, TOP + NODE_H // 2
        if port == "layer":
            return x + w // 2, y + h          # underneath: branches come from below
        return x, y + h // 2

    def _wire_colour(self, a):
        return {"mov": COL_MOV, "exr": COL_EXR}.get(kind_of(self.script, a),
                                                    COL_UNK)

    def _wire_points(self, e):
        x0, y0 = self._port_out(e[0])
        x1, y1 = self._port_in(e[1], _port(e))
        if _port(e) == "layer":
            if abs(y1 - y0) < 3:
                return (x0, y0, x1, y0)
            return (x0, y0, x1, y0, x1, y1)          # along its row, then up
        if abs(y1 - y0) < 3:
            return (x0, y0, x1, y1)
        g = 10
        return (x0, y0, x0 + g, y0, x0 + g, y1, x1, y1)

    # ── drawing ──────────────────────────────────────────────────────
    def redraw(self):
        cv, s = self.cv, self.script
        self._place()
        out = the(s, "output")
        # The nodes whose input can ride to the Output as a layer: the
        # ones on the stream that reaches it, not those on a branch.
        self._on_stream = set(upstream_chain(s, out["id"])) if out else set()
        cv.delete("all")
        for e in s["edges"]:
            if e[0] not in self._geo or e[1] not in self._geo:
                continue
            sel = self.sel_edge is not None and list(self.sel_edge) == list(e)
            cv.create_line(*self._wire_points(e), fill=self._wire_colour(e[0]),
                           width=4 if sel else 2, joinstyle="round",
                           tags=("edge",))
        for n in s["nodes"]:
            self._draw_node(n)
        name = s.get("name") or "untitled"
        self.name_lbl.configure(
            text=(os.path.basename(self.path) if self.path else name + " (unsaved)"))

    def _draw_node(self, n):
        cv, at = self.cv, self.at
        nid, t = n["id"], n["type"]
        x, y, w, h = self._geo[nid]
        stt = self.status.get(nid)
        outline = {"running": "#DDAA44", "done": "#4A8A4A",
                   "skipped": "#4A8A4A", "failed": "#C04040"}.get(stt, at.BD)
        if nid == self.sel and stt is None:
            outline = "#C04040"
        block = t in ("input", "output")
        fill = {"input": "#16202A", "output": "#1F2A16",
                "merge": "#2A2416"}.get(t, "#1E1E1E")
        cv.create_rectangle(x, y, x + w, y + h, fill=fill, outline=outline,
                            width=2 if (nid == self.sel or stt) else 1)
        if block:
            ty = TOP + 14
            cv.create_text(x + 9, ty, anchor="w", text=_LABEL[t].upper(),
                           font=at.FSM, fill=at.W)
            sub_y = ty + 16
        else:
            l1, l2 = NODE_NAME.get(t, (_LABEL[t], ""))
            if w < 84 and t == "fixframes":
                l1 = "Fix"                      # crowded: "Fix" / "Frames"
            cv.create_text(x + 9, y + 13, anchor="w", text=l1, font=at.FSM,
                           fill=at.W)
            cv.create_text(x + 9, y + 28, anchor="w", text=l2, font=at.FSM,
                           fill=at.W)
            sub_y = y + 47
        run = {"running": "running…", "done": "done",
               "skipped": "skipped", "failed": "failed"}.get(stt)
        if t == "input":
            p = n.get("path")
            sub = (os.path.basename(str(p).rstrip(os.sep)) if p
                   else "click to choose")
        elif t == "output":
            p = n.get("path")
            sub = run or (os.path.basename(str(p).rstrip(os.sep)) if p
                          else (n.get("name") or OUT_NAME) + "_v##")
        elif t == "merge":
            sub = run or str(n.get("layer") or "layer")
        else:
            sub = run or ("ready" if n.get("settings") else "set up")
            if run is None and n.get("keep_input") and t in INPUT_LAYER \
                    and nid in self._on_stream:
                sub += " +layer"
        room = max(5, int((w - 14) / 7.4))
        if len(sub) > room:
            sub = sub[:max(2, room - 4)] + "\u2026" + sub[-3:]
        cv.create_text(x + 9, sub_y, anchor="w", text=sub, font=at.FSM,
                       fill=at.G)
        if t != "input":
            ix, iy = self._port_in(nid)
            src = source_of(self.script, nid)
            c = self._wire_colour(src) if src else "#333333"
            cv.create_oval(ix - PORT_R, iy - PORT_R, ix + PORT_R, iy + PORT_R,
                           fill=c, outline="#0D0D0D")
        if t == "merge":
            lx, ly = self._port_in(nid, "layer")
            src = layer_source_of(self.script, nid)
            c = self._wire_colour(src) if src else "#333333"
            cv.create_oval(lx - PORT_R, ly - PORT_R, lx + PORT_R, ly + PORT_R,
                           fill=c, outline="#0D0D0D")
        if t != "output":
            ox, oy = self._port_out(nid)
            cv.create_oval(ox - PORT_R, oy - PORT_R, ox + PORT_R, oy + PORT_R,
                           fill=self._wire_colour(nid), outline="#0D0D0D")

    # ── hit testing ──────────────────────────────────────────────────
    def _at(self, x, y):
        """("out"|"layer"|"node", id) or ("edge", edge) under the
        pointer, or None."""
        s = self.script
        near = lambda p: abs(x - p[0]) <= PORT_R + 3 and abs(y - p[1]) <= PORT_R + 3
        for n in s["nodes"]:
            nid = n["id"]
            if nid not in self._geo:
                continue
            if n["type"] != "output" and near(self._port_out(nid)):
                return ("out", nid)
            if n["type"] == "merge" and near(self._port_in(nid, "layer")):
                return ("layer", nid)
            if n["type"] != "input" and near(self._port_in(nid)):
                return ("in", nid)
        for n in s["nodes"]:
            g = self._geo.get(n["id"])
            if g and g[0] <= x <= g[0] + g[2] and g[1] <= y <= g[1] + g[3]:
                return ("node", n["id"])
        for e in s["edges"]:
            if e[0] not in self._geo or e[1] not in self._geo:
                continue
            p = self._wire_points(e)
            for i in range(0, len(p) - 2, 2):
                xa, ya, xb, yb = p[i], p[i + 1], p[i + 2], p[i + 3]
                if min(xa, xb) - 4 <= x <= max(xa, xb) + 4 and \
                        min(ya, yb) - 4 <= y <= max(ya, yb) + 4:
                    return ("edge", e)
        return None

    # ── mouse: select, and drag a wire from an output dot ────────────
    def _press(self, e):
        self.cv.focus_set()
        hit = self._at(e.x, e.y)
        self._drag = None
        if hit is None:
            self.sel_edge = None
            return self.redraw()
        if hit[0] == "out":
            self._drag = {"what": "wire", "from": hit[1]}
        elif hit[0] in ("node", "layer", "in"):
            self.select(hit[1])
        elif hit[0] == "edge":
            self.sel_edge = list(hit[1])
            self.redraw()

    def _motion(self, e):
        d = self._drag
        if not d:
            return
        self.redraw()
        x0, y0 = self._port_out(d["from"])
        self.cv.create_line(x0, y0, e.x, e.y, fill=self._wire_colour(d["from"]),
                            width=2, dash=(4, 3))

    def _release(self, e):
        d, self._drag = self._drag, None
        if not d:
            return
        hit = self._at(e.x, e.y)
        src = d["from"]
        if hit and hit[0] in ("node", "layer", "in") and hit[1] != src:
            # Dropped on something: that is where this node's image goes.
            # Onto the OUTPUT block or any node = its main input (the
            # wire that was there is replaced). Onto an EXR Merge = its
            # layer input, unless the drop is on its left dot, or the
            # layer is taken and the main input is free.
            tgt = node(self.script, hit[1])
            port = "in"
            if tgt["type"] == "merge" and hit[0] != "in":
                port = "layer"
                if hit[0] == "node" and layer_source_of(self.script, hit[1]) \
                        and not source_of(self.script, hit[1]):
                    port = "in"
            if tgt["type"] == "input":
                self.say("The Input has no input.", err=True)
            elif self.connect(src, hit[1], port=port):
                what = (f"layer \u201c{tgt.get('layer')}\u201d of the EXR Merge"
                        if port == "layer" else
                        "the OUTPUT" if tgt["type"] == "output"
                        else _LABEL[tgt["type"]])
                self.say(f"{_LABEL[node(self.script, src)['type']]} now feeds "
                         f"{what}.")
        elif hit is None and e.y > TOP + NODE_H:
            # Let go in the open, below: a branch from that node.
            self._type_menu(e, lambda t: self.branch(src, t), "Branch: ")
        self.redraw()

    def _double(self, e):
        hit = self._at(e.x, e.y)
        if not hit or hit[0] != "node":
            return
        n = node(self.script, hit[1])
        if n["type"] == "input":
            self._input_menu(e)
        elif n["type"] == "output":
            self.choose_output()
        elif n["type"] == "merge":
            self.name_layer(n["id"])

    def _type_menu(self, e, cmd, prefix="", dy=0):
        m = tk.Menu(self.app, tearoff=0)
        for t in ADDABLE:
            m.add_command(label=prefix + _LABEL[t], command=lambda t=t: cmd(t))
        try:
            m.tk_popup(e.x_root, e.y_root + dy)
        finally:
            m.grab_release()

    def _context(self, e):
        hit = self._at(e.x, e.y)
        m = tk.Menu(self.app, tearoff=0)
        s = self.script
        if hit and hit[0] in ("node", "layer", "out"):
            nid = hit[1]
            n = node(s, nid)
            t = n["type"]
            if t == "input":
                m.add_command(label="Choose movie…",
                              command=lambda: self.choose_input(movie=True))
                m.add_command(label="Choose frame folder…",
                              command=lambda: self.choose_input(movie=False))
            elif t == "output":
                m.add_command(label="Choose output folder…",
                              command=self.choose_output)
                m.add_command(
                    label="Use the default folder (StudioToolbox_v## by the input)",
                    command=lambda: self.set_node(nid, path=None))
                m.add_command(label="Name… (now: "
                              + (n.get("name") or OUT_NAME) + ")",
                              command=self.name_output)
                keep = tk.BooleanVar(value=bool(n.get("keep_intermediates")))
                m.add_checkbutton(
                    label="Keep each module's own folder too", variable=keep,
                    command=lambda: self.set_node(
                        nid, keep_intermediates=keep.get()))
                m._keep = keep
            else:
                if _MODULE.get(t):
                    m.add_command(label="Edit settings",
                                  command=lambda: self.select(nid))
                if t == "merge":
                    m.add_command(label="Layer name… (now: "
                                  + str(n.get("layer")) + ")",
                                  command=lambda: self.name_layer(nid))
                if t in INPUT_LAYER:
                    lay = tk.BooleanVar(value=bool(n.get("keep_input")))
                    m.add_checkbutton(
                        label="Keep this node's input as an EXR layer in "
                              f"the Output ({INPUT_LAYER[t]})",
                        variable=lay,
                        command=lambda: self.set_node(nid, keep_input=lay.get()))
                    m._lay = lay
            if t != "output":
                sub = tk.Menu(m, tearoff=0)
                for a in ADDABLE:
                    sub.add_command(label=_LABEL[a],
                                    command=lambda a=a: self.add(a, after=nid))
                m.add_cascade(label="Add after this", menu=sub)
                sub2 = tk.Menu(m, tearoff=0)
                for a in ADDABLE:
                    sub2.add_command(label=_LABEL[a],
                                     command=lambda a=a: self.branch(nid, a))
                m.add_cascade(label="Branch from here (new row)", menu=sub2)
            if t not in ("input", "output"):
                if self._is_branch_end(nid):
                    m.add_command(
                        label="Merge back into the stream as an EXR layer…",
                        command=lambda: self.merge(nid))
                m.add_separator()
                m.add_command(label="Delete node",
                              command=lambda: self.delete_node(nid))
        elif hit and hit[0] == "edge":
            ed = hit[1]
            m.add_command(label="Delete connection",
                          command=lambda: self.delete_edge(ed))
        else:
            for a in ADDABLE:
                m.add_command(label="Add " + _LABEL[a],
                              command=lambda a=a: self.add(a))
        try:
            m.tk_popup(e.x_root, e.y_root)
        finally:
            m.grab_release()
        return "break"

    def _add_menu(self, e):
        self._type_menu(e, self.add, dy=12)

    def _branch_menu(self, e):
        if not self.sel or node(self.script, self.sel)["type"] == "output":
            return self.say("Click the node to branch from first, then "
                            "+ Branch.", err=True)
        self._type_menu(e, lambda t: self.branch(self.sel, t), dy=12)

    def _input_menu(self, e):
        m = tk.Menu(self.app, tearoff=0)
        m.add_command(label="Movie file…",
                      command=lambda: self.choose_input(movie=True))
        m.add_command(label="Frame folder…",
                      command=lambda: self.choose_input(movie=False))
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

    def _is_branch_end(self, nid):
        """A node on a branch row with nothing after it: one that can
        be merged back."""
        s = self.script
        return not targets_of(s, nid) and layout(s)["row"].get(nid, 0) > 0

    def add(self, ntype, after=None):
        """A new node on the stream: after `after`, else after the
        selected node, else at the end of the top row, just before the
        Output."""
        s = self.script
        if after is None and self.sel and node(s, self.sel) \
                and node(s, self.sel)["type"] != "output":
            after = self.sel
        if after is None:
            after = source_of(s, the(s, "output")["id"]) or the(s, "input")["id"]
        n = insert_after(s, after, ntype)
        self.sel_edge = None
        if _MODULE.get(ntype):
            self.select(n["id"])
        else:
            self.sel = n["id"]
            self.redraw()
        return n

    def branch(self, from_id, ntype):
        """A new node on a row of its own, fed by `from_id`."""
        n = branch_from(self.script, from_id, ntype)
        self.say(f"Branch from {_LABEL[node(self.script, from_id)['type']]}. "
                 "When the branch is built, right-click its last node → "
                 "Merge back into the stream as an EXR layer.")
        if _MODULE.get(ntype):
            self.select(n["id"])
        else:
            self.sel = n["id"]
            self.redraw()
        return n

    def ask_layer(self, initial="layer"):
        from tkinter import simpledialog
        v = simpledialog.askstring(
            "EXR layer", "Name of the layer this branch becomes in the EXR "
            "(e.g. lens_smudge):", initialvalue=initial, parent=self.app)
        return None if v is None else clean_layer(v)

    def merge(self, branch_end, layer=None):
        """An EXR Merge on the stream the branch left, the branch on
        its layer input."""
        if layer is None:
            t = node(self.script, branch_end)["type"]
            layer = self.ask_layer({"organic": "lens"}.get(t, t))
            if layer is None:
                return None
        try:
            m = merge_back(self.script, branch_end, layer)
        except ValueError as ex:
            self.say(str(ex), err=True)
            return None
        self.say(f"Merged as layer “{m['layer']}”: the final EXR "
                 f"carries {m['layer']}.R/G/B beside the main image.")
        self.sel = m["id"]
        self.redraw()
        return m

    def name_layer(self, nid):
        n = node(self.script, nid)
        v = self.ask_layer(n.get("layer") or "layer")
        if v is not None:
            n["layer"] = v
            self.redraw()

    def connect(self, a, b, port="in", quiet=False):
        try:
            added = connect(self.script, a, b, port)
        except ValueError as ex:
            self.say(str(ex), err=True)
            return False
        if added and not quiet:
            self.say("A movie was wired into a node that works on frames — "
                     "a MOV → EXR node was added in between.")
        self.redraw()
        return True

    def delete_edge(self, e):
        """Any wire can go. What it fed is left waiting for a new one:
        drag another node's right dot onto it."""
        disconnect(self.script, e[0], e[1], _port(e))
        self.sel_edge = None
        out = the(self.script, "output")
        if source_of(self.script, out["id"]) is None:
            self.say("Nothing reaches the OUTPUT now \u2014 drag a node's "
                     "right dot onto the OUTPUT block.", err=True)
        else:
            self.say("Connection removed. Drag from a right dot onto a node "
                     "(or the OUTPUT) to wire it again.")
        self.redraw()

    def delete_node(self, nid):
        n = node(self.script, nid)
        if n is None or n["type"] in ("input", "output"):
            return self.say("The Input and the Output stay.", err=True)
        if self.sel == nid:
            self.sel = None
        remove_node(self.script, nid)
        self.status.pop(nid, None)
        self.redraw()

    def delete_selected(self):
        if self.sel_edge:
            return self.delete_edge(self.sel_edge)
        if self.sel:
            return self.delete_node(self.sel)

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

    def choose_input(self, movie=True):
        if movie:
            p = filedialog.askopenfilename(
                title="Movie for the Input",
                filetypes=[("Movies", " ".join("*" + e for e in MOVIE_EXTS)),
                           ("All files", "*")])
        else:
            p = filedialog.askdirectory(title="Frame folder for the Input")
        if p:
            self.set_input(p)

    def set_input(self, path):
        the(self.script, "input")["path"] = path
        if enforce_converters(self.script):
            self.say("That is a movie — a MOV → EXR node was added "
                     "after the Input.")
        self._loaded_preview.clear()
        self.redraw()

    def choose_output(self):
        p = filedialog.askdirectory(
            title="Folder for the script's output (the frames go straight in)")
        if p:
            self.set_node(the(self.script, "output")["id"], path=p)

    def name_output(self):
        from tkinter import simpledialog
        n = the(self.script, "output")
        v = simpledialog.askstring(
            "Output name", "Files are written as NAME.####.exr, in a folder "
            "NAME_v## unless you chose one:",
            initialvalue=n.get("name") or OUT_NAME, parent=self.app)
        if v is not None:
            v = "".join(c for c in v.strip() if c.isalnum() or c in "_-")
            self.set_node(n["id"], name=v or None)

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
            self.say(f"{_LABEL[n['type']]} \u2014 its settings are on the left "
                     "and belong to this node.")
        elif n["type"] == "merge":
            self.say(f"EXR Merge — the branch wired in from below becomes "
                     f"the layer “{n.get('layer')}” of the stream "
                     "passing through. Double-click to rename the layer.")
        elif n["type"] == "output":
            self.say("Output — the script's one result folder. "
                     "Double-click to choose where; right-click for its name "
                     "and whether the modules' own folders are kept.")
        else:
            self.say("Input — double-click to choose a movie or a "
                     "frame folder.")
        self.redraw()

    def show_tool(self, key):
        self.stash()
        self.sel = None
        self.app.show(key)
        self.say("Click a node to go back to its settings.")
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
            out = the(self.script, "output")
            if ok and out and outputs.get(out["id"]):
                last = outputs[out["id"]]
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
