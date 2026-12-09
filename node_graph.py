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
import re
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
    ("sam",       "SAM 3",              "sam"),
    ("samshot",   "SAM 3 – Shot",       "sam"),
    ("smudge",    "Paint Studio",       "smudge"),
    ("depth",     "Z Depth",            None),
    ("normals",   "Normals",            None),
    ("motionblur", "AdjustMotionBlur",  None),
    ("retime",    "Retime",             None),
    ("exrselect", "EXR Select",         None),
    ("ofx",       "OpenFX",             None),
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
# made on the way are removed -- no StudioToolbox/EXPAND_v02 beside
# StudioToolbox/Lens_Studio_v01 beside EXR left to pick through.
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

# Hand work that belongs to ONE shot: Paint Studio's strokes, and the
# markers an artist cleared in Fix Missing Frames. It never goes into
# the script (a script is procedural, the same for every shot); it is
# saved as a work file under the shot (shot_tracker.work_file) and
# picked up again whenever the script runs on that shot. A shot with no
# work file runs automatically: Fix Missing Frames scans for itself,
# Paint Studio passes the frames on untouched.
SHOT_SPECIFIC = {"smudge": "paint", "fixframes": "fixframes",
                 "samshot": "sam"}
# SAM 3 comes as two nodes on the one module. "SAM 3" is told what to
# find in words only: it is procedural, runs on every shot, and shows
# no tools for placing points or boxes. "SAM 3 - Shot" has those tools
# (and the words): what is placed is one shot's work, saved under the
# shot, and the node is bypassed while Shot Mode is off.
SAM_TYPES = ("sam", "samshot")
# Of those, the ones that are ONLY hand work -- nothing to do on a shot
# nobody has worked on. They are drawn red, so it is plain on sight
# that the node is about one shot. (Fix Missing Frames scans by itself
# and only its hand-cleared markers are per shot, so it is not red.)
SHOT_ONLY = ("smudge", "samshot")
def is_bypassed(n, shot_mode=True):
    """Does this node pass its frames straight through? Bypassed by
    hand (D, or right-click), or a shot-only node (Paint, SAM 3 - Shot:
    work done on one shot) while Shot Mode is off."""
    if n is None or n.get("type") in ("input", "output", "merge"):
        return False
    if n.get("bypass"):
        return True
    return not shot_mode and n.get("type") in SHOT_ONLY


NODE_CACHED = "#3F9A52"       # green box: the node's result is cached
NODE_UNCACHED = "#BDBDBD"     # light grey box: not cached
NODE_SELECTED = "#E6C229"     # yellow box: the node that is open
COL_SHOT = "#E0584F"          # red text / outline of a shot-only node
COL_SHOT_FILL = "#2A1414"
SHOT_NOTE = "this shot only"
# Settings of a module the Batch engine does not know: its tk.Variable
# prefixes, so the node carries them like any other node's.
EXTRA_PREFIXES = {"sam": ("sam",)}

# Colour is managed at the two ends only. The Input says what the
# footage IS; it is converted once to the working space, every node
# between works in that one space (each module's own Input colour is
# held at Auto -- it reads the folder's tag -- and its Output colour at
# Same as input; a module that sends frames to an AI model encodes
# them for the model and brings the result back to the working space
# itself); the Output converts to what is to be delivered.
WORKING_CS = "acescg"                    # ACEScg: linear, AP1, float
OUT_SAME = "Same as the input"
WORK_NAME = "WORK"                       # StudioToolbox/WORK_vNN: the Input in ACEScg
# module -> (its Input colour variable, its Output colour variable)
CS_VARS = {"fixframes": ("ff_cs_var", "ff_cs_out_var"),
           "upstudio": ("ups_in_var", "ups_cs_out_var"),
           "detail": ("det_in_var", "det_cs_out_var"),
           "upscale": ("usc_in_var", "usc_cs_out_var"),
           "organic": ("organic_cs_var", "organic_cs_out_var"),
           "sam": ("sam_in_var", "sam_cs_out_var"),
           "smudge": ("sm_in_var", "sm_cs_out_var"),
           "exr": ("exr_csp_var", "exr_out_var")}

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
                edges.extend([src, o[1]] + list(o[2:]) for o in outs
                             if o[1] != nid)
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
    if node(script, after_id) is None \
            or node(script, after_id)["type"] == "output":
        raise ValueError("Nothing can be added after the Output.")
    if ntype in ("input", "output"):
        raise ValueError("There is one Input and one Output.")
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
    if node(script, from_id) is None \
            or node(script, from_id)["type"] == "output":
        raise ValueError("Nothing can branch from the Output.")
    if ntype in ("input", "output"):
        raise ValueError("There is one Input and one Output.")
    n = add_node(script, ntype, **extra)
    script["edges"].append([from_id, n["id"]])
    enforce_converters(script)
    return n


def merge_back(script, branch_end, layer="layer"):
    """Bring a branch back: an EXR Merge goes onto the stream the
    branch left -- at the end of that stream, just before whatever it
    reaches last -- with the branch on its layer input."""
    be = node(script, branch_end)
    if be is None or be["type"] in ("input", "output"):
        raise ValueError("That is not a node on a branch.")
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
    nxt = main_target_of(script, tail)
    if nxt and is_upstream(script, nxt, branch_end):
        # The merge would sit above the very node it takes its layer from.
        raise ValueError("That node is on the stream itself, not on a branch.")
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
    # Islands (streams cut off from the Input): a row each, at the
    # bottom, each started from its own first node -- started part-way
    # along, a stream would be split over two rows.
    heads = [n["id"] for n in script["nodes"]
             if source_of(script, n["id"]) is None]
    for nid in heads + [n["id"] for n in script["nodes"]]:
        if nid not in row:
            r2 = next_row[0]
            next_row[0] += 1
            walk(nid, r2)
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
    if source_of(script, out["id"]) is None and script.get("version", 1) < 2:
        # An older script had no fixed Output: join the new one to the
        # end of the Input's stream. (A version-2 script whose Output
        # is unwired was saved that way, and is left that way.)
        tail = the(script, "input")["id"]
        seen = set()
        while main_target_of(script, tail) and tail not in seen:
            seen.add(tail)
            tail = main_target_of(script, tail)
        if tail != out["id"]:
            script["edges"].append([tail, out["id"]])
    script["version"] = 2
    return script


def check(script, input_override=None, upto=None):
    """Problems that stop a run, as a list of sentences (empty = ok).
    `upto`: only the nodes that feed that node (and it) are to run."""
    probs = []
    inp, out = the(script, "input"), the(script, "output")
    if inp is None or out is None:
        return ["The script has no Input or no Output."]
    p = input_override or inp.get("path")
    if not p:
        probs.append("Choose a shot, a movie or a frame folder for the Input.")
    elif not os.path.exists(p):
        probs.append(f"Input not found: {p}")
    ordered = order(script)
    if upto:
        if upto not in ordered:
            probs.append("That node is not connected to the Input.")
        ordered = [i for i in ordered if is_upstream(script, i, upto)]
    elif out["id"] not in ordered:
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


def make_preview_movie(app, folder, dst, fps=24.0, key=None, log=None,
                       max_width=1920, span=None):
    """A review movie of a frame folder: H.264, Rec.709-for-the-screen,
    at most `max_width` wide. The frames are read as `key` (default:
    the folder's own colour tag) and shown the way the viewers show
    them. Returns dst."""
    import subprocess
    import numpy as np
    from PIL import Image
    names = frame_files(folder)
    if span:                                  # (lo, hi): those frames only
        names = names[int(span[0]):int(span[1])]
    if not names:
        raise RuntimeError("no frames to make a movie from")
    if key is None:
        try:
            key = app._resolve_input_colour(app.CS_AUTO, folder,
                                            frame_files(folder))[0]
        except Exception:
            key = "linear"

    def picture(f):
        a = np.asarray(app._ups_raw_float(os.path.join(folder, f)),
                       np.float32)[:, :, :3]
        lin = app._cs_to_lin709(np.nan_to_num(a), key)
        return np.ascontiguousarray(app._organic_linear_to_display(lin))
    first = picture(names[0])
    h, w = first.shape[:2]
    scale = min(1.0, float(max_width) / w)
    tw, th = max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    try:
        fps = float(fps) or 24.0
    except Exception:
        fps = 24.0
    last = ""
    for codec in (["-c:v", "libx264", "-crf", "18", "-preset", "medium"],
                  ["-c:v", "mpeg4", "-q:v", "3"]):   # (an ffmpeg without x264)
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{tw}x{th}", "-r", f"{fps:g}",
               "-i", "-"] + codec + [
               "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
               "-color_trc", "bt709", "-colorspace", "bt709",
               "-movflags", "+faststart", dst]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        try:
            for i, f in enumerate(names):
                img = first if i == 0 else picture(f)
                if img.shape[1] != tw or img.shape[0] != th:
                    img = np.asarray(Image.fromarray(img).resize(
                        (tw, th), Image.LANCZOS))
                p.stdin.write(np.ascontiguousarray(img, np.uint8).tobytes())
            p.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        last = (p.stderr.read() or b"").decode("utf-8", "replace")[-300:]
        if p.wait() == 0 and os.path.exists(dst) and os.path.getsize(dst):
            if log:
                log(f"  \u2713 preview movie: {dst}")
            return dst
    raise RuntimeError("ffmpeg could not write the movie: " + last.strip())


def input_numbers(root_input, info=None):
    """The frame numbers of what a run read, for its result to carry:
    a frame folder's own (951, 952 ...); for a movie, ShotGrid's head
    in (or cut in) as the first -- `info`: shot_info(). None when
    neither says."""
    p = str(root_input or "")
    if os.path.isdir(p):
        names = frame_files(p)
        nums = [frame_number(f, i) for i, f in enumerate(names)]
        if nums and len(set(nums)) == len(nums):
            return nums
        return None
    for k in ("sg_head_in", "sg_cut_in"):
        try:
            return [int((info or {}).get(k))]
        except Exception:
            pass
    return None


def collect_output(app, final_dir, out_dir, name=OUT_NAME, layers=(),
                   move=True, log=None, convert=None, half=None,
                   numbers=None):
    """The last node's frames into `out_dir` as <name>.####.<ext>.
    `layers`: [(layer name, folder)] -- each folder's frames are added
    to the matching final EXR as <layer>.R/G/B, every channel the final
    frame already has kept (App._organic_write_layered). A layer whose
    frames do not line up (count or size) is left out, with a note.
    Whatever else sits in the final folder (the colourspace note, a
    Rec.709 preview movie) comes along. `convert`: (from key, to key)
    -- the frames leave the working space for the delivery space on
    the way out (EXR only; `half` as recolour_frame). `numbers`: the
    frame numbers to write (one per frame, or just the first one) --
    the modules count their own output from 1, the result is numbered
    like what was read. Returns out_dir."""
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
        if numbers and len(numbers) == len(frames):
            num = int(numbers[i])
        elif numbers:
            num = int(numbers[0]) + i
        else:
            num = frame_number(f, i)
        dst = os.path.join(out_dir, f"{name}.{num:04d}{ext}")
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
        if convert and ext == ".exr" and (convert[0] != convert[1]
                                          or half is not None):
            recolour_frame(app, cur, dst + ".cs.tmp", convert[0], convert[1],
                           half=half)
            if cur != src:
                os.remove(cur)
            os.replace(dst + ".cs.tmp", dst)
            if move:
                os.remove(src)
        elif cur != src:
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
    if convert and convert[0] != convert[1]:
        app._adw_write_colorspace(out_dir, *app._cs_sidecar(convert[1]))
        say(f"  colour: {app._cs_name(convert[0])} \u2192 "
            f"{app._cs_name(convert[1])}")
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
            if os.path.basename(parent) in ("StudioToolbox", "ADW") \
                    and not os.listdir(parent):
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
    for pre in tuple(app._pipeline_prefixes(module)) \
            + EXTRA_PREFIXES.get(module, ()):
        v.update(app._project_collect_vars(pre))
    # The module's own colour controls are not the node's to keep: the
    # graph holds them (force_working_colour).
    for name in CS_VARS.get(module, ()):
        for key in (name, name[:-4] if name.endswith("_var") else name):
            v.pop(key, None)
    d = {"vars": v}
    st = app._pipeline_state_collect(module)
    if st:
        d["state"] = st
    return d


def apply_settings(app, module, settings, raw=False):
    """A node's settings into its module's tab. Only what differs is
    set: setting a variable runs everything that watches it, and some
    of those reload the clip or repaint the viewer -- opening a node
    whose settings are already showing does nothing at all."""
    if settings:
        restore_changed(app, settings.get("vars") or {})
        state = settings.get("state") or {}
        try:
            same = state == app._pipeline_state_collect(module)
        except Exception:
            same = False
        if not same:
            app._pipeline_state_apply(module, state)
    force_working_colour(app, module, raw=raw)


def restore_changed(app, data):
    """_project_restore_vars, skipping the variables already at their
    value."""
    try:
        types = app._project_var_types()
    except Exception:
        return app._project_restore_vars(data)
    for name, value in (data or {}).items():
        var = getattr(app, name, None)
        if not isinstance(var, types):
            continue
        try:
            if var.get() == value:
                continue
        except Exception:
            pass
        try:
            var.set(value)
        except Exception:
            pass


def force_working_colour(app, module, raw=False):
    """Hold a module's own colour controls where the graph needs them:
    Input colour Auto (the folder's tag says ACEScg), Output colour Same
    as input. MOV -> EXR is the one that converts: it reads the movie
    as the Input node says and writes the working space. Set only when
    different -- some of these reload the sequence when they change.

    `raw`: the module is being shown the Input's own files, not yet
    converted (a node opened to look at, before anything has run). It
    then reads them as the Input node says, so the picture is the one
    the Input shows -- not whatever Auto would guess for that folder."""
    pair = CS_VARS.get(module)
    if not pair:
        return
    auto = getattr(app, "CS_AUTO", "Auto")
    same = getattr(app, "CS_SAME", "Same as input")
    want_in, want_out = auto, same
    if raw and module != "exr":
        want_in = getattr(app, "_ng_in_colour", None) or auto
    if module == "exr":
        # an SDR movie is held to black..white as it is converted, so
        # no node downstream takes codec overshoot for an HDR plate
        app.m2e_legal_sdr = True
        want_in = getattr(app, "_ng_in_colour", None) or auto
        want_out = (getattr(app, "CS_NAMES", {}) or {}).get(WORKING_CS)
    for name, want in zip(pair, (want_in, want_out)):
        var = getattr(app, name, None)
        if var is None or want is None:
            continue
        try:
            if var.get() != want:
                var.set(want)
        except Exception:
            pass


def cs_key(app, choice):
    """A colour choice's text as the app's short key, or None for
    Auto / Same / nothing."""
    try:
        k = app._cs_key(choice or "")
    except Exception:
        return None
    return k if k in getattr(app, "CS_KEYS", ()) else None


def recolour_frame(app, src, dst, src_key, dst_key, half=None):
    """One frame from colourspace `src_key` to `dst_key`, written as an
    EXR tagged for what it now holds. Every channel comes along: R, G,
    B and each <layer>.R/G/B are converted, everything else (alpha,
    mattes, masks) is copied as data. `half`: None keeps the source's
    precision (32-bit float stays 32-bit)."""
    import numpy as np
    with open(src, "rb") as fh:                   # by content, not by name:
        is_exr = fh.read(4) == b"\x76\x2f\x31\x01"  # a part-built frame is *.tmp
    if not is_exr:
        rgb = app._cs_convert(app._ups_raw_float(src), src_key, dst_key)
        app._exr_write_planes(dst, {c: rgb[:, :, i] for i, c in enumerate("RGB")},
                              half=True if half is None else half, tag=dst_key)
        return dst
    import OpenEXR, Imath
    f = OpenEXR.InputFile(src)
    try:
        hdr = f.header()
        dw = hdr["dataWindow"]
        w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        chans = hdr["channels"]
        fl = Imath.PixelType(Imath.PixelType.FLOAT)
        planes = {c: np.frombuffer(f.channel(c, fl), np.float32).reshape(h, w).copy()
                  for c in chans}
        if half is None:
            half = not any("FLOAT" in str(chans[c].type).upper()
                           for c in ("R", "G", "B") if c in chans)
        pa = hdr.get("pixelAspectRatio")
    finally:
        f.close()
    groups = {""} | {c.rsplit(".", 1)[0] for c in planes if "." in c}
    for g in sorted(groups):
        names = [(g + "." if g else "") + c for c in "RGB"]
        if all(n in planes for n in names):
            out = app._cs_convert(np.dstack([planes[n] for n in names]),
                                  src_key, dst_key)
            for i, n in enumerate(names):
                planes[n] = np.ascontiguousarray(out[:, :, i])
    app._exr_write_planes(dst, planes, half=half, tag=dst_key,
                          pixel_aspect=float(pa) if pa else None)
    return dst


def to_working(app, folder, src_key, out_dir, log=None):
    """A frame folder into the working space: out_dir gets one EXR per
    frame (same names), tagged ACEScg so every node's Auto reads it
    right. Returns out_dir."""
    frames = frame_files(folder)
    if not frames:
        raise RuntimeError(f"no frames in {folder}")
    os.makedirs(out_dir, exist_ok=True)
    for f in frames:
        recolour_frame(app, os.path.join(folder, f),
                       os.path.join(out_dir, os.path.splitext(f)[0] + ".exr"),
                       src_key, WORKING_CS)
    app._adw_write_colorspace(out_dir, *app._cs_sidecar(WORKING_CS))
    if log:
        log(f"  {len(frames)} frame(s): {app._cs_name(src_key)} \u2192 "
            f"{app._cs_name(WORKING_CS)}")
    return out_dir


def _start_input_key(app, st, n, p):
    """What _start_input works out, without converting (a cached
    working copy is being used)."""
    choice = n.get("colour") or getattr(app, "CS_AUTO", "Auto")
    app._ng_in_colour = choice
    st["in_key"] = None
    if hasattr(app, "_resolve_input_colour"):
        _open_session(st, p)
    if os.path.isdir(p) and hasattr(app, "_resolve_input_colour"):
        names = frame_files(p)
        if names:
            st["in_key"] = app._resolve_input_colour(choice, p, names)[0]


def _start_input(app, st, n, p):
    """The Input of a run: staged into the cache, in the working space.
    A frame folder already tagged as the working space is linked there
    frame by frame (no copy); any other is converted; a movie is linked
    and left for its MOV -> EXR node, which is told to convert. From
    here on every module writes inside the cache, never beside the
    footage. Returns True when a conversion was started (to be waited
    for); otherwise st["staged"] is what the nodes are handed."""
    import shutil
    import threading
    choice = n.get("colour") or getattr(app, "CS_AUTO", "Auto")
    app._ng_in_colour = choice
    st["in_key"] = None
    if not hasattr(app, "_resolve_input_colour"):
        return False                          # (a stand-in app, in tests)
    _open_session(st, p)
    session = st["session"]
    if os.path.isfile(p):
        link = os.path.join(session, os.path.basename(p))
        _link(p, link)
        st["staged"] = link
        return False
    if st.get("frames"):
        lo, hi = st["frames"]
        app._pipeline_log(f"  frames {lo + 1}\u2013{hi} only "
                          f"({hi - lo} of {len(frame_files(p))})")
        p = link_frames(app, p, os.path.join(session, "pick"), st["frames"])
    names = frame_files(p)
    if not names:
        return False
    key, why, _hdr = app._resolve_input_colour(choice, p, names)
    st["in_key"] = key
    app._pipeline_log(f"  input colour: {app._cs_name(key)}"
                      + (f" ({why})" if why else ""))
    out_dir = os.path.join(session, "input")
    shutil.rmtree(out_dir, ignore_errors=True)        # (stale: being redone)
    if key == WORKING_CS and app._cs_tagged_key(p) == WORKING_CS \
            and all(f.lower().endswith(".exr") for f in names):
        # already what the nodes work in: no copy, a folder of links
        os.makedirs(out_dir, exist_ok=True)
        for f in names:
            _link(os.path.join(p, f), os.path.join(out_dir, f))
        app._adw_write_colorspace(out_dir, *app._cs_sidecar(WORKING_CS))
        st["staged"] = out_dir
        return False
    box = {"out": None}

    def work():
        try:
            box["out"] = to_working(app, p, key, out_dir, _thread_log(st))
        except Exception as ex:
            st["out_err"] = f"could not convert the input: {ex}"
    t = threading.Thread(target=work, daemon=True)
    t.start()
    st["busy"] = t.is_alive

    def result():
        if st.get("out_err"):
            raise RuntimeError(st["out_err"])
        return box["out"]
    st["result"] = result
    return True


def _open_session(st, p):
    """This run's place in the cache. With a cache to keep results in
    (a run from the window on one input) it is the input's own folder,
    kept; otherwise (many shots, no window) one of the run's own, that
    goes when the run ends."""
    if st.get("session"):
        return st["session"]
    cache = st.get("cache")
    keep = cache is not None
    root = getattr(cache, "root", None) or cache_root(st.get("cfg"))
    st["session"] = session_dir(root, p, tmp=not keep)
    st["keep"] = keep
    if st.get("frames"):
        # A run on a few frames has a folder of its own beside the
        # input's. A frame folder is cut down to those frames at once
        # (the whole run lives there); a movie is converted whole, in
        # the input's folder, and cut down after.
        st["wsession"] = st["session"] + window_tag(st["frames"])
        os.makedirs(st["wsession"], exist_ok=True)
        if os.path.isdir(p):
            st["session"] = st["wsession"]
    os.makedirs(st["session"], exist_ok=True)
    try:
        os.utime(st["session"], None)             # in use: not to be pruned
    except Exception:
        pass
    return st["session"]


def _remember(st, nid, out):
    """Note a node's result in the cache (a run that keeps them)."""
    cache = st.get("cache")
    if cache is None or not out:
        return
    try:
        if hasattr(cache, "put"):
            cache.put(nid, _sig(st, nid), out)
        else:
            cache[nid] = {"sig": _sig(st, nid), "path": out,
                          "made": out in st["made"]}
    except Exception:
        pass


# ══ running a script ═════════════════════════════════════════════════

# ── a shot's hand work, on disk ──────────────────────────────────────

def save_ff_work(folder, faults, n_frames=None):
    """Fix Missing Frames markers as a shot's work file."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "markers.json"), "w", encoding="utf-8") as fh:
        json.dump({"kind": "fixframes", "frames": n_frames,
                   "faults": [dict({"kind": f["kind"], "first": int(f["first"]),
                                    "last": int(f["last"])},
                                   **({} if f.get("on", True) else {"on": False}))
                              for f in faults]},
                  fh, indent=1)
    return folder


def load_ff_work(folder):
    """The saved markers, or None when the shot has no work file."""
    try:
        with open(os.path.join(folder, "markers.json"), encoding="utf-8") as fh:
            d = json.load(fh)
        return [dict(f) for f in d.get("faults", [])]
    except Exception:
        return None


def paint_signature(edits):
    """A cheap fingerprint of painted frames (App.sm_edits values are
    numpy arrays painted IN PLACE, so identity says nothing): which
    frames, and a coarse sum of each image and mask."""
    out = []
    for idx, (img, mask) in sorted(edits.items()):
        if img is None:
            continue
        out.append((int(idx), round(float(img[::8, ::8].sum()), 3),
                    round(float(mask[::8, ::8].sum()), 3) if mask is not None else 0))
    return tuple(out)


def save_paint_work(folder, edits, n_frames=None):
    """Paint Studio's painted frames (App.sm_edits: frame index ->
    (float32 RGB image or None, float32 mask or None)) as a shot's work
    file: one compressed .npz per painted frame, exactly the arrays the
    tab holds, and an index."""
    import numpy as np
    os.makedirs(folder, exist_ok=True)
    for f in os.listdir(folder):                     # a re-save replaces
        if f.startswith("frame_"):
            os.remove(os.path.join(folder, f))
    saved = []
    for idx, (img, mask) in sorted(edits.items()):
        if img is None:
            continue
        arrays = {"img": np.asarray(img, np.float32)}
        if mask is not None:
            arrays["mask"] = np.asarray(mask, np.float32)
        np.savez_compressed(os.path.join(folder, f"frame_{int(idx):05d}.npz"),
                            **arrays)
        saved.append(int(idx))
    with open(os.path.join(folder, "paint.json"), "w", encoding="utf-8") as fh:
        json.dump({"kind": "paint", "frames": n_frames, "painted": saved},
                  fh, indent=1)
    return folder


def load_paint_work(folder):
    """{frame index: (image, mask)} from a work file, or None."""
    import numpy as np
    try:
        with open(os.path.join(folder, "paint.json"), encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        return None
    out = {}
    for idx in d.get("painted", []):
        p = os.path.join(folder, f"frame_{int(idx):05d}.npz")
        if not os.path.isfile(p):
            continue
        with np.load(p) as z:
            out[int(idx)] = (z["img"].astype(np.float32),
                             z["mask"].astype(np.float32) if "mask" in z else None)
    return out


def sam_objects_clean(objects):
    """SAM 3's objects as plain data: the clicks, box, text prompt and
    matte settings of each, without the preview images the tab caches
    on them (keys starting with "_")."""
    out = []
    for o in objects or []:
        d = {k: v for k, v in o.items() if not str(k).startswith("_")}
        d["points"] = [[float(x), float(y), int(l)] for x, y, l in o.get("points") or []]
        d["bbox"] = [float(v) for v in o["bbox"]] if o.get("bbox") else None
        out.append(d)
    return out


def sam_has_prompts(objects):
    """True when anything was placed or typed for any object."""
    return any(o.get("points") or o.get("bbox")
               or str(o.get("text_prompt") or "").strip() for o in objects or [])


def sam_signature(objects, active=0, frame=0):
    return json.dumps([sam_objects_clean(objects), int(active or 0),
                       int(frame or 0)], sort_keys=True, default=str)


def save_sam_work(folder, objects, active=0, frame=0, n_frames=None):
    """SAM 3's prompts as a shot's work file: every object's include /
    exclude clicks, box, text prompt and matte settings, and the frame
    they were placed on (tracking starts there)."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "sam.json"), "w", encoding="utf-8") as fh:
        json.dump({"kind": "sam", "frames": n_frames, "frame": int(frame or 0),
                   "active": int(active or 0),
                   "objects": sam_objects_clean(objects)}, fh, indent=1)
    return folder


def load_sam_work(folder):
    """{"objects", "active", "frame"} from a work file, or None."""
    try:
        with open(os.path.join(folder, "sam.json"), encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        return None
    objs = [dict(o) for o in d.get("objects") or []]
    if not objs:
        return None
    for o in objs:
        o["points"] = [tuple(p) for p in o.get("points") or []]
        o["bbox"] = tuple(o["bbox"]) if o.get("bbox") else None
    return {"objects": objs,
            "active": min(max(0, int(d.get("active") or 0)), len(objs) - 1),
            "frame": max(0, int(d.get("frame") or 0))}


def apply_sam_work(app, work, show=False):
    """Saved prompts into the SAM 3 tab: the objects, the active one's
    sliders and text (the tab reads those from its controls when it
    runs, not from the object), and the frame the prompts belong to."""
    app.sam_objects = work["objects"]
    app.sam_active_obj = work["active"]
    obj = app.sam_objects[app.sam_active_obj]
    for key, var_name, default in getattr(app, "_SAM_OBJ_VARS", ()):
        var = getattr(app, var_name, None)
        if var is not None:
            try:
                var.set(obj.get(key, default))
            except Exception:
                pass
    for var_name, key, default in (("sam_text_var", "text_prompt", ""),
                                   ("sam_track_var", "frame_link", True)):
        var = getattr(app, var_name, None)
        if var is not None:
            var.set(obj.get(key, default))
    frames = getattr(app, "sam_frames", None) or []
    cb = getattr(app, "sam_frame_cb", None)
    idx = min(work.get("frame", 0), max(0, len(frames) - 1))
    if cb is not None and frames:
        try:
            cb.current(idx)
            if show:
                app._sam_load_frame(os.path.join(app.sam_folder, frames[idx]))
        except Exception:
            pass
    if show:
        for fn in ("_sam_rebuild_tabs", "_sam_redraw"):
            try:
                getattr(app, fn)()
            except Exception:
                pass


def work_stamp(folder):
    """When a shot's work files were last written (part of what makes
    a cached result still good)."""
    out = []
    for f in ("markers.json", "paint.json", "sam.json"):
        try:
            out.append([f, round(os.path.getmtime(os.path.join(folder, f)), 3)])
        except Exception:
            pass
    return out


# ══ the cache ════════════════════════════════════════════════════════
# The nodes run one after another, each on what the one before it
# made. None of those steps is a deliverable: only the Output writes
# beside the footage. Everything in between lives in the cache -- one
# folder per input, away from the footage -- so that a node's result
# can be looked at (Run to Selected), a node changed and only it run
# again, and nothing is left to tidy beside the plates.
#
#   <cache>/<input id>/input            the Input in the working space
#   <cache>/<input id>/<movie>          (a movie input: a link to it)
#   <cache>/<input id>/EXR              MOV -> EXR's frames
#   <cache>/<input id>/StudioToolbox/…  each module's result
#   <cache>/index.json                  fingerprint -> folder
#
# A result is good for as long as its fingerprint (node_signature) is
# unchanged; the index is kept on disk, so what was cached yesterday
# is still cached today. A run over many shots, and a run without the
# window, use a folder of their own and remove it when they finish.
CACHE_DIR = os.path.expanduser("~/.ai_toolbox/cache")
CACHE_RULES = 3          # raise when a node starts writing different values
#                          (3: Lens / Expansion no longer stop at 22 / 80 frames)
CACHE_DAYS = 7                    # an input's folder untouched this long is dropped


def input_format(path):
    """What the Input is, in two pieces: a short name ("EXR", "MOV",
    "PNG", "EXR + PNG"; "" when the path is not there) and a line
    about it ("Image sequence \u2014 48 frames.")."""
    p = str(path or "")
    if os.path.isdir(p):
        names = frame_files(p)
        count = {}
        for f in names:
            e = os.path.splitext(f)[1].lstrip(".").upper() or "?"
            count[e] = count.get(e, 0) + 1
        kinds = sorted(count, key=lambda e: -count[e])
        if not kinds:
            return "no frames", "This folder holds no image frames."
        return (" + ".join(kinds),
                f"Image sequence \u2014 {len(names)} frame(s).")
    if os.path.isfile(p):
        e = os.path.splitext(p)[1].lstrip(".").upper() or "file"
        return e, "Movie file."
    return "", ""


# ── a run on a few frames ───────────────────────────────────────────
# Run to Selected renders the frames around the playhead, not the whole
# shot: FRAME_PAD each side. A model that cannot work on so few widens
# the span to its own floor; work keyed to the whole clip's frames by
# hand (SAM 3 points, Fix Missing Frames markers) runs on every frame.
# Render / Run to Selected works on the ONE frame the playhead is on.
# Only a node that cannot give a proper result from one frame widens
# that (min_frames) -- and then by as little as it can; the whole shot
# is for Run Chain and Run on shots.
FRAME_PAD = 0
SAM_MIN = 3          # SAM 3 follows its subject from frame to frame
MOTIONBLUR_MIN = 3   # the frame and one either side, to blur between
MODEL_MIN_FRAMES = {"topaz": 17, "seedvr": 17, "flashvsr": 17}   # video models
# Models that are given the whole shot, heads and tails too: Wan inpaint
# generates no fewer than 81 frames and reads the motion around every
# one, so a node running it gets every frame up to it.
WHOLE_SHOT_MODELS = {"wan_vace": "Wan inpaint"}


def whole_shot_model(n):
    """The name of a selected model that needs the whole shot, or ""."""
    models = ((n.get("settings") or {}).get("state") or {}).get("models") or {}
    if isinstance(models, dict):
        for m, on in models.items():
            if on and m in WHOLE_SHOT_MODELS:
                return WHOLE_SHOT_MODELS[m]
    return ""
FIXFRAMES_MIN = 25                      # a fault is judged against its neighbours
DEPTH_MIN = 32       # Video Depth Anything reads 32 frames at a time


def min_frames(n):
    """The fewest frames this node can sensibly be run on."""
    t = n.get("type")
    if t == "fixframes":
        return FIXFRAMES_MIN
    if t == "depth":
        st = ((n.get("settings") or {}).get("depth") or {})
        return 1 if st.get("temporal") == "off" else DEPTH_MIN
    if t == "sam":
        return SAM_MIN
    if t == "motionblur":
        # the shutter's reach either side of the frame, in whole frames
        try:
            deg = float(((n.get("settings") or {}).get("motionblur")
                         or {}).get("shutter", 180))
        except (TypeError, ValueError):
            deg = 180.0
        import math
        return max(MOTIONBLUR_MIN, 2 * int(math.ceil(deg / 720.0)) + 1)
    models = ((n.get("settings") or {}).get("state") or {}).get("models") or {}
    need = 1
    if isinstance(models, dict):
        for m, on in models.items():
            if on:
                need = max(need, MODEL_MIN_FRAMES.get(m, 1))
    return need


def run_window(script, nid, frame, count, shot_mode=True, pad=FRAME_PAD,
               whole=lambda n: False):
    """The frames a Run to Selected at `frame` (index into the Input's
    `count` frames) renders: ((lo, hi) -- hi not included -- , why), or
    (None, why) for every frame. `whole(n)`: a node that must see the
    whole clip (it has hand work saved against the clip's frames)."""
    if not count or count <= 0:
        return None, "the Input's length is not known"
    need, why = 2 * int(pad) + 1, ""
    for i in order(script):
        if not is_upstream(script, i, nid):
            continue
        n = node(script, i)
        if n is None or is_bypassed(n, shot_mode):
            continue
        if n["type"] == "samshot" or whole(n):
            return None, (f"{_LABEL[n['type']]} works on the whole clip "
                          "(its marks are placed on the clip's own frames)")
        if n["type"] == "retime":
            return None, ("Retime changes the clip's length, so it is "
                          "given the whole clip")
        if whole_shot_model(n):
            return None, (f"{whole_shot_model(n)} in {_LABEL[n['type']]} "
                          "is given the whole shot, heads and tails too")
        m = min_frames(n)
        if m > need:
            need, why = m, f"{_LABEL[n['type']]} needs at least {m} frames"
    if need >= count:
        return None, why or "the shot is no longer than that"
    lo = max(0, min(int(frame) - need // 2, count - need))
    return (lo, lo + need), why


def window_tag(window):
    return f".f{int(window[0])}-{int(window[1])}" if window else ""


_WINDOW_RE = re.compile(r"\.f(\d+)-(\d+)(?:\.run\d+)?(?:[\\/]|$)")


def window_of_path(path):
    """(lo, hi) when a cache path belongs to a run on a few frames."""
    m = _WINDOW_RE.search(str(path or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def windows_on_disk(root, input_path):
    """The frame spans this input has results for in the cache."""
    base = os.path.basename(session_dir(root, input_path))
    out = []
    try:
        for d in os.listdir(root):
            if d.startswith(base + ".f"):
                w = window_of_path(d)
                if w and w not in out:
                    out.append(w)
    except Exception:
        pass
    return out


def link_frames(app, src, dst, window=None):
    """A folder of links to `src`'s frames (those of `window` only),
    with its colour note. Returns dst."""
    import shutil
    names = frame_files(src)
    if window:
        names = names[int(window[0]):int(window[1])]
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst, exist_ok=True)
    for f in names:
        _link(os.path.join(src, f), os.path.join(dst, f))
    side = getattr(app, "ADW_CS_SIDECAR", None)
    if side and os.path.isfile(os.path.join(src, side)):
        try:
            shutil.copy2(os.path.join(src, side), os.path.join(dst, side))
        except Exception:
            pass
    return dst


def cache_root(cfg=None):
    d = str((cfg or {}).get("cache_dir") or "").strip()
    return os.path.abspath(os.path.expanduser(d)) if d else CACHE_DIR


def session_dir(root, input_path, tmp=False):
    """The cache folder of one input. `tmp`: a run's own, removed when
    it ends."""
    import hashlib
    h = hashlib.sha1(os.path.abspath(str(input_path)).encode("utf-8")).hexdigest()[:12]
    return os.path.join(root, h + (f".run{os.getpid()}" if tmp else ""))


def input_stamp(path):
    """What tells one state of the input's files from another: how
    many, and the first and last one's size and date (a movie: its
    own). A new publish under the same name is a different input."""
    try:
        if os.path.isdir(path):
            names = frame_files(path)
            ends = [names[0], names[-1]] if names else []
            return [len(names)] + [
                [f, os.path.getsize(os.path.join(path, f)),
                 int(os.path.getmtime(os.path.join(path, f)))] for f in ends]
        return [os.path.getsize(path), int(os.path.getmtime(path))]
    except Exception:
        return None


class NodeCache(dict):
    """node id -> {"sig", "path"} for the script being worked on, with
    the fingerprint index kept on disk beside the cached folders."""

    def __init__(self, root=None):
        super().__init__()
        self.root = root or CACHE_DIR
        self.index = {}
        self.load()

    def _file(self):
        return os.path.join(self.root, "index.json")

    def load(self):
        try:
            with open(self._file(), encoding="utf-8") as fh:
                d = json.load(fh)
            self.index = {k: v for k, v in d.items()
                          if isinstance(v, str) and os.path.isdir(v)}
        except Exception:
            self.index = {}

    def save(self):
        try:
            os.makedirs(self.root, exist_ok=True)
            with open(self._file(), "w", encoding="utf-8") as fh:
                json.dump(self.index, fh, indent=1)
        except Exception:
            pass

    def _inside(self, path):
        try:
            return os.path.commonpath([os.path.abspath(path), self.root]) \
                == self.root
        except Exception:
            return False

    def _session(self, path):
        """The input's folder (first level under the cache) a path is in."""
        try:
            rel = os.path.relpath(os.path.abspath(path), self.root)
        except Exception:
            return None
        return None if rel.startswith("..") else rel.split(os.sep)[0]

    def put(self, nid, sig, path):
        """Node `nid` now has this result. The one it had before is
        deleted, when nothing else stands on it: a node run again after
        an edit does not leave its old versions behind."""
        import shutil
        old = self.get(nid)
        self[nid] = {"sig": sig, "path": path}
        self.index[sig] = path
        if old and old.get("path") and old["path"] != path \
                and self._session(old["path"]) == self._session(path):
            # (another input's result stays: going back to that input
            # finds it again)
            self.index.pop(old.get("sig"), None)
            used = {c["path"] for c in self.values()} | set(self.index.values())
            if old["path"] not in used and self._inside(old["path"]):
                shutil.rmtree(old["path"], ignore_errors=True)
        self.save()

    def wipe(self):
        """Forget everything and delete every cached folder. Returns
        how many inputs' folders went."""
        import shutil
        n = 0
        try:
            for d in os.listdir(self.root):
                p = os.path.join(self.root, d)
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
                    n += 1
        except Exception:
            pass
        self.clear()
        self.index = {}
        self.save()
        return n

    def prune(self, days=CACHE_DAYS):
        """Drop the inputs nobody has touched for `days`, and a dead
        run's leftovers."""
        import shutil
        import time
        limit = time.time() - days * 86400
        try:
            for d in os.listdir(self.root):
                p = os.path.join(self.root, d)
                if os.path.isdir(p) and os.path.getmtime(p) < limit:
                    shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass
        self.load()
        self.save()

    def size(self):
        total = 0
        for base, _d, files in os.walk(self.root):
            for f in files:
                try:
                    p = os.path.join(base, f)
                    if not os.path.islink(p):
                        total += os.path.getsize(p)
                except Exception:
                    pass
        return total


def _link(src, dst):
    """dst -> src without copying the data, where the disk allows."""
    import shutil
    try:
        if os.path.lexists(dst):
            os.remove(dst)
    except Exception:
        pass
    try:
        os.symlink(src, dst)
    except Exception:
        try:
            os.link(src, dst)
        except Exception:
            shutil.copy2(src, dst)


def node_signature(script, nid, input_path, work=None, stamp=None,
                   shot_mode=True, window=None):
    """A fingerprint of everything a node's result depends on: the
    input (its path and `stamp`, see input_stamp), and the type,
    settings and layer name of every node that feeds it (and itself),
    plus the shot's hand work (`work`: node id -> work_stamp). A cached
    result is good while this stays the same."""
    import hashlib
    chain, seen = [], set()

    def walk(i):
        if i in seen:
            return
        seen.add(i)
        for x in sources_of(script, i):
            walk(x)
        n = node(script, i)
        if n["type"] != "input":
            chain.append([n["type"], n.get("settings"), n.get("layer"),
                          [list(e[2:]) for e in script["edges"] if e[1] == i],
                          (work or {}).get(i)]
                         + (["bypassed"] if is_bypassed(n, shot_mode) else []))
    walk(nid)
    inp = the(script, "input") or {}
    # A result of a run on a few frames is not the result of the whole
    # shot. (A movie's Input and its MOV -> EXR are always whole: the
    # frames are picked after the conversion.)
    if window and os.path.isfile(str(input_path)) \
            and (node(script, nid) or {}).get("type") in ("input", "exr"):
        window = None
    blob = json.dumps(([CACHE_RULES] if not window else
                       [CACHE_RULES, "frames", int(window[0]), int(window[1])])
                      + [os.path.abspath(str(input_path)),
                         inp.get("colour") or "", stamp, chain],
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _sig(st, nid):
    script = st["script"]
    # A run from the window: the window's own fingerprint, so what the
    # run records is exactly what the graph looks up when it colours a
    # node (the two once disagreed about a shot's work files, and a
    # node that had run stayed "not cached").
    ask = getattr(st.get("cache"), "sig_of", None)
    if ask is not None and getattr(st.get("cache"), "script", None) is script:
        try:
            return ask(nid)
        except Exception:
            pass
    work = {}
    for n in script["nodes"]:
        if n["type"] in SHOT_SPECIFIC and is_upstream(script, n["id"], nid):
            try:
                work[n["id"]] = work_stamp(_work_folder(st, n))
            except Exception:
                pass
    if "stamp" not in st:
        st["stamp"] = input_stamp(st.get("root_input")) \
            if st.get("session") else None
    return node_signature(script, nid, st.get("root_input"), work,
                          st["stamp"], st.get("shot_mode", True),
                          st.get("frames"))


def cache_hit(cache, nid, sig):
    """The cached folder for a node, when it is still good: the one
    this script's node last made, or -- from the index kept on disk --
    any folder made with the same fingerprint."""
    c = (cache or {}).get(nid)
    if c and c.get("sig") == sig and _has_result(c.get("path")):
        return c["path"]
    p = getattr(cache, "index", {}).get(sig)
    if p and _has_result(p):
        return p
    return None


def _has_result(path):
    """A cached step is frames in a folder -- or, for a movie Input,
    the link to the movie."""
    if not path:
        return False
    if os.path.isfile(path):
        return True
    return bool(frame_files(path))


def has_work(folder):
    return bool(folder) and any(
        os.path.isfile(os.path.join(folder, f))
        for f in ("markers.json", "paint.json", "sam.json"))


def run_script(app, script, input_override=None, on_log=None, on_done=None,
               on_node=None, output_override=None, shot=None, cfg=None,
               upto=None, cache=None, frames=None):
    """Run every node that hangs off an Input, in order(). Asynchronous,
    on the Tk loop. on_node(node_id, status) with status "running",
    "done", "skipped" or "failed"; on_done(ok, {node_id: output path}).
    Each node's settings are put into its tab before it starts.

    `shot`: the shot this run is for (shot_tracker.shot_context). With
    one, and no input_override, the Input reads that shot's latest
    published file; the Output goes to the shot's folder on shared
    storage; and the shot's work files feed its hand-work nodes. With
    none, the script's own Input shot (if it has one) is used.

    `upto`: execute only the nodes that feed this node, and it -- no
    Output, nothing tidied away. `cache` ({node id: {"sig", "path"}}):
    a node whose cached result is still good (node_signature) is not
    run again; an `upto` run records every node it executes there."""
    import shot_tracker
    if app._pipeline_state is not None:
        raise RuntimeError("Something is already running.")
    inp = the(script, "input")
    if shot is None and inp is not None and not input_override:
        shot = inp.get("shot")
    # (the show's own shared settings, when the shot names its show)
    cfg = cfg or shot_tracker.load_config(project=(shot or {}).get("project"))
    own = inp is not None and shot is inp.get("shot")
    # what the Input read, when it was a publish (a result is linked to it)
    read_note = ""
    read_pub = (inp or {}).get("publish") or None
    if not (read_pub or {}).get("id"):
        read_pub = None
    if shot and not input_override and not (own and inp.get("manual")
                                            and inp.get("path")):
        # The shot's latest publish, looked up now -- not whatever was
        # latest when the shot was picked. A file chosen by hand for
        # the script's own shot stands.
        input_override, _pub = shot_tracker.resolve_input(cfg, shot)
        read_pub = _pub
        read_note = _pub.get("note") or ""
    probs = check(script, input_override, upto=upto)
    if probs:
        raise ValueError(" ".join(probs))
    import time
    queue = order(script)
    if upto:
        queue = [i for i in queue if is_upstream(script, i, upto)]
    st = dict(queue=queue, upto=upto, cache=cache, outputs={}, on_log=on_log, on_done=on_done,
              shot_mode=bool(getattr(app, "_ng_shot_mode", True)),
              in_publish=read_pub, in_note=read_note,
              frames=tuple(frames) if frames else None,
              on_node=on_node, script=script, override=input_override,
              out_override=output_override, input=None, node=None,
              convert_for=None, started=time.time(), made=[], out_err=None,
              shot=shot, cfg=cfg)
    app._slow_notice_heard = True
    app._pipeline_active = True
    app._pipeline_state = st
    for bst in (app.__dict__.get("_batch_d") or {}).values():
        try:
            bst["var"].set(False)        # one shot at a time
        except Exception:
            pass
    app._pipeline_log(f"Script '{script.get('name', '?')}': "
                      f"{len(st['queue'])} node(s)"
                      + (f" \u2014 shot {shot_tracker.shot_label(shot)}"
                         if shot else ""))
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
    elif st.get("session") and not st.get("keep"):
        # A run of its own cache folder (many shots, no window) leaves
        # nothing behind when it stops either.
        import shutil
        shutil.rmtree(st["session"], ignore_errors=True)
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
    if st.get("session"):
        # The steps are in the cache. Kept there for the window (they
        # are what makes a node green); a run's own folder goes.
        if not st.get("keep"):
            import shutil
            shutil.rmtree(st["session"], ignore_errors=True)
            if st.get("wsession"):
                shutil.rmtree(st["wsession"], ignore_errors=True)
            app._pipeline_log("  the run's working folder is removed")
        return
    outs = [n for n in script["nodes"]
            if n["type"] == "output" and n["id"] in st["outputs"]]
    if not outs or any(n.get("keep_intermediates") for n in outs):
        return
    keep = [st["outputs"][n["id"]] for n in script["nodes"]
            if n["type"] == "output" and n["id"] in st["outputs"]]
    keep += [n.get("path") for n in script["nodes"] if n["type"] == "input"]
    keep.append(st.get("override"))
    keep.append(st.get("root_input"))
    gone = remove_made_folders(st["made"], keep=keep, since=st["started"],
                               log=app._pipeline_log)
    if gone:
        app._pipeline_log(f"  removed {len(gone)} working folder(s)")


def _preview_movie(app, st, cfg, out_dir, published, log):
    """After a publish: a .mov of the result beside its version folder,
    uploaded to the ShotGrid Version so it plays there. A failure here
    is logged and nothing more: the frames are published either way."""
    import shot_tracker
    if not cfg.get("preview_movie", True) \
            or not hasattr(app, "_ups_raw_float"):
        return
    # The movie is the cut alone -- no heads, no tails -- so the shots
    # can be laid end to end and watched as the sequence.
    span = None
    if not cfg.get("preview_handles"):
        try:
            count = len(frame_files(out_dir))
            info = shot_tracker.backend(cfg).shot_info(st.get("shot") or {})
            cut = shot_tracker.cut_span(info, count)
            if cut and (cut[1] or cut[2]):
                span = cut[0]
                log(f"  preview movie: the cut only, frames {span[0] + 1}"
                    f"\u2013{span[1]} of {count} ({cut[1]} head and "
                    f"{cut[2]} tail frame(s) left out)")
            elif not cut and info:
                log("  preview movie: ShotGrid's cut in / out do not fit "
                    f"these {count} frames \u2014 every frame is in it")
            elif not info:
                log("  preview movie: ShotGrid has no cut in / out for "
                    "this shot \u2014 every frame is in it")
        except Exception as ex:
            log(f"  preview movie: the cut could not be read ({ex}) "
                "\u2014 every frame is in it")
    try:
        mov = make_preview_movie(
            app, out_dir,
            shot_tracker.preview_movie_path(out_dir, published["code"]),
            fps=cfg.get("preview_fps") or 24, log=log, span=span)
    except Exception as ex:
        return log(f"  \u2716 no preview movie: {ex}")
    st["preview_movie"] = mov
    if not published.get("version_id"):
        return
    try:
        said = shot_tracker.backend(cfg).attach_movie(
            published["version_id"], mov)
        if said:
            log(f"  \u2713 preview movie {said}")
    except Exception as ex:
        log(f"  \u2716 preview movie NOT in ShotGrid: {ex}")


def _start_output(app, st, n, cur):
    """The Output node: collect in a thread (it is file copying), with
    the same busy/result pair a module gives the poller."""
    import threading
    script = st["script"]
    nid = n["id"]
    name = (n.get("name") or OUT_NAME).strip() or OUT_NAME
    import shot_tracker
    cfg, shot = st.get("cfg") or {}, st.get("shot")
    out_dir = st.get("out_override") or n.get("path")
    if not out_dir and shot and cfg.get("storage"):
        out_dir = shot_tracker.output_dir(cfg, shot)     # the shot's own folder
    out_dir = out_dir or default_output_dir(st.get("root_input") or cur, name)
    # A shot's result is called by the show's pattern, not by the
    # node: SH0120_expansion_v001.0951.exr -- and so is its publish.
    code = None
    if shot and cfg.get("storage") and not st.get("out_override") \
            and not n.get("path"):
        code = shot_tracker.output_name(
            cfg, shot, shot_tracker.output_version(out_dir))
        name = code or name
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
        or cur not in st["made"] or bool(n.get("keep_intermediates")) \
        or bool(st.get("keep"))           # a cached step stays in the cache
    box = {"out": None}
    # Out of the working space, into what is to be delivered.
    convert, half = None, None
    if hasattr(app, "_cs_tagged_key"):
        have = app._cs_tagged_key(cur) or WORKING_CS
        want = cs_key(app, n.get("colour")) or st.get("in_key") or have
        convert = (have, want)
        half = {"16-bit half": True, "32-bit float": False}.get(n.get("depth"))

    tlog = _thread_log(st)        # (a thread must not touch the window)

    def work():
        try:
            # numbered like what was read (the Generation), not from 1
            numbers = None
            if code:
                info = {}
                if not os.path.isdir(str(st.get("root_input") or "")) \
                        and shot_tracker.uses_shotgrid(cfg):
                    try:
                        info = shot_tracker.backend(cfg).shot_info(shot)
                    except Exception:
                        info = {}
                numbers = input_numbers(st.get("root_input"), info)
                if numbers and len(numbers) > 1 \
                        and len(numbers) != len(frame_files(cur)):
                    tlog(f"  \u2716 {len(frame_files(cur))} frame(s) came out "
                         f"of {len(numbers)} read: numbered from "
                         f"{numbers[0]} on")
            box["out"] = collect_output(app, cur, out_dir, name, layers,
                                        move=not shared,
                                        log=tlog,
                                        convert=convert, half=half,
                                        numbers=numbers)
        except Exception as ex:
            st["out_err"] = str(ex)
            return
        # Registered in ShotGrid when Setup (or this Output) says so.
        # A failed publish does not fail the render: the frames are
        # on storage either way, and the log says what happened.
        # Either way the log says so in one line: published, or NOT
        # published and why.
        if not shot_tracker.uses_shotgrid(cfg):
            if shot:
                tlog("  (ShotGrid is not set up: the files in "
                                  "the folder above are the publish)")
        elif not (shot or {}).get("shot"):
            tlog("  \u2716 NOT published to ShotGrid: this run was "
                              "not for a shot.")
        elif not (n.get("publish") or cfg.get("sg_publish")):
            tlog("  \u2716 NOT published to ShotGrid: \u201cPublish "
                              "results to ShotGrid\u201d is switched off in "
                              "Setup.")
        else:
            try:
                # made from: the work file, and what the Input read
                ups = [script.get("workfile"), st.get("in_publish")]
                r = shot_tracker.backend(cfg).publish(
                    shot, out_dir, name, shot_tracker.output_version(out_dir),
                    description="Studio Toolbox script "
                                + str(script.get("name") or ""),
                    code=code, upstream=[u for u in ups if u])
                if r:
                    st["published"] = r
                    kinds = "a Version and a Published File" \
                        if r.get("publish_id") else "a Version only"
                    tlog(
                        f"  \u2713 published to ShotGrid: {r['code']} ({kinds})"
                        + (f" under task {r['task']}" if r.get("task")
                           else " \u2014 on the shot, no task to link it to"))
                    if r.get("warning"):
                        tlog("  \u2716 ShotGrid: " + r["warning"])
                    for note in r.get("notes") or ():
                        tlog("    " + note)
                    _preview_movie(app, st, cfg, out_dir, r, tlog)
                else:
                    tlog("  \u2716 NOT published to ShotGrid: "
                                      "nothing was registered.")
            except Exception as ex:
                tlog(f"  \u2716 NOT published to ShotGrid: {ex}")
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


# Nodes that run a local estimator on the frames that arrive: type ->
# (its module, the folder name its results go in). Licences: Video
# Depth Anything Small Apache-2.0, MoGe-2 MIT (code and weights).
ESTIMATORS = {"depth": ("depth_node", "Z_Depth"),
              "normals": ("normals_node", "NORMALS"),
              "motionblur": ("motionblur_node", "MotionBlur"),
              "retime": ("retime_node", "Retime"),
              "exrselect": ("exrselect_node", "EXR_Select"),
              "ofx": ("ofx_node", "OpenFX")}


def estimator(t):
    """The module that does a Z Depth / Normals node's work."""
    import importlib
    return importlib.import_module(ESTIMATORS[t][0])


def _start_estimator(app, st, n, cur):
    """Z Depth (Video Depth Anything Small) or Normals (MoGe-2 small)
    on the frames that arrive (<module>.run), in a thread, with the
    busy/result pair the poller expects. The result is a picture of
    its own (depth grey, normals as RGB): to carry it beside the
    picture, branch it off and EXR Merge it back."""
    import threading
    mod = estimator(n["type"])
    if os.path.isfile(cur):
        raise RuntimeError("a movie arrived \u2014 put a MOV \u2192 EXR "
                           f"node before {_LABEL[n['type']]}")
    root = os.path.join(app._adw_output_root(cur), ESTIMATORS[n["type"]][1])
    v = 1
    while os.path.exists(f"{root}_v{v:02d}"):
        v += 1
    out_dir = f"{root}_v{v:02d}"
    box = {"out": None}
    tlog = _thread_log(st)
    opts = mod.options(n)

    import inspect
    extra = {}
    params = inspect.signature(mod.run).parameters
    if "progress" in params:
        extra["progress"] = lambda f, text: st.__setitem__("progress",
                                                           (f, text))
    if "cancel" in params:
        extra["cancel"] = lambda: bool(st.get("cancel"))

    def work():
        try:
            box["out"] = mod.run(app, cur, out_dir, opts, log=tlog,
                                 frame_files=frame_files, **extra)
        except Exception as ex:
            st["out_err"] = str(ex) or type(ex).__name__
    t = threading.Thread(target=work, daemon=True)
    t.start()
    st["busy"] = t.is_alive

    def result():
        if st.get("out_err"):
            raise RuntimeError(st.pop("out_err"))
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


def _work_folder(st, n):
    """Where this node's hand work for the run's shot lives (or None)."""
    import shot_tracker
    return shot_tracker.work_file(st.get("cfg") or {}, st.get("shot") or {},
                                  n["id"], SHOT_SPECIFIC[n["type"]],
                                  fallback=st.get("root_input"))


def _start_hand_work(app, st, n, cur):
    """A hand-work node on this run's shot. Returns "wait" when it
    started something to poll, "skip" when the frames pass straight
    through, or None to let the module run the ordinary way.

    Fix Missing Frames: saved markers replace the scan (the artist
    already decided what is and is not a fault on this shot).
    Paint Studio: saved strokes are rendered; with none, nothing is."""
    folder = _work_folder(st, n) if n["type"] in SHOT_SPECIFIC else None
    if not getattr(app, "_ng_shot_mode", True):
        folder = None        # Shot Mode off (the window): no shot's hand work
    apply_settings(app, _MODULE[n["type"]], n.get("settings"))
    if n["type"] == "fixframes":
        faults = load_ff_work(folder) if folder else None
        if faults is None:
            return None                        # no work file: scan as usual
        app._pipeline_log(f"\u2500\u2500 Fix Missing Frames: "
                          f"{os.path.basename(cur)} \u2014 this shot's saved "
                          f"markers ({len(faults)})")
        app._ff_accept(cur)
        if not app.ff_input:
            raise RuntimeError("did not accept the input")
        app.ff_faults = faults
        res = app._pipeline_ff_after_scan(cur)
        if res is app._PIPELINE_WAIT_MORE:
            return "wait"
        return "skip"
    if n["type"] == "smudge":
        edits = load_paint_work(folder) if folder else None
        if not edits:
            app._pipeline_log("\u2500\u2500 Paint Studio: no paint saved for "
                              "this shot \u2014 frames pass through")
            return "skip"
        app._pipeline_log(f"\u2500\u2500 Paint Studio: {os.path.basename(cur)} "
                          f"\u2014 this shot's saved paint ({len(edits)} frame(s))")
        app._smudge_load_folder(cur)
        if not app.sm_frames:
            raise RuntimeError("did not accept the input")
        if st.get("frames"):
            # (paint is kept by the clip's frame: here the clip is a few)
            lo, hi = st["frames"]
            edits = {i - lo: e for i, e in edits.items() if lo <= i < hi}
            if not edits:
                app._pipeline_log("  no paint on these frames")
                return "skip"
        app.sm_edits = {i: e for i, e in edits.items()
                        if i < len(app.sm_frames)}
        # every frame, not the 22 the range slider opens on
        whole = getattr(app, "_pipeline_whole_range", None)
        if whole:
            whole("sm_range_bar", len(app.sm_frames))
        app._smudge_run()
        if not getattr(app, "_sm_running", False):
            raise RuntimeError("did not start")
        root = app._adw_output_root(cur)
        st["busy"] = lambda: getattr(app, "_sm_running", False)
        st["result"] = lambda: app._pipeline_newest(
            root, getattr(app, "PAINT_OUT", "ADW-Paint"))
        return "wait"
    if n["type"] in SAM_TYPES:
        name = _LABEL[n["type"]]
        work = load_sam_work(folder) if folder else None
        text = ""
        try:
            text = app.sam_text_var.get().strip()
        except Exception:
            pass
        if not work and not text:
            app._pipeline_log(
                f"\u2500\u2500 {name}: " + (
                    "no text prompt \u2014 frames pass through"
                    if n["type"] == "sam" else
                    "no prompts saved for this shot \u2014 frames pass "
                    "through"))
            return "skip"
        app._pipeline_log(
            f"\u2500\u2500 {name}: {os.path.basename(cur)} \u2014 "
            + (f"this shot's saved prompts ({len(work['objects'])} object(s))"
               if work else f"the node's text prompt \u201c{text}\u201d"))
        app._sam_load_folder(cur)
        if not getattr(app, "sam_frames", None):
            raise RuntimeError("did not accept the input")
        if work:
            apply_sam_work(app, work)
        else:
            # No hand work on this shot: one object, found by the text.
            try:
                d = dict(getattr(app, "_obj_defaults", {}))
                app.sam_objects = [dict(d, points=[], bbox=None, name="Object 1",
                                        color="#CC4444", text_prompt=text)]
                app.sam_active_obj = 0
            except Exception:
                pass
        import time
        t0 = time.time() - 2
        root = app._adw_output_root(cur)
        app._sam_run()
        if not sam_is_running(app):
            raise RuntimeError("did not start")

        def result():
            # SAM 3 writes StudioToolbox/SAM_EXR (not versioned): only frames this
            # run wrote count.
            # (Only the EXR: the SAM folder holds cut-outs, which are
            # not the picture and must never go down the stream as it.)
            for name in ("SAM_EXR",):
                d = os.path.join(root, name)
                try:
                    fresh = [f for f in frame_files(d)
                             if os.path.getmtime(os.path.join(d, f)) >= t0]
                except Exception:
                    fresh = []
                if fresh:
                    return d
            return None
        st["busy"] = lambda: sam_is_running(app)
        st["result"] = result
        return "wait"
    return None


def sam_is_running(app):
    """SAM 3 keeps no running flag: its Run button reads CANCEL RENDER
    for as long as a run is going."""
    fn = getattr(app, "_sam_is_running", None)
    if fn is not None:
        return bool(fn())
    # (the button is a frame around a label: the words are the label's.
    # Asking the frame for them raised, was read as "not running", and
    # every SAM 3 node "failed: did not start" while SAM 3 ran on.)
    btn = getattr(app, "sam_btn", None)
    for w in (getattr(btn, "_lbl", None), btn):
        try:
            return "CANCEL" in str(w.cget("text")).upper()
        except Exception:
            continue
    return False


def _next(app):
    st = app._pipeline_state
    if st is None:
        return
    if not st["queue"]:
        return _finish(app, True)
    if st.get("cancel"):
        return _finish(app, False, "Stopped.")
    script = st["script"]
    nid = st["queue"][0]
    n = node(script, nid)
    st["node"] = nid
    label = _LABEL[n["type"]]
    if n["type"] == "input":
        p = os.path.abspath(str(st["override"] or n.get("path")))
        st["root_input"] = p
        app._pipeline_log(f"── Input: {p}")
        if st.get("in_note"):
            app._pipeline_log("  \u2716 no heads and tails: " + st["in_note"])
        if hasattr(app, "_resolve_input_colour"):
            _open_session(st, p)
        hit = cache_hit(st.get("cache"), nid, _sig(st, nid))
        try:
            if hit:
                _start_input_key(app, st, n, p)
                app._pipeline_log(f"  cached \u2192 {hit}")
                st["outputs"][nid] = hit
            elif _start_input(app, st, n, p):
                _mark(st, nid, "running")
                return app.after(200, lambda: _wait(app))
            else:
                st["outputs"][nid] = st.pop("staged", p)
                if st.get("keep"):
                    _remember(st, nid, st["outputs"][nid])
        except Exception as ex:
            return _finish(app, False, f"Input: {ex}")
        _mark(st, nid, "done")
        st["queue"].pop(0)
        return app.after(10, lambda: _next(app))
    src = source_of(script, nid)
    cur = st["outputs"].get(src)
    if not cur:
        return _finish(app, False, f"{label}: nothing arrived from the node before it")
    if st.get("frames") and os.path.isdir(cur) and st.get("wsession") \
            and not os.path.abspath(cur).startswith(
                os.path.abspath(st["wsession"]) + os.sep):
        # (a movie's converted frames: from here on, only the few)
        lo, hi = st["frames"]
        app._pipeline_log(f"  frames {lo + 1}\u2013{hi} only "
                          f"({hi - lo} of {len(frame_files(cur))})")
        cur = link_frames(app, cur, os.path.join(st["wsession"], "input"),
                          st["frames"])
    # What the modules key a shot by is the Input as chosen, not the
    # working copy made from it.
    st["input"] = st.get("root_input") or cur
    if is_bypassed(n, st.get("shot_mode", True)):
        app._pipeline_log(f"\u2500\u2500 {label}: bypassed \u2014 its frames "
                          "pass through"
                          + ("" if n.get("bypass") else " (Shot Mode is off)"))
        st["outputs"][nid] = cur
        _mark(st, nid, "skipped")
        st["queue"].pop(0)
        return app.after(10, lambda: _next(app))
    if n["type"] != "output" and st.get("cache"):
        hit = cache_hit(st["cache"], nid, _sig(st, nid))
        if hit:
            app._pipeline_log(f"\u2500\u2500 {label}: cached \u2192 {hit}")
            st["outputs"][nid] = hit
            _mark(st, nid, "cached")
            st["queue"].pop(0)
            return app.after(10, lambda: _next(app))
    if n["type"] == "output":
        app._pipeline_log(f"\u2500\u2500 Output: {os.path.basename(cur)}")
        _mark(st, nid, "running")
        try:
            _start_output(app, st, n, cur)
        except Exception as ex:
            return _finish(app, False, f"Output: {ex}")
        return app.after(200, lambda: _wait(app))
    if n["type"] in ESTIMATORS and os.path.isfile(cur):
        # A movie: converted with MOV -> EXR first, as for any module.
        app._pipeline_log(f"\u2500\u2500 {label}: a movie arrived \u2014 "
                          "converting with MOV \u2192 EXR first")
        st["convert_for"] = nid
        force_working_colour(app, "exr")
        _mark(st, nid, "running")
        try:
            skip = app._pipeline_launch("exr", cur, st)
        except Exception as ex:
            return _finish(app, False, f"{label}: {ex}")
        if skip is not None:
            return _landed(app, skip, skipped=True)
        return app.after(400, lambda: _wait(app))
    if n["type"] in ESTIMATORS:
        app._pipeline_log(f"\u2500\u2500 {label}: {os.path.basename(cur)}")
        _mark(st, nid, "running")
        try:
            _start_estimator(app, st, n, cur)
        except Exception as ex:
            return _finish(app, False, f"{label}: {ex}")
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
    if (n["type"] in SHOT_SPECIFIC or n["type"] == "sam") \
            and os.path.isdir(cur):
        try:
            handled = _start_hand_work(app, st, n, cur)
        except Exception as ex:
            return _finish(app, False, f"{label}: {ex}")
        if handled == "wait":
            _mark(st, nid, "running")
            return app.after(400, lambda: _wait(app))
        if handled == "skip":
            return _landed(app, cur, skipped=True)
    module = _MODULE[n["type"]]
    # A movie reaching a node that works on frames is converted first,
    # with the MOV -> EXR tab's settings -- the wire should have had a
    # converter on it, this is the net under it.
    if module != "exr" and os.path.isfile(cur):
        app._pipeline_log(f"── {label}: a movie arrived — "
                          "converting with MOV → EXR first")
        st["convert_for"] = nid
        module = "exr"
        force_working_colour(app, "exr")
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


def _show_progress(app, st):
    """A node that reports how far it has got (st["progress"], set from
    its thread): shown on the window's progress bar."""
    prog = st.pop("progress", None)
    if prog is not None:
        try:
            app.progress(prog[0], prog[1])
        except Exception:
            pass


def _thread_log(st):
    """A log for a worker thread: the lines are kept and written to the
    window's log from the Tk loop (_flush_thread_log, at every poll).
    Tk is not to be touched from another thread -- it can take the
    whole app down."""
    return st.setdefault("tlog", []).append


def _flush_thread_log(app, st):
    box = st.get("tlog") or []
    while box:
        app._pipeline_log(box.pop(0))


def _wait(app):
    st = app._pipeline_state
    if st is None:
        return
    _flush_thread_log(app, st)
    _show_progress(app, st)
    try:
        if st["busy"]():
            return app.after(400, lambda: _wait(app))
        _flush_thread_log(app, st)       # what it said as it ended
        _show_progress(app, st)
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


def carry_plan(came_in, out):
    """What a node's result lacks of what came in: [(source frame,
    result frame, [channel names])], frame for frame. [] when there is
    nothing to bring across, or the two do not pair up (not EXR, or
    not the same number of frames)."""
    a, b = frame_files(came_in), frame_files(out)
    if not a or len(a) != len(b) \
            or not all(f.lower().endswith(".exr") for f in a + b):
        return []
    try:
        import OpenEXR
    except ImportError:
        return []
    plan = []
    for fa, fb in zip(a, b):
        pa, pb = os.path.join(came_in, fa), os.path.join(out, fb)
        try:
            ha = OpenEXR.InputFile(pa).header()["channels"]
            hb = OpenEXR.InputFile(pb).header()["channels"]
        except Exception:
            return []
        miss = [c for c in ha if c not in hb]
        if miss:
            plan.append((pa, pb, miss))
    return plan


def carry_channels(plan, cancel=None):
    """Every node adds to the EXR stream: the channels and layers that
    came in and that the node's own writer left out (mattes, Z, N, a
    layer from a node before it...) are put back into its result, as
    they were -- brought to the result's size if the node changed it.
    The node's own channels are not touched. Returns the frames done."""
    import numpy as np
    import Imath
    import OpenEXR
    import depth_node as dn
    from PIL import Image
    FL = Imath.PixelType(Imath.PixelType.FLOAT)
    done = 0
    for pa, pb, miss in plan:
        if cancel is not None and cancel():
            break
        f = OpenEXR.InputFile(pa)
        try:
            ha = f.header()
            dw = ha["dataWindow"]
            wa, hha = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
            got = {c: np.frombuffer(f.channel(c, FL), np.float32)
                   .reshape(hha, wa) for c in miss}
            kinds = {c: "float" if ha["channels"][c].type.v
                     != Imath.PixelType.HALF else "half" for c in miss}
        finally:
            f.close()
        hb, chans = dn.read_exr(pb)
        dw = hb["dataWindow"]
        wb, hhb = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        if (wa, hha) != (wb, hhb):
            got = {c: np.asarray(Image.fromarray(
                np.ascontiguousarray(v), "F").resize(
                    (wb, hhb), Image.BILINEAR), np.float32)
                for c, v in got.items()}
        tmp = pb + ".carry.tmp"
        dn.add_channels(tmp, hb, chans,
                        {c: (got[c], kinds[c]) for c in miss})
        os.replace(tmp, pb)
        done += 1
    return done


def _landed(app, out, skipped=False, _carried=False):
    st = app._pipeline_state
    nid = st["node"]
    if not _carried:
        app._pipeline_log(f"  \u2192 {out}")
        # The stream is additive: what came in and this node's writer
        # dropped goes back into its frames before anything reads them.
        t = node(st["script"], nid)["type"]
        came = st["outputs"].get(source_of(st["script"], nid))
        if st.get("convert_for") != nid and not skipped and came \
                and t not in ("output", "merge") and t not in ESTIMATORS \
                and os.path.abspath(str(out)) != os.path.abspath(str(came)):
            try:
                plan = carry_plan(came, out)
            except Exception:
                plan = []
            if plan:
                import threading
                names = sorted({c for _a, _b, m in plan for c in m})
                show = ", ".join(names[:8]) + (" \u2026" if len(names) > 8
                                               else "")
                app._pipeline_log(f"  kept from the stream: {show}")
                box = {}

                def work():
                    try:
                        box["n"] = carry_channels(
                            plan, cancel=lambda: st.get("cancel"))
                    except Exception as ex:
                        box["err"] = str(ex)
                    box["done"] = True

                def poll():
                    if app._pipeline_state is not st:
                        return
                    if not box.get("done"):
                        return app.after(150, poll)
                    if box.get("err"):
                        app._pipeline_log("  (the incoming channels could "
                                          f"not be kept: {box['err']})")
                    _landed(app, out, skipped, _carried=True)
                threading.Thread(target=work, daemon=True).start()
                return app.after(150, poll)
    if st.get("convert_for") == nid:
        # That was the implicit conversion; the node itself runs next,
        # on the frames, from the same queue slot.
        st["outputs"][source_of(st["script"], nid)] = out
        if not skipped:
            st["made"].append(out)
        st["convert_for"] = "done:" + nid
        n = node(st["script"], nid)
        if n["type"] in ESTIMATORS:
            app._pipeline_log(f"\u2500\u2500 {_LABEL[n['type']]}: "
                              f"{os.path.basename(out)}")
            try:
                _start_estimator(app, st, n, out)
            except Exception as ex:
                return _finish(app, False, f"{_LABEL[n['type']]}: {ex}")
            return app.after(200, lambda: _wait(app))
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
    if node(st["script"], nid)["type"] != "output" \
            and out != st.get("root_input"):
        if st.get("keep"):
            _remember(st, nid, out)           # every step, passed on or made
        elif st.get("upto") and st.get("cache") is not None and not skipped:
            _remember(st, nid, out)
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
             "smudge": ("Paint", "Studio"),
             "sam": ("SAM 3", "Text"),
             "samshot": ("SAM 3", "Shot"),
             "merge": ("EXR", "Merge"),
             "depth": ("Z Depth", "VDA Small"),
             "normals": ("Normals", "MoGe-2 S"),
             "motionblur": ("Adjust", "MotionBlur"),
             "retime": ("Retime", "RIFE"),
             "exrselect": ("EXR", "Select"),
             "ofx": ("OpenFX", "plugin")}


def block_type(t):
    return t in ("input", "output")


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
        self._ff_edited = False          # markers changed by hand in the FF tab
        self._work_sig = {}              # node id -> signature of saved hand work
        self._docked = None              # tab the strip is placed in
        self._geo = {}                   # node id -> (x, y, w, h)
        self._loaded_preview = {}        # module -> path previewed
        self._outputs = {}               # node id -> last run's output
        # node id -> {"sig", "path"}, with its index on disk
        self._cache = NodeCache(cache_root(self._cfg_quiet()))
        self._cache.sig_of = self._sig_now
        try:
            self._cache.prune()
        except Exception:
            pass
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
        # Run Chain: the whole graph, Input to Output (yellow). Run to
        # Selected: only as far as the node clicked, its result kept
        # for the nodes after it (green). Saving is Publish workfile;
        # Save as... and the Project menu are the manual way.
        self.run_btn = link(top, "\u25b6 Run Chain", lambda e: self.run(),
                            fg="#E6C229")
        link(top, "\u25b6 Run to Selected", lambda e: self.execute(),
             fg="#66CC66")
        link(top, "\u25a0 Stop", lambda e: self.stop_run(), fg="#CC4444")
        link(top, "Publish workfile", lambda e: self.publish_workfile(),
             fg=COL_EXR)
        link(top, "Save as\u2026", lambda e: self.save_as())
        link(top, "Load", lambda e: self.load_latest())
        link(top, "New", lambda e: self.new())
        link(top, "Run on shots\u2026", lambda e: self.run_on_shots(),
             fg="#66CC66")
        link(top, "Log", lambda e: self.show_log())
        self.name_lbl = tk.Label(top, text="", font=at.FM, bg=BG, fg=G,
                                 padx=10)
        self.name_lbl.pack(side="left")
        # The modules that are not steps in a chain stay one click away.
        # (SAM 3 and Paint Studio are nodes, added like any other.)
        link(top, "Setup", lambda e: self.show_tool("setup"), side="right")
        link(top, "Project ▾", self._project_menu, side="right")
        self.status_lbl = tk.Label(
            self.frame, font=at.FSM, bg=BG, fg=G, anchor="w", padx=10,
            text="Double-click INPUT to choose a shot.  Click a node to "
                 "edit its settings on the left.  + Node "
                 "adds after the selected node, + Branch starts a row "
                 "under it.  Right-click for more.")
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
        for key in ("<Key-d>", "<Key-D>"):
            cv.bind(key, lambda e: self.toggle_bypass())
        # Backspace / Delete remove the selected node (or wire) wherever
        # the keyboard is -- opening a node hands the focus to its
        # panel, so a binding on the strip alone never heard the key.
        # Not while typing in a box, and not from another window.
        for key in ("<BackSpace>", "<Delete>"):
            self.app.bind_all(key, self._delete_key, add="+")
        cv.bind("<Configure>", lambda e: self.redraw())
        cv.bind("<MouseWheel>", self._wheel)
        self._bind_unlock()
        self.app._tl_pick_hook = self._frame_picked
        self.app._range_hook = self._range_picked
        self._watch_models()
        self._make_shot_tile()
        self._make_context_bar()
        self._make_block_tab()
        self._uniform_tabs()
        self._one_layout()
        self._make_holders()
        self._lock_inputs()
        self._hide_colour_rows()
        self._drop_empty_input_cards()
        self._shot_widgets()
        # Follow the tabs: whatever shows a tab re-docks the strip.
        orig_show = app.show

        def show(key):
            orig_show(key)
            self.dock(key)
        app.show = show
        # Nothing opens a Finder window by itself any more: a module
        # finishing, a run finishing. Only a button pressed to open a
        # folder does (the modules' "Open output folder", and Open
        # folder on the Output's panel).
        import sys as _sys
        orig_reveal = app._reveal
        self._reveal_now = orig_reveal

        def reveal(path):
            try:
                code = _sys._getframe(1).f_code
                who = getattr(code, "co_qualname", "") or ""
                asked = "_jump_btn_widget" in who or (
                    not who and code.co_name == "<lambda>")
            except Exception:
                asked = False
            if asked:
                orig_reveal(path)
        app._reveal = reveal
        # Markers cleared by hand in Fix Missing Frames are shot work.
        orig_clear = app._ff_clear_markers

        def clear(lo, hi, what=""):
            if not self.shot_mode:
                self.say("Clearing markers is work on one shot: turn on "
                         "Shot Mode (top right) first.", err=True)
                return 0
            n = orig_clear(lo, hi, what)
            if n:
                self._ff_edited = True
            return n
        app._ff_clear_markers = clear
        # Ticking a found frame off is the same kind of edit.
        orig_toggle = app._ff_toggle_fault

        def toggle(i):
            if not self.shot_mode:
                self.say("Unticking a found frame is work on one shot: "
                         "turn on Shot Mode (top right) first. Without it "
                         "every shot is scanned and fixed by the settings "
                         "above.", err=True)
                return False
            done = orig_toggle(i)
            if done:
                self._ff_edited = True
            return done
        app._ff_toggle_fault = toggle
        try:
            self._make_setup_card()
        except Exception as ex:
            print(f"shots setup card not added: {ex}")

    # ── docking over the viewer column ───────────────────────────────
    CHROME_H = 56            # toolbar + status line around the canvas
    MIN_H, SASH_H = 96, 10

    # ── the Input, Output and EXR Merge have a panel too ─────────────
    BLOCK_TAB = "ngblock"

    def _make_block_tab(self):
        """A tab like the modules' own, for the nodes that are not a
        module: clicking the Input (read), the Output (write) or an EXR
        Merge shows its settings in the left column, as every other
        node does. The right side is the script's log."""
        app, at = self.app, self.at
        p = app._frame(self.BLOCK_TAB)
        app.tab_btns[self.BLOCK_TAB] = tk.Label(app)     # show() recolours one per tab
        lf, rf = app._two_col(p, "", "", lw=440)
        self.block_body = tk.Frame(lf, bg=at.BG)
        self.block_body.pack(fill="both", expand=True)
        # The Input's viewer: what is loaded, frame by frame -- the
        # preview shot. Shown while the Input is the open node.
        view = tk.Frame(rf, bg=at.BG)
        self.block_view = view
        self._view_info = tk.Label(view, text="", font=at.FSM, bg=at.BG,
                                   fg=at.G, anchor="w", justify="left")
        self._view_info.pack(fill="x", padx=16, pady=(10, 2))
        self._view_cv = tk.Canvas(view, bg="#050505", highlightthickness=1,
                                  highlightbackground=at.BD)
        self._view_cv.pack(fill="both", expand=True, padx=16, pady=(0, 6))
        # Its frames sit where every module's do: in the timeline bar
        # along the bottom of the window, the same strip of boxes.
        self._view_idx = 0
        tl = tk.Frame(app._tl_bar, bg=at.BG)
        app._tl_frames[self.BLOCK_TAB] = tl
        hdr = tk.Frame(tl, bg=at.BG)
        hdr.pack(fill="x")
        tk.Label(hdr, text="Frames", font=at.FM, bg=at.BG, fg=at.G,
                 anchor="w").pack(side="left")
        self._view_frame_lbl = tk.Label(hdr, text="", font=at.FM, bg=at.BG,
                                        fg="#666666")
        self._view_frame_lbl.pack(side="right")
        trow = tk.Frame(tl, bg=at.BG)
        trow.pack(fill="x")
        self._view_tl = app._timeline(trow, self._view_pick, fill=True,
                                      taller=True, show_numbers=True,
                                      get_frame_color=self._view_frame_colour)
        self._view_cv.bind("<Configure>", lambda _e: self._view_draw())
        self._view_state = {"path": None, "n": 0, "token": 0, "img": None}
        self.block_log = app._logw(rf, "Activity Log")
        self.block_view.pack(fill="both", expand=True,
                             before=self.block_log.master.master.pack_slaves()[0])
        self._block_for = None

    # ── the Input's viewer ───────────────────────────────────────────
    def _view_show(self, on=True):
        """The viewer and its timeline: on every node that is not a
        module -- the Input shows what it reads, an Output or a Merge
        what reaches it -- so no node opens on an empty page."""
        try:
            if not self.block_view.winfo_manager():
                self.block_view.pack(fill="both", expand=True)
        except Exception:
            pass

    def final_path(self):
        """The Output's result: the folder the last Run Chain wrote, if
        it is still there; else the cached result of the node before
        the Output (the stream as it stands). (None: nothing yet.)"""
        out = the(self.script, "output")
        p = self._outputs.get(out["id"]) if out else None
        if p and os.path.isdir(str(p)) and frame_files(p):
            return p
        if out:
            return self.cache_path(source_of(self.script, out["id"]))
        return None

    def _what_reaches(self, n):
        """An Output or a Merge in the viewer: for the Output the final
        image (final_path), for a Merge the result of the node before
        it; when that is not on disk, the nearest result before it,
        said to be what it is -- described as the Input is, for
        _view_open."""
        inp = the(self.script, "input")
        if n["type"] == "output":
            p = self.final_path()
            if p:
                who = ("Final image" if p == self._outputs.get(n["id"])
                       else "Final image (the node before the Output)")
                win = window_of_path(p)
                if win:
                    who += f"  \u00b7  frames {win[0] + 1}\u2013{win[1]}"
                return {"path": p, "colour": None, "who": who}
        p = self._upstream_path(n["id"])
        if not p or os.path.abspath(str(p)) == os.path.abspath(
                str(inp.get("path") or "")):
            d = dict(inp)
            if n["type"] == "output":
                d["who"] = "Not rendered yet \u2014 showing the Input. Render " \
                           "the Output for the final image"
            return d
        # which node's result this is (not always the one just before)
        cur, name = source_of(self.script, n["id"]), None
        while cur:
            m = node(self.script, cur)
            q = self.cache_path(cur) or self._outputs.get(cur)
            if q and os.path.abspath(str(q)) == os.path.abspath(str(p)):
                name = _LABEL.get(m["type"], "the node before")
                break
            cur = source_of(self.script, cur)
        who = f"From {name or 'the node before'}"
        win = window_of_path(p)
        if win:
            who += f"  \u00b7  frames {win[0] + 1}\u2013{win[1]}"
        return {"path": p, "colour": None, "who": who}

    def _view_pick(self, i):
        """A box on the timeline was clicked."""
        self._view_idx = int(i)
        self._view_load()

    # ── one playhead for every node ──────────────────────────────────
    # Each module has a timeline of its own; the graph keeps them on
    # the same frame. Frame 10 on the Input is frame 10 on whatever
    # node is opened next. And a timeline opens on the WHOLE shot: the
    # range slider is set to the clip's full length when a clip is
    # first shown in a module (the modules' own default is a 22-frame
    # window).
    TIMELINES = {"exr": "exr_frame_cb", "smudge": "sm_frame_cb",
                 "organic": "organic_frame_cb", "fixframes": "ff_frame_cb",
                 "sam": "sam_frame_cb", "upscale": "_usc_tl_proxy",
                 "upstudio": "_ups_tl_proxy", "detail": "_det_tl_proxy"}
    RANGE_BARS = {"smudge": "sm_range_bar", "organic": "organic_range_bar",
                  "fixframes": "ff_range_bar", "upscale": "usc_range_bar",
                  "upstudio": "ups_range_bar", "detail": "det_range_bar",
                  "exr": "exr_range_bar", "sam": "sam_range_bar"}

    # ── every node looks like the next one ───────────────────────────
    # The modules were built one at a time and each grew its own bottom
    # strip. As nodes of one graph they get the same three things in
    # the same place: a range slider, a numbered full-width timeline
    # (App.UNIFORM_TABS draws them alike) under one "Frames" heading,
    # and a small Activity Log.
    LOGS = {"exr": "elog", "smudge": "sm_log_txt",
            "organic": "organic_log_txt", "fixframes": "ff_log_txt",
            "sam": "sam_log_txt", "upscale": "usc_log",
            "upstudio": "ups_log", "detail": "det_log"}
    OWN_BARS = ("exr", "sam")      # sliders this class adds (and sizes)

    def _add_range_bar(self, key, timeline):
        """A range slider at the top of a timeline strip that has none.
        `timeline()` -> the timeline it spans."""
        app = self.app
        host = app._tl_frames[key]
        old = list(host.winfo_children())
        bar = app._maya_range_bar(host, lambda: [timeline()])
        new = [c for c in host.winfo_children() if c not in old]
        if new and old:
            new[0].pack_forget()
            new[0].pack(fill="x", pady=(0, 4), before=old[0])
        return bar

    # Each module's own "Run" (render the whole clip from this tab).
    # In the graph a node is run by Run to Selected, Run Chain or Run
    # on shots -- a second way to render, from inside the node, wrote
    # outside the cache and the publish. Preview buttons stay.
    RUN_BUTTONS = ("eb", "sm_run_btn", "organic_run_btn", "ff_fix_btn",
                   "sam_btn", "usc_run_btn", "ups_run_btn", "det_run_btn")

    # SAM 3's own Wipe (and its direction menu): the viewport's Compare
    # bar is the one compare in the graph, on both SAM 3 nodes.
    # (Its "Preview mask on frame" stays: one frame, straight from the
    # panel's settings, nothing cached -- the quick way to tune. What
    # it finds is shown by the viewport's Compare: _sam_no_wipe.)
    # SAM 3's "Open output folder" goes too: a node's frames are in the
    # cache, and the Output node is where a script's result lands.
    OWN_COMPARES = ("sam_wipe_btn", "sam_jump",
                    # every studio's own Wipe and Diff (ROI stays)
                    "organic_wipe_btn", "organic_diff_btn",
                    "usc_wipe_btn", "usc_diff_btn")

    def _one_compare(self):
        """One compare for every node -- the viewport's. The studios'
        own wipes are taken out of play: their Wipe / Diff buttons are
        hidden (_hide_run_buttons), and their viewers show the result
        whole (the wipe they draw is held at the left edge, wherever
        it is dragged)."""
        app = self.app
        cls = type(app)
        for name in ("_usc_wipe_t", "_ups_wipe_t", "_det_wipe_t"):
            try:
                app.__dict__.pop(name, None)
                setattr(cls, name, property(lambda s: 0.0,
                                            lambda s, v: None))
            except Exception:
                pass
        for attr, modes in (("_usc_mode", ("diff",)), ("_ups_mode", ("diff",)),
                            ("_det_mode", ("diff",))):
            if getattr(app, attr, None) in modes:
                setattr(app, attr, "wipe")
        if getattr(app, "organic_mode", None) in ("wipe", "diff"):
            app.organic_mode = "edit"

    def _plain_ticks(self, root=None):
        """Every tick box as Lens Studio's: white words, the box dark
        with a clear mark. ("Add as EXR layer" keeps its red.)"""
        at = self.at
        red = getattr(at, "LAYER_FG", "#FF4444")

        def walk(w):
            for c in w.winfo_children():
                if c.winfo_class() == "Checkbutton":
                    try:
                        layer = str(c.cget("text")).strip() == self.ADD_LAYER
                        fg = red if layer else at.W
                        c.configure(fg=fg, activeforeground=fg,
                                    selectcolor="#2A2A14", bd=0,
                                    highlightthickness=0,
                                    font=getattr(at, "LAYER_FONT", at.FSM)
                                    if layer else at.FSM)
                    except Exception:
                        pass
                walk(c)
        try:
            walk(root or self.app)
        except Exception:
            pass

    def _hide_run_buttons(self):
        hide = list(self.RUN_BUTTONS + self.OWN_COMPARES)
        for attr in ("_ups_mode_btns", "_det_mode_btns"):
            for mode, b in (getattr(self.app, attr, None) or {}).items():
                if mode in ("wipe", "diff"):
                    hide.append(b)
        for name in hide:
            b = getattr(self.app, name, None) if isinstance(name, str) \
                else name
            if b is None:
                continue
            try:
                for forget in (b.pack_forget, b.grid_forget, b.place_forget):
                    try:
                        forget()
                    except Exception:
                        pass
                # (a module that shows its button again -- after a scan,
                # on a mode change -- finds nothing happens)
                b.pack = b.pack_configure = b.grid = b.place = \
                    lambda *a, **k: None
            except Exception:
                pass

    def _uniform_tabs(self):
        app = self.app
        try:
            for key in self.OWN_BARS:
                name = self.TIMELINES[key]
                setattr(app, self.RANGE_BARS[key], self._add_range_bar(
                    key, lambda name=name: getattr(app, name, None)))
            self._view_rb = self._add_range_bar(
                self.BLOCK_TAB, lambda: self._view_tl)
        except Exception:
            self._view_rb = None
        self._hide_run_buttons()
        self._add_render_buttons()
        self._one_compare()
        self._plain_ticks()
        # Compare: one bar on every node's viewer (compare_view.py)
        try:
            from compare_view import CompareView
            self.compare = CompareView(self)
            self.compare.install([m for m in dict.fromkeys(_MODULE.values())
                                  if m] + [self.BLOCK_TAB])
        except Exception:
            self.compare = None
        # one heading over every timeline
        def walk(w):
            for c in w.winfo_children():
                if isinstance(c, tk.Label) and str(c.cget("text")) in (
                        "Analysed frames", "Input frames", "Work frames"):
                    c.configure(text="Frames")
                walk(c)
        for host in app._tl_frames.values():
            try:
                walk(host)
            except Exception:
                pass
        # Fix Missing Frames' log has no heading
        try:
            box = app.ff_log_txt.master
            tk.Label(box.master, text="Activity Log", font=self.at.FSM,
                     bg=self.at.BG, fg=self.at.G).pack(
                anchor="w", padx=16, pady=(6, 2), before=box)
        except Exception:
            pass
        # Lens Studio's log is a fold-away called "Log"
        try:
            for c in app._organic_log_arrow.master.winfo_children():
                if isinstance(c, tk.Label) and str(c.cget("text")) == "Log":
                    c.configure(text="Activity Log")
        except Exception:
            pass

    PANEL_W = 420                  # the settings column: Expansion Studio's

    def _tab_split(self, key):
        """The divider between a tab's settings column and its viewer."""
        def find(w, depth=0):
            for c in w.winfo_children():
                if c.winfo_class() == "Panedwindow" \
                        and str(c.cget("orient")) == "horizontal":
                    return c
                if depth < 4:
                    r = find(c, depth + 1)
                    if r is not None:
                        return r
            return None
        try:
            return find(self.app.tabs[key])
        except Exception:
            return None

    def _uniform_panel(self, key):
        """Every node's settings column is as wide as Expansion
        Studio's (each module had its own width)."""
        try:
            want = self.PANEL_W
            ref = self._tab_split("upscale")
            if ref is not None and ref.winfo_ismapped():
                want = int(ref.sash_coord(0)[0])      # where the user has it
                self._panel_w = want
            want = self.__dict__.get("_panel_w", want)
            pw = self._tab_split(key)
            if pw is None:
                return
            if pw.winfo_width() < want + 200:
                pw.update_idletasks()        # (a tab just shown: lay it out)
            if pw.winfo_width() < want + 200:
                return
            if abs(int(pw.sash_coord(0)[0]) - want) > 1:
                pw.sash_place(0, want, 1)
        except Exception:
            pass

    def _watch_models(self):
        """Expansion Studio's model tiles: when Wan inpaint is switched
        on while the node holds only a few rendered frames, say what to
        do (it is given the whole shot)."""
        app = self.app
        plain = getattr(app, "_usc_models_changed", None)
        if plain is None:
            return

        def changed(*a, **k):
            out = plain(*a, **k)
            try:
                self._whole_shot_hint()
            except Exception:
                pass
            # a preview came up, changed or went: Compare shows it
            cmp_ = getattr(self, "compare", None)
            if cmp_ is not None and cmp_.on.get() \
                    and not self.__dict__.get("_cmp_pv_job"):
                def go():
                    self._cmp_pv_job = None
                    try:
                        cmp_.refresh()
                    except Exception:
                        pass
                self._cmp_pv_job = app.after(80, go)
            return out
        app._usc_models_changed = changed

    def _whole_shot_hint(self):
        app = self.app
        n = node(self.script, self.sel) if self.sel else None
        if n is None or n["type"] != "upscale" \
                or app._pipeline_state is not None:
            return
        on = any(getattr(app, "_usc_sel", {}).get(m)
                 for m in WHOLE_SHOT_MODELS)
        if on and window_of_path(self._loaded_preview.get("upscale")):
            self.say("Wan inpaint is given the whole shot, heads and tails "
                     "too \u2014 this node holds only a few rendered frames. "
                     "Press Run to Selected: it will render every frame up "
                     "to here.", err=True)

    # ── one layout for every node ────────────────────────────────────
    # Every node's tab is the same: the settings column on the left at
    # one width, its viewer on the right, and along the bottom of the
    # window -- outside the tabs, so it never moves -- ONE Activity Log
    # and the node's timeline with its range slider, one height for all.
    # The modules' own logs are hidden; what they say is written to the
    # shared log, under the node's name.
    SHARED_LOG_LINES = 4
    STRIP_ROW_H = 24             # the "Frames" row of every timeline
    # Drawing a module repaints from scratch; opening a node sets its
    # settings one by one and each setting used to repaint it -- the
    # Upscale Studio drew its viewer and frequency graph five times
    # over. While a node opens these are run once, at the end.
    PAINTERS = ("_ups_draw", "_ups_freq_refresh", "_ups_redraw_tiles",
                "_ups_models_changed", "_det_draw", "_det_freq_refresh",
                "_det_redraw_tiles", "_det_models_changed",
                "_usc_redraw_tiles", "_usc_models_changed",
                "_organic_redraw", "_sam_redraw", "_ff_redraw")
    _batch = None

    def _batched(self, fn):
        """Run fn with the modules' repaints held back, then repaint
        each once."""
        if self._batch is not None:
            return fn()
        self._batch = {}
        try:
            return fn()
        finally:
            pending, self._batch = self._batch, None
            if pending:
                try:
                    self.app.update_idletasks()      # final sizes first
                except Exception:
                    pass
                for f in pending.values():
                    try:
                        f()
                    except Exception:
                        pass

    def _one_layout(self):
        app, at = self.app, self.at
        # repaints held back while a node opens
        for name in self.PAINTERS:
            fn = getattr(app, name, None)
            if fn is None:
                continue

            def held(*a, _fn=fn, _name=name, **k):
                if self._batch is not None and not a and not k:
                    self._batch[_name] = _fn
                    return None
                return _fn(*a, **k)
            setattr(app, name, held)
        # one Activity Log, above the timeline, for every node
        bar = app._tl_bar
        # A grip along the top of the log: drag it up for more lines,
        # down for fewer -- the same handle the settings column has,
        # turned on its side.
        grip = tk.Frame(bar, bg="#2A2A2A", height=7, cursor="sb_v_double_arrow")
        grip.pack(fill="x", padx=12, pady=(4, 0))
        grip.pack_propagate(False)
        dots = tk.Label(grip, text="\u00b7\u00b7\u00b7", font=("Helvetica Neue", 7),
                        bg="#2A2A2A", fg="#666666", cursor="sb_v_double_arrow")
        dots.place(relx=0.5, rely=0.5, anchor="center")
        box = tk.Frame(bar, bg=at.BG)
        box.pack(fill="x", padx=12, pady=(0, 0))
        tk.Label(box, text="Activity Log", font=at.FSM, bg=at.BG,
                 fg=at.G, anchor="w").pack(fill="x")
        holder = tk.Frame(box, bg=at.S2, highlightthickness=1,
                          highlightbackground=at.BD)
        holder.pack(fill="x")
        txt = tk.Text(holder, bg=at.S2, fg=at.G, font=at.FM, bd=0,
                      highlightthickness=0, wrap="word", state="disabled",
                      padx=8, pady=4, height=self.SHARED_LOG_LINES)
        txt.pack(side="left", fill="both", expand=True)
        try:
            app._mk_scrollbar(holder, txt).pack(side="right", fill="y")
        except Exception:
            pass
        # held to its lines (the scrollbar would ask for far more)
        try:
            from tkinter import font as tkfont
            line = tkfont.Font(font=txt.cget("font")).metrics("linespace")
        except Exception:
            line = 15
        holder.configure(height=self.SHARED_LOG_LINES * line + 12)
        holder.pack_propagate(False)
        self._log_holder, self._log_line = holder, line
        drag = {}

        def press(e):
            drag.update(y=e.y_root, h=holder.winfo_height())

        def move(e):
            if "y" not in drag:
                return
            h = drag["h"] + (drag["y"] - e.y_root)         # up = more
            lo = 2 * line + 12
            hi = max(lo, app.winfo_height() // 2)
            holder.configure(height=int(min(hi, max(lo, h))))

        def hover(on):
            c = ("#383838", "#AAAAAA") if on else ("#2A2A2A", "#666666")
            grip.configure(bg=c[0])
            dots.configure(bg=c[0], fg=c[1])
        for w in (grip, dots):
            w.bind("<Button-1>", press)
            w.bind("<B1-Motion>", move)
            w.bind("<Enter>", lambda e: hover(True))
            w.bind("<Leave>", lambda e: hover(False))
        for tag, col in (("ok", getattr(at, "GR", "#66CC66")),
                         ("err", getattr(at, "RB", "#E0584F")),
                         ("hi", at.W), ("dim", "#5A5A5A"),
                         ("who", "#777777")):
            txt.tag_configure(tag, foreground=col)
        self.shared_log = txt
        # what the modules (and the graph) log is written there
        sources = {}
        for module, name in self.LOGS.items():
            w = getattr(app, name, None)
            if w is not None:
                t = [t for t, m in _MODULE.items() if m == module]
                sources[w] = _LABEL.get(t[0], module) if t else module
        sources[self.block_log] = ""
        plain = app.log

        import threading

        def log(w, msg, tag="dim"):
            who = sources.get(w)
            if who is None:
                return plain(w, msg, tag)
            if threading.current_thread() is not threading.main_thread():
                return plain(w, msg, tag)    # (it comes back on the Tk loop)
            # the module's own log keeps its lines (hidden, but what it
            # reads back), and the shared one shows them
            if w is not self.block_log:
                plain(w, msg, tag)
            return plain(txt, f"{who}  \u2502  {msg}" if who else msg, tag)
        app.log = log
        self._hide_module_logs()
        # the vertical splits the modules reset when shown had the log
        # as their bottom pane: only the viewer is redrawn now
        def safe(fn):
            def run():
                try:
                    fn()
                except Exception:
                    pass
            return run

        def exr_reset():
            vp = app._exr_vpaned
            vp.update_idletasks()
            total = vp.winfo_height()
            if total > 320 and len(vp.panes()) > 1:
                vp.sash_place(0, 0, max(120, total - 150))
            app._e2m_draw_preview()
        app._exr_reset_sash = safe(exr_reset)
        for key, draw in (("_usc_reset_sash", "_usc_display"),
                          ("_ups_reset_sash", "_ups_draw"),
                          ("_det_reset_sash", "_det_draw")):
            if hasattr(app, draw):
                setattr(app, key, safe(lambda d=draw: getattr(app, d)()))
        # every timeline: the same rows, a frame counter, and it follows
        # the shared frame and span the moment its clip lands
        self._strip_lbls = {}
        for key, host in app._tl_frames.items():
            self._even_strip(key, host)
        for module, name in self.TIMELINES.items():
            tl = getattr(app, name, None)
            if tl is not None and hasattr(tl, "set_frames"):
                plain_sf = tl.set_frames

                def set_frames(frames, _p=plain_sf, _m=module):
                    out = _p(frames)
                    if self._docked == _m:
                        app.after_idle(lambda: self._follow_frame(_m))
                    return out
                tl.set_frames = set_frames
        for module, name in self.RANGE_BARS.items():
            rb = getattr(app, name, None)
            if rb is not None and hasattr(rb, "set_n") \
                    and module not in self.OWN_BARS:
                plain_n = rb.set_n

                def set_n(n, _p=plain_n, _m=module):
                    out = _p(n)
                    if self._docked == _m:
                        app.after_idle(lambda: self._apply_range(_m))
                    return out
                rb.set_n = set_n

    def _hide_module_logs(self):
        """Take each module's own log off its tab: its pane where it has
        one (the viewer gets the room), else the box and its heading."""
        app = self.app
        boxes = [getattr(app, n, None) for n in self.LOGS.values()]
        boxes.append(self.block_log)
        for w in boxes:
            if w is None:
                continue
            box = w.master
            pane, x = None, box
            while x is not None and x.master is not None:
                if x.master.winfo_class() == "Panedwindow":
                    pane = x
                    break
                x = x.master
            pw = pane.master if pane is not None else None
            if pw is not None and str(pw.cget("orient")) == "vertical" \
                    and len(pw.panes()) > 1 and self._only_log(pane, box):
                try:
                    pw.forget(pane)
                    # the drag handles of the sash that went with it
                    left = len(pw.panes()) - 1
                    handles = [c for c in pw.winfo_children()
                               if isinstance(c, tk.Label)
                               and str(c.cget("text")) == "\u00b7\u00b7\u00b7"]
                    for c in handles[left:]:
                        c.place_forget()
                        c.lower()
                except Exception:
                    pass
                continue
            self._hide_box(box)
        # Lens Studio's fold-away "Log" row
        try:
            app._organic_log_arrow.master.pack_forget()
        except Exception:
            pass

    @staticmethod
    def _only_log(pane, box):
        """Is this pane the log and its heading, nothing else?"""
        def walk(w):
            for c in w.winfo_children():
                if c is box:
                    continue
                if c.winfo_manager() and c.winfo_class() not in (
                        "Label", "Frame") and not walk_ok(c):
                    return False
                if c.winfo_class() == "Frame" and c.winfo_manager() \
                        and not walk(c):
                    return False
            return True

        def walk_ok(c):
            return c.winfo_class() in ("Scrollbar", "TScrollbar", "Canvas") \
                and c.master is box
        return walk(pane)

    @staticmethod
    def _hide_box(box):
        """pack_forget a log's box and the heading packed just before it."""
        try:
            sl = box.master.pack_slaves()
            i = sl.index(box) if box in sl else -1
            if i > 0:
                prev = sl[i - 1]
                text = ""
                if isinstance(prev, tk.Label):
                    text = str(prev.cget("text"))
                else:
                    labels = [c for c in prev.winfo_children()
                              if isinstance(c, tk.Label)]
                    text = str(labels[0].cget("text")) if labels else ""
                if text in ("Activity Log", "Log", "Script log"):
                    prev.pack_forget()
            box.pack_forget()
        except Exception:
            pass

    def _even_strip(self, key, host):
        """Every timeline strip alike: its "Frames" row one height, the
        module's own counter there replaced by the shared one."""
        at = self.at
        for row in host.pack_slaves():
            if not isinstance(row, tk.Frame):
                continue
            labels = [c for c in row.winfo_children()
                      if isinstance(c, tk.Label)]
            if not any(str(c.cget("text")) == "Frames" for c in labels):
                continue
            row.configure(height=self.STRIP_ROW_H)
            row.pack_propagate(False)
            # (the modules spaced their rows a pixel or two apart)
            for c in host.pack_slaves():
                try:
                    c.pack_configure(pady=(0, 4) if c is host.pack_slaves()[0]
                                     else 0)
                except Exception:
                    pass
            if key == self.BLOCK_TAB:
                return
            for c in labels:
                try:
                    if c.winfo_manager() == "pack" \
                            and c.pack_info().get("side") == "right":
                        c.pack_forget()
                except Exception:
                    pass
            for c in row.winfo_children():      # buttons not cut short
                if isinstance(c, tk.Frame):
                    for b in c.winfo_children():
                        if isinstance(b, tk.Label):
                            try:
                                b.configure(width=0)
                            except Exception:
                                pass
            lbl = tk.Label(row, text="", font=at.FM, bg=at.BG, fg="#666666")
            lbl.pack(side="right")
            self._strip_lbls[key] = lbl
            return

    def _strip_label(self, module):
        lbl = self.__dict__.get("_strip_lbls", {}).get(module)
        if lbl is None:
            return
        try:
            n = self.frame_count()
            if not n:
                tl = getattr(self.app, self.TIMELINES.get(module, ""), None)
                n = tl.frame_count() if tl is not None else 0
            lbl.configure(text=f"frame {int(self._frame) + 1} / {n}"
                          if n else "")
        except Exception:
            pass

    _frame = 0

    # One span for every node, like the playhead: counted in the whole
    # shot, set by dragging any module's range slider, and back to the
    # whole shot only when the shot changes. None = the whole shot.
    _range = None

    def _range_picked(self, bar, v0, v1):
        """The user dragged a range slider (any module's)."""
        if bar is self.__dict__.get("_view_rb"):
            m = self._view_tl.frame_count()
            self._range = None if (v0, v1) == (0, m) else (int(v0), int(v1))
            return
        for module, name in self.RANGE_BARS.items():
            if getattr(self.app, name, None) is bar:
                off = self._clip_offset(module)
                tl = getattr(self.app, self.TIMELINES.get(module, ""), None)
                try:
                    m = tl.frame_count()
                except Exception:
                    m = 0
                # the whole of what is shown = no span of the user's own
                self._range = None if (m and (v0, v1) == (0, m)
                                       and not off) \
                    else (int(v0) + off, int(v1) + off)
                return

    def _apply_range(self, module):
        """Put the shared span on a module's slider: the part of it the
        module's clip holds (all of the clip when they do not meet)."""
        app = self.app
        tl = getattr(app, self.TIMELINES.get(module, ""), None)
        rb = getattr(app, self.RANGE_BARS.get(module, ""), None)
        try:
            m = tl.frame_count()
            if not m:
                return
            off = self._clip_offset(module)
            lo, hi = self._range or (0, 10 ** 9)
            a, b = max(0, lo - off), min(m, hi - off)
            if b - a < 1:
                a, b = 0, m
            if rb is None:
                return tl.set_view(a, b)
            if module in self.OWN_BARS:
                sized = self.__dict__.setdefault("_bar_n", {})
                if sized.get(module) != m:
                    rb.set_n(m)
                    sized[module] = m
            if tuple(rb.get_range()) != (a, b):
                rb.set_view(a, b)
        except Exception:
            pass

    def _apply_view_range(self):
        """The shared span on the Input's own slider."""
        try:
            rb, m = self._view_rb, self._view_tl.frame_count()
            if rb is None or not m:
                return
            if self.__dict__.get("_view_rb_n") != m:
                rb.set_n(m)
                self._view_rb_n = m
            lo, hi = self._range or (0, m)
            a, b = max(0, lo), min(m, hi)
            if b - a < 1:
                a, b = 0, m
            if tuple(rb.get_range()) != (a, b):
                rb.set_view(a, b)
        except Exception:
            pass

    def _clip_offset(self, module):
        """Where the clip a module shows starts in the shot: 0, or the
        first frame of a run on a few frames."""
        w = window_of_path(self._loaded_preview.get(module))
        return w[0] if w else 0

    def _frame_picked(self, timeline, i):
        """The user moved a playhead (any module's, or the Input's).
        The shared frame is counted in the whole shot: a module showing
        a few rendered frames starts part-way in."""
        off = 0
        for module, name in self.TIMELINES.items():
            if getattr(self.app, name, None) is timeline:
                off = self._clip_offset(module)
                break
        f = int(i) + off
        if f != self._frame:
            self._frame = f
            self._compare_soon(120)
            if self._docked in self.__dict__.get("_strip_lbls", {}):
                self._strip_label(self._docked)
            # the boxes are green for the frame in view: look again
            if not self.__dict__.get("_recolour_due"):
                self._recolour_due = True

                def again():
                    self._recolour_due = False
                    if self.app._pipeline_state is None:
                        self.redraw()
                self.app.after(250, again)

    def _follow_frame(self, module):
        """Bring the module being shown onto the shared frame and span.
        A module that loads its clip on a thread calls this again when
        the frames land (_one_layout hooks its timeline's set_frames and
        its slider's set_n) -- nothing is polled or put back on a timer."""
        app = self.app
        tl = getattr(app, self.TIMELINES.get(module, ""), None)
        if tl is None:
            return
        try:
            n = tl.frame_count()
        except Exception:
            return
        self._strip_label(module)
        if not n:
            return
        self._apply_range(module)
        want = min(max(0, int(self._frame) - self._clip_offset(module)), n - 1)
        try:
            if tl.current() != want:
                tl.go(want)
        except Exception:
            pass

    def _view_open(self, n):
        """Point the viewer at the Input's file (a frame folder or a
        movie) and show its first frame."""
        import shot_tracker
        st = self._view_state
        p = n.get("path")
        self._view_show(True)
        if p != st["path"] or n.get("colour") != st.get("colour"):
            st.update(path=p, colour=n.get("colour"), n=0, key=None, fps=24.0,
                      img=None, names=[])
            self._view_idx = 0
            self._view_tl.set_frames([])
            self._view_draw()
        self._apply_view_range()
        if not p or not os.path.exists(p):
            self._view_info.configure(
                text="Nothing to show: no input is loaded." if not p else
                     f"Not on this Mac: {p}")
            self._view_frame_lbl.configure(text="")
            return
        sh = n.get("shot")
        who = n.get("who") or ""
        if who:
            pass
        elif n.get("preview"):
            who = f"Preview shot {n['preview']}"
        elif sh and sh.get("shot"):
            who = f"Shot {sh['shot']}"
        elif sh:
            who = shot_tracker.context_name(sh)
        pv = (n.get("publish") or {}).get("version")
        if pv:
            who += f"  \u00b7  publish v{int(pv):03d}"
        st["who"] = who
        self._view_info.configure(text=(who + "  \u00b7  " if who else "")
                                  + "reading\u2026")
        app = self.app

        def probe():
            if os.path.isdir(p):
                names = frame_files(p)
                key = None
                try:
                    key = app._resolve_input_colour(
                        n.get("colour") or app.CS_AUTO, p, names)[0]
                except Exception:
                    pass
                return {"names": names, "n": len(names), "key": key}
            fps = 24.0
            try:
                fps = float(app._ff_probe_fps(p) or 24.0)
                info = app._x264_probe(p)
                cnt = int(info.get("nb_frames") or 0) or int(
                    round(float(info.get("duration") or 0) * fps))
            except Exception:
                cnt = 0
            transfer = ""
            try:
                transfer = app._ups_probe_transfer(p)
            except Exception:
                pass
            return {"names": [], "n": max(cnt, 1), "fps": fps, "key": None,
                    "transfer": transfer}

        def done(res, err):
            if st["path"] != p:
                return
            if err or not res:
                return self._view_info.configure(
                    text=f"Could not read {p}: {err}")
            fresh = self._view_tl.frame_count() != res["n"]
            st.update(res)
            if fresh:
                self._view_tl.set_frames(
                    st["names"] or [f"frame {i + 1}" for i in range(st["n"])])
                self._apply_view_range()     # the shared span on it
            # the frame the user is on, wherever they were last
            self._view_idx = min(max(0, int(self._frame)), st["n"] - 1)
            self._view_tl.select(self._view_idx)
            self._view_load()
        self._bg(probe, done)

    def _view_load(self):
        """Read the frame the slider is on (off the Tk thread)."""
        st = self._view_state
        p, n = st.get("path"), st.get("n") or 0
        if not p or not n:
            return
        k = min(max(0, int(self._view_idx)), n - 1)
        st["token"] += 1
        token = st["token"]
        app = self.app
        extra = ""
        if os.path.isdir(p):
            try:
                extra = "  \u00b7  read as " + app._cs_name(st["key"])
            except Exception:
                pass
        self._view_frame_lbl.configure(text=f"frame {k + 1} / {n}")
        self._view_info.configure(
            text=(st.get("who") + "  \u00b7  " if st.get("who") else "")
            + f"{n} frame(s)" + (f" ({n / st.get('fps', 24.0):.1f} s)"
                                 if not os.path.isdir(p) else "") + extra
            + f"  \u00b7  {os.path.basename(str(p).rstrip(os.sep))}")

        def work():
            # Shown the way MOV <-> EXR shows a frame: the values the
            # nodes will be handed (the working space), through that
            # module's own display step (its exposure and gamma too).
            from PIL import Image
            if os.path.isdir(p):
                arr = app._ups_raw_float(os.path.join(p, st["names"][k]))
                lin = app._cs_to_lin709(arr[:, :, :3], st.get("key") or "linear")
                return Image.fromarray(app._e2m_exposed_display(lin))
            app._m2e_src_transfer = st.get("transfer") or ""
            app.m2e_legal_sdr = True          # as the MOV -> EXR node writes it
            m = app._m2e_frame_values(
                p, the(self.script, "input").get("colour") or app.CS_AUTO,
                app.CS_NAMES[WORKING_CS], "16-bit half",
                at=k / (st.get("fps") or 24.0))
            st["key"] = None
            return Image.fromarray(app._e2m_exposed_display(m["lin709"]))

        def done(img, err):
            if token != st["token"]:
                return                        # the slider moved on
            if err or img is None:
                self._view_info.configure(
                    text=f"Could not read frame {k + 1}: {err}")
                return
            st["img"] = img
            self._view_draw()
        self._bg(work, done)

    def _n_image(self, path):
        """A frame's normals as the usual blue-ish picture: its N.R/G/B
        layer, or (a normal picture on its own) its R, G, B. None if it
        cannot be read."""
        import numpy as np
        from PIL import Image
        import depth_node as dn
        import normals_node as mn
        try:
            hdr, chans = dn.read_exr(path)
            names = [f"{mn.LAYER}.{c}" for c in "RGB"]
            if not all(c in chans for c in names):
                names = list("RGB")
            hdr2 = dict(hdr)
            hdr2["channels"] = {c: hdr["channels"][k]
                                for c, k in zip("RGB", names)}
            a = dn.exr_rgb(hdr2, {c: chans[k] for c, k in zip("RGB", names)})
        except Exception:
            return None
        if float(np.nanmin(a)) < -0.01:           # -1..1: to a picture
            a = a * 0.5 + 0.5
        return Image.fromarray((np.clip(np.nan_to_num(a), 0, 1) * 255
                                ).astype(np.uint8))

    def _z_image(self, folder, name, chan):
        """A frame's Z channel as a picture: grey (near white) or a heat
        map (near red), scaled by the folder's _adw_depth.json. None if
        the frame has no Z. (Called off the Tk thread.)"""
        import numpy as np
        from PIL import Image
        import depth_node as dn
        if chan == "n":
            return self._n_image(os.path.join(folder, name))
        z = dn.read_z(os.path.join(folder, name))
        if z is None:
            return None
        meta = dn.sidecar(folder)
        u = dn.to_display(z, meta)
        fin = z[np.isfinite(z)]
        units = {"distance": "", "inv_z": " (1/Z)"}.get(
            meta.get("convention"), " (normalised)")
        self._view_state["znote"] = (
            f"Z {float(fin.min()):.4g} … {float(fin.max()):.4g}{units}"
            if fin.size else "Z: no values")
        g = (np.clip(u, 0, 1) * 255).astype(np.uint8)
        if chan == "heat":
            import cv2
            return Image.fromarray(cv2.cvtColor(
                cv2.applyColorMap(g, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB))
        return Image.fromarray(g).convert("RGB")

    def _view_draw(self):
        from PIL import Image, ImageTk
        st, cv = self._view_state, self._view_cv
        cv.delete("all")
        img = st.get("img")
        if img is None:
            return
        w, h = max(8, cv.winfo_width()), max(8, cv.winfo_height())
        f = min(w / img.width, h / img.height)
        size = (max(1, int(img.width * f)), max(1, int(img.height * f)))
        st["photo"] = ImageTk.PhotoImage(img.resize(size, Image.BILINEAR))
        cv.create_image(w // 2, h // 2, image=st["photo"])

    def _block_log_add(self, msg):
        try:
            self.app.log(self.block_log, msg,
                         "err" if msg.startswith("\u2716") else
                         "ok" if msg.startswith("\u2713") else "hi")
        except Exception:
            pass

    def _block_refresh(self):
        """Rebuild the panel if the Input, Output or a Merge is the
        open node (its values changed)."""
        n = node(self.script, self.sel) if self.sel else None
        if n is not None and (n["type"] in ("input", "output", "merge")
                              or n["type"] in ESTIMATORS):
            self._block_panel(n)
        elif self._docked == self.BLOCK_TAB:
            self._block_panel(None)

    def _block_panel(self, n):
        app, at = self.app, self.at
        body = self.block_body
        for w in body.winfo_children():
            w.destroy()
        self._block_vars = {}

        def head(title, sub):
            tk.Label(body, text=title, font=("Futura", 14), bg=at.BG, fg=at.W,
                     anchor="w").pack(anchor="w", padx=16, pady=(14, 2))
            tk.Label(body, text=sub, font=at.FSM, bg=at.BG, fg=at.G, anchor="w",
                     justify="left", wraplength=400).pack(anchor="w", padx=16,
                                                          pady=(0, 8))

        def line(c, text, fg=None):
            tk.Label(c, text=text, font=at.FSM, bg=at.S, fg=fg or at.G, anchor="w",
                     justify="left", wraplength=360).pack(anchor="w", pady=(0, 3))

        def buttons(c, *pairs):
            row = tk.Frame(c, bg=at.S)
            row.pack(fill="x", pady=(2, 2))
            for text, cmd in pairs:
                app._mkbtn(row, text, cmd).pack(side="left", padx=(0, 4))

        def entry(c, value, apply):
            v = tk.StringVar(value=value)
            e = tk.Entry(c, textvariable=v, font=at.FSM, bg=at.S2, fg=at.W,
                         insertbackground=at.W, relief="flat",
                         highlightthickness=1, highlightbackground=at.BD)
            e.pack(fill="x", pady=(2, 4))
            e.bind("<Return>", lambda _e: apply(v.get()))
            e.bind("<FocusOut>", lambda _e: apply(v.get(), quiet=True))
            return v

        def choose(c, label, options, value, apply):
            from tkinter import ttk
            row = tk.Frame(c, bg=at.S)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=label, font=at.FSM, bg=at.S, fg=at.G, width=12,
                     anchor="w").pack(side="left")
            v = tk.StringVar(value=value)
            cb = ttk.Combobox(row, textvariable=v, values=options,
                              state="readonly", font=at.FSM, width=24)
            cb.pack(side="left", padx=4)
            cb.bind("<<ComboboxSelected>>", lambda _e: apply(v.get()))
            self._block_vars[label] = v
            return v

        def tick(c, text, value, apply):
            v = tk.BooleanVar(value=bool(value))
            tk.Checkbutton(c, text=text, variable=v, font=at.FSM, bg=at.S,
                           fg=at.W, selectcolor="#2A2A14", activebackground=at.S,
                           activeforeground=at.W, highlightthickness=0, bd=0,
                           cursor="hand2", anchor="w", wraplength=340,
                           justify="left",
                           command=lambda: apply(v.get())).pack(anchor="w")
            self._block_vars[text] = v
            return v

        self._block_for = n["id"] if n else None
        self._view_show()
        if n is None:
            return head("Node graph", "Click a node: its settings show here.")
        nid, t = n["id"], n["type"]
        if t == "input":
            self._view_open(n)
        elif t in ESTIMATORS and self.cache_path(nid):
            p = self.cache_path(nid)
            win = window_of_path(p)
            self._view_open({"path": p, "colour": None,
                             "who": f"{_LABEL[t]} result" + (
                                 f"  \u00b7  frames {win[0] + 1}\u2013{win[1]}"
                                 if win else "")})
        else:
            self._view_open(self._what_reaches(n))
        if t == "input":
            import shot_tracker
            head("Read \u2014 Input", "What the script reads. The same script "
                 "runs on any shot: nothing here is saved as part of its steps.")
            c = app._card(body, "Shot")
            sh = n.get("shot")
            if sh:
                pv = (n.get("publish") or {}).get("version")
                line(c, shot_tracker.shot_label(sh), at.W)
                line(c, "A file chosen by hand; the shot is still where the "
                        "Output and the work files go." if n.get("manual") else
                        (f"Latest publish: v{int(pv):03d}" if pv else
                         "Latest publish"))
            else:
                line(c, "No shot chosen.")
            if self.tracker_ready():
                pairs = [("Choose shot\u2026", self.pick_shot)]
                if sh:
                    pairs += [("Re-read publish",
                               lambda: self.set_shot(n["shot"]))]
                if sh and not self.shot_mode:
                    pairs += [("Forget the shot", lambda: self.set_node(
                        nid, shot=None, manual=None, publish=None))]
                buttons(c, *pairs)
                if sh:
                    line(c, "Not the right file (too long, the wrong "
                            "kind)? See everything published and choose.")
                    buttons(c, ("What is published\u2026",
                                self.show_publishes))
            else:
                line(c, "Shots come from shared storage or ShotGrid / Flow: "
                        "set them up once in Setup.")
                buttons(c, ("Open Setup", lambda: self.show_tool("setup")))
            c = app._card(body, "File")
            p = n.get("path")
            if p:
                line(c, str(p), at.W)
                kind, detail = input_format(p)
                if kind:
                    line(c, "Format:  " + kind, at.W)
                if os.path.isdir(p):
                    line(c, detail + "  Gold wire.")
                elif os.path.isfile(p):
                    line(c, detail + "  Converted by a MOV \u2192 EXR node. "
                                  "Red wire.")
                else:
                    line(c, "This path is not there (storage not mounted?).",
                         "#FF6666")
            else:
                line(c, "Nothing chosen yet.")
            if self.shot_mode and sh:
                line(c, "Shot Mode: the input is this shot's latest publish.")
            else:
                buttons(c, ("Movie\u2026", lambda: self.choose_input(movie=True)),
                        ("Frame folder\u2026",
                         lambda: self.choose_input(movie=False)))
            c = app._card(body, "Colour")
            choose(c, "Input colour", list(app.CS_IN_CHOICES),
                   n.get("colour") or app.CS_AUTO,
                   lambda v: self.set_node(
                       nid, colour=None if v == app.CS_AUTO else v))
            note = ""
            try:
                if p and os.path.isdir(p) and frame_files(p):
                    key, why, _h = app._resolve_input_colour(
                        n.get("colour") or app.CS_AUTO, p, frame_files(p))
                    note = (f"Read as {app._cs_name(key)}"
                            + (f" \u2014 {why}" if why else "") + ". ")
            except Exception:
                pass
            line(c, note + f"What the footage is. It is converted once to "
                 f"{app._cs_name(WORKING_CS)} \u2014 linear float \u2014 and "
                 "every node works in that. A node that sends frames to an AI "
                 "model encodes them for the model and brings the result back.")
        elif t == "output":
            head("Write \u2014 Output", "The script's one result: the last "
                 "node's frames, with the layers the nodes handed down.")
            c = app._card(body, "Folder")
            shot_out = bool(self.shot() and self.cfg().get("storage"))
            if n.get("path"):
                line(c, str(n["path"]), at.W)
                line(c, "Chosen by hand: the frames go straight in.")
            elif shot_out:
                line(c, "The shot's folder on shared storage, next version.",
                     at.W)
            else:
                line(c, f"{n.get('name') or OUT_NAME}_v## beside the input, "
                        "next version.", at.W)
            if self.shot_mode and shot_out:
                line(c, "Shot Mode: the output is this shot's.")
            else:
                buttons(c, ("Choose folder\u2026", self.choose_output),
                        ("Use the shot's folder" if shot_out else "Use the default",
                         lambda: self.set_node(nid, path=None)))
            last = self._outputs.get(nid)
            if last and os.path.isdir(last):
                line(c, f"Last written: {last}")
                buttons(c, ("Open folder", lambda: self._reveal_now(last)))
            c = app._card(body, "File name")
            line(c, "Files are written NAME.####.exr (Return to apply).")

            def name(v, quiet=False):
                v = "".join(ch for ch in v.strip() if ch.isalnum() or ch in "_-")
                if (v or None) != n.get("name") and not (v == OUT_NAME and not n.get("name")):
                    n.pop("name", None) if not v else n.__setitem__("name", v)
                    self.redraw()
                    if not quiet:
                        self._block_panel(n)
            entry(c, n.get("name") or OUT_NAME, name)
            c = app._card(body, "Colour")
            choose(c, "Output colour",
                   [OUT_SAME] + [app.CS_NAMES[k] for k in app.CS_KEYS],
                   n.get("colour") or OUT_SAME,
                   lambda v: self.set_node(
                       nid, colour=None if v == OUT_SAME else v))
            choose(c, "Bit depth", ["As the frames are", "16-bit half",
                                    "32-bit float"],
                   n.get("depth") or "As the frames are",
                   lambda v: self.set_node(
                       nid, depth=None if v.startswith("As") else v))
            line(c, "What is delivered: the frames leave "
                 f"{app._cs_name(WORKING_CS)} for this on the way out. "
                 f"{OUT_SAME}: whatever the Input was read as (a movie "
                 "input: the working space).")
            c = app._card(body, "Options")
            tick(c, "Keep each module's own folder too",
                 n.get("keep_intermediates"),
                 lambda on: self.set_node(nid, keep_intermediates=on))
            tick(c, "Register this output in ShotGrid when done",
                 n.get("publish"), lambda on: self.set_node(nid, publish=on))
        elif t == "depth":
            self._depth_panel(n, head, line, buttons, choose, entry, tick)
        elif t == "normals":
            self._normals_panel(n, head, line, buttons, choose, tick)
        elif t in ("motionblur", "retime"):
            self._motionblur_panel(n, head)
        elif t == "exrselect":
            self._exrselect_panel(n, head, line)
        elif t == "ofx":
            self._ofx_panel(n, head, line, buttons)
        else:
            head("EXR Merge", "The branch wired in from below becomes a named "
                 "layer of the stream passing through.")
            c = app._card(body, "Layer name")
            line(c, "The final EXR carries NAME.R / .G / .B beside the main "
                    "image (Return to apply).")

            def layer(v, quiet=False):
                v = clean_layer(v)
                if v != n.get("layer"):
                    n["layer"] = v
                    self.redraw()
                    if not quiet:
                        self._block_panel(n)
            entry(c, str(n.get("layer") or "layer"), layer)
            src = layer_source_of(self.script, nid)
            c = app._card(body, "Branch")
            line(c, (_LABEL[node(self.script, src)["type"]] + " feeds the layer.")
                 if src else "Nothing is wired to the layer input yet: drag a "
                             "branch's right dot onto this node's lower dot.")

    # ── Z Depth / Normals: panels built from the modules' own parts ──
    # (app._card, app._combo with its (i) tip, the modules' tick box):
    # short labels, the explanation behind the (i), as in every studio.
    def _p_combo(self, c, label, table, value, apply, tip=None):
        names = dict(table)
        v = self.app._combo(c, label, [t for _k, t in table],
                            default=names.get(str(value)), tip=tip, width=24)
        back = {t: k for k, t in table}
        v.trace_add("write", lambda *_: apply(back[v.get()]))
        self._block_vars[label] = v
        return v

    def _p_tick(self, c, text, value, apply, tip=None):
        app, at = self.app, self.at
        row = tk.Frame(c, bg=at.S)
        row.pack(fill="x", pady=2)
        v = tk.BooleanVar(value=bool(value))
        layer = text == self.ADD_LAYER          # red and bold, everywhere
        fg = getattr(at, "LAYER_FG", "#FF4444") if layer else at.W
        font = getattr(at, "LAYER_FONT", at.FSM) if layer else at.FSM
        tk.Checkbutton(row, text=text, variable=v, bg=at.S, fg=fg,
                       selectcolor="#2A2A14", activebackground=at.S,
                       activeforeground=fg, font=font, bd=0,
                       highlightthickness=0,
                       command=lambda: apply(v.get())).pack(side="left")
        if tip:
            i = tk.Label(row, text="ⓘ", font=at.FSM, bg=at.S,
                         fg="#555555", cursor="hand2")
            i.pack(side="left", padx=(6, 0))
            app._tooltip(tip)(i)
        self._block_vars[text] = v
        return v

    def _p_missing(self, n):
        """One line when the node's model is not installed yet (the
        install is in Setup & Install; a run fetches it if need be)."""
        try:
            ready, _said = estimator(n["type"]).status()
        except Exception:
            ready = True
        if not ready:
            tk.Label(self.block_body, font=self.at.FSM, bg=self.at.BG,
                     fg="#DDAA44", anchor="w", justify="left", wraplength=380,
                     text="Model not installed — Setup → Components "
                          "→ " + getattr(estimator(n["type"]), "SETUP_NAME",
                          _LABEL[n["type"]]) + " → Install."
                     ).pack(anchor="w", padx=16, pady=(0, 6))

    def _depth_panel(self, n, head, line, buttons, choose, entry, tick):
        """Z Depth's settings."""
        import depth_node as dn
        app, at, nid = self.app, self.at, n["id"]
        opts = dn.options(n)
        head("Z Depth", "Depth for every frame, as a Z channel.")
        self._p_missing(n)

        def put(key, value):
            st = dict(((n.get("settings") or {}).get("depth") or {}))
            if "look" in st:              # (the first version's setting)
                st.pop("look")
                st.update({k: opts[k] for k in ("layer", "convention")})
            st.pop("output", None)        # ("layer" says it now)
            st.setdefault("layer", opts["layer"])
            if st.get(key, opts.get(key)) == value and key in st:
                return
            st[key] = value
            self.set_node(nid, settings={"depth": st})
        c = app._card(self.block_body, "Depth")
        self._p_combo(c, "Values", dn.CONVENTIONS, opts["convention"],
                      lambda v: put("convention", v),
                      tip="What the Z channel holds.\n\n"
                          "Normalised, near = 1: 0–1 over the whole\n"
                          "clip. This is ZDefocus's “far = 0”.\n\n"
                          "1/Z and Distance: the clip's nearest point\n"
                          "is put at Near and its farthest at Far, in\n"
                          "scene units. A consistent depth, not a\n"
                          "measured one — the model knows near from\n"
                          "far, not metres.")
        for key, label in (("near", "Near"), ("far", "Far")):
            row = tk.Frame(c, bg=at.S)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=label, font=at.FSM, bg=at.S, fg=at.G, width=12,
                     anchor="w").pack(side="left")

            def apply(v, quiet=False, key=key):
                try:
                    x = float(v)
                except ValueError:
                    if not quiet:
                        self.say(f"{key.title()}: a number, please.", err=True)
                    return
                if x > 0 and x != float(opts[key]):
                    put(key, x)
            v = tk.StringVar(value=f"{opts[key]:g}")
            e = tk.Entry(row, textvariable=v, font=at.FSM, bg="#0D0D0D",
                         fg=at.W, insertbackground=at.W, relief="flat",
                         highlightthickness=1, highlightbackground=at.BD,
                         width=10)
            e.pack(side="left", padx=4, ipady=2)
            e.bind("<Return>", lambda _e, v=v, a=apply: a(v.get()))
            e.bind("<FocusOut>", lambda _e, v=v, a=apply: a(v.get(), quiet=True))
        self._p_tick(c, "Sky = far", opts["sky_far"],
                     lambda v: put("sky_far", bool(v)),
                     tip="On: nothing is farther than Far.\n"
                         "Off: what lies beyond the clip's far end\n"
                         "(the sky) is infinitely far.")
        c = app._card(self.block_body, "Quality")
        self._p_combo(c, "Detail", dn.QUALITY, opts["size"],
                      lambda v: put("size", v),
                      tip="The size the model looks at the frame.\n"
                          "Finer is slower and needs more memory.")
        self._p_combo(c, "Temporal", dn.TEMPORAL, opts["temporal"],
                      lambda v: put("temporal", v),
                      tip="On: steady from frame to frame (the model\n"
                          "reads 32 frames at a time).\n\n"
                          "Off: each frame on its own, scaled on its\n"
                          "own — for stills, or cuts inside the clip.\n"
                          "It can flicker.")
        self._p_tick(c, "Edge refine", opts["edge"],
                     lambda v: put("edge", bool(v)),
                     tip="Depth edges follow the plate's own edges\n"
                         "at full resolution.")
        c = app._card(self.block_body, "Output")
        self._p_tick(c, self.ADD_LAYER, opts["layer"],
                     lambda v: put("layer", bool(v)),
                     tip="On: the picture passes through in the main\n"
                         "channels — RGB(A) and every other channel\n"
                         "copied bit for bit — and the depth is added\n"
                         "as the layer “depth”: depth.Z (the values,\n"
                         "straight into ZDefocus) and depth.R / G / B\n"
                         "(the grey or heat picture below).\n\n"
                         "Off: the depth picture is the main image\n"
                         "(R, G, B grey or heat), with Z.")
        self._p_combo(c, "Depth as", dn.SHOWS, opts["show"],
                      lambda v: put("show", v),
                      tip="How depth.R / G / B look: grey (near white,\n"
                          "far black) or a heat map (near red, far\n"
                          "blue). The Z channel holds the values\n"
                          "either way. See it with the viewport's\n"
                          "Show dropdown.")

    ADD_LAYER = "Add as EXR layer"     # the one name for it, in every node

    def _view_card(self, n, modes):
        """Buttons for what the viewer shows of the node's result."""
        app, at = self.app, self.at
        c = app._card(self.block_body, "View")
        mode = self._view_state.get("chan", "rgb")
        if mode not in dict(modes):
            mode = self._view_state["chan"] = "rgb"
        row = tk.Frame(c, bg=at.S)
        row.pack(fill="x", pady=(2, 2))
        for key, text in modes:
            b = app._mkbtn(row, text, lambda k=key: self._view_chan(k),
                           bg="#1A0808" if key == mode else "#0D0D0D",
                           fg="#CC4444" if key == mode else at.G)
            try:
                tk.Label.configure(b._lbl, width=0, pady=4, padx=10)
            except Exception:
                pass
            b.pack(side="left", padx=(0, 4))

    def _view_chan(self, key):
        """The viewer: the picture, or a data layer of it (Z grey /
        heat, the normals)."""
        self._view_state["chan"] = key
        self._view_load()
        n = node(self.script, self.sel) if self.sel else None
        if n is not None and n["type"] in ESTIMATORS:
            self._block_panel(n)

    def render(self):
        """The Render button under every node's settings: what Run to
        Selected does -- the nodes before this one that are not cached
        are rendered, then this one with its settings as they are now.
        (On the Output it is Run Chain.)"""
        n = node(self.script, self.sel) if self.sel else None
        if n is not None and n["type"] == "output":
            return self.run()
        return self.execute()

    def _add_render_buttons(self):
        """A Render button fixed at the bottom of every node's settings
        column (each module's tab, and the Input / Output / Merge /
        Z Depth / Normals panel)."""
        app = self.app
        keys = [m for m in dict.fromkeys(_MODULE.values()) if m]
        for key in keys + [self.BLOCK_TAB]:
            try:
                pw = self._tab_split(key)
                if pw is None:
                    continue
                lf = app.nametowidget(pw.panes()[0])
                first = (lf.pack_slaves() or [None])[0]
                bar = tk.Frame(lf, bg=self.at.BG)
                b = app._mkbtn(bar, "▶  Render", self.render,
                               bg="#0A2A0A", fg="#66CC66")
                try:
                    tk.Label.configure(b._lbl, width=0, pady=8)
                except Exception:
                    pass
                b.pack(fill="x", padx=16, pady=(6, 8))
                if first is not None:
                    bar.pack(side="bottom", fill="x", before=first)
                else:
                    bar.pack(side="bottom", fill="x")
                self.__dict__.setdefault("render_btns", {})[key] = b
            except Exception:
                pass

    def _motionblur_panel(self, n, head):
        """AdjustMotionBlur's settings -- and Retime's, which are the
        same plus the speed."""
        import motionblur_node as mb
        import retime_node as rt
        from shutter_graphic import ShutterGraphic
        app, nid, t = self.app, n["id"], n["type"]
        retime = t == "retime"
        mod = rt if retime else mb
        key = "retime" if retime else "motionblur"
        opts = mod.options(n)
        if retime:
            head("Retime", "Changes the clip's speed — speeds up a "
                 "generation that came out in slow motion. RIFE makes the "
                 "moments between frames; the shutter blurs them as a "
                 "camera at that speed would.")
        else:
            head("AdjustMotionBlur", "Adds motion blur: RIFE makes the "
                 "moments between the frames, and each frame becomes the "
                 "average of what its shutter saw.")
        self._p_missing(n)

        def put(k, value):
            st = dict(((n.get("settings") or {}).get(key) or {}))
            if k in st and st[k] == value:
                return
            st[k] = value
            self.set_node(nid, settings={key: st})
        if retime:
            c = app._card(self.block_body, "Speed")
            speeds = list(rt.SPEEDS)
            if opts["speed"] not in dict(speeds):
                speeds.append((opts["speed"], f"{opts['speed']}×"))
            self._p_combo(c, "Speed", speeds, opts["speed"],
                          lambda v: put("speed", v),
                          tip="2× plays twice as fast: 120 frames become "
                              "60.\nA generation made at 60 fps meant for "
                              "24:\n2.5×. Below 1 slows the clip down "
                              "(RIFE\nmakes the frames in between).\n\n"
                              "The clip's length changes; frames are\n"
                              "numbered on from its first frame number.")
            fr = self.frame_count()
            if fr:
                tk.Label(c, text=f"{fr} frames in → "
                                 f"{rt.out_count(fr, float(opts['speed']))} "
                                 "frames out", font=self.at.FSM,
                         bg=self.at.S, fg=self.at.G,
                         anchor="w").pack(anchor="w", pady=(2, 0))
        c = app._card(self.block_body, "Shutter")
        g = ShutterGraphic(
            c, lambda: (opts["shutter"], opts["samples"], opts["weight"],
                        float(opts["speed"]) if retime else 1.0),
            lambda a: put("shutter", str(int(a))), bg=self.at.S)
        g.pack(anchor="w", pady=(2, 6))
        self._shutter_graphic = g
        shutters = list(mb.SHUTTERS)
        if opts["shutter"] not in dict(shutters):
            shutters.append((opts["shutter"], f"{opts['shutter']}°"))
            shutters.sort(key=lambda kv: float(kv[0]))
        self._p_combo(c, "Shutter", shutters, opts["shutter"],
                      lambda v: put("shutter", v),
                      tip="How long the shutter is open, centred on the\n"
                          "frame. Turn the disk, or pick here. 180° is\n"
                          "half a frame — the film look. 360° is a\n"
                          "whole frame; more smears across frames.\n\n"
                          "It adds to the blur already in the picture;\n"
                          "blur that is there cannot be taken away.")
        self._p_combo(c, "Weighting", mb.WEIGHTS, opts["weight"],
                      lambda v: put("weight", v),
                      tip="Even: every moment counts the same, as with\n"
                          "a real shutter.\n"
                          "Soft: the middle of the exposure counts most\n"
                          "— a gentler trail.")
        c = app._card(self.block_body, "Quality")
        self._p_combo(c, "Samples", mb.SAMPLES, opts["samples"],
                      lambda v: put("samples", v),
                      tip="How many moments are averaged for a frame\n"
                          "(the balls in the picture above). Too few\n"
                          "shows as steps in a fast move; each extra\n"
                          "one is another frame for RIFE to make."
                          + ("\nRetime adds more on its own when the\n"
                             "shutter spans several source frames."
                             if retime else ""))
        self._p_combo(c, "Flow scale", mb.SCALES, opts["scale"],
                      lambda v: put("scale", v),
                      tip="The size RIFE works out the motion at.\n"
                          "Auto: full up to 2K, half above — RIFE's\n"
                          "own advice for 4K. The picture itself is\n"
                          "always full size. Out of memory steps it\n"
                          "down by itself, and the log says so.")
        self._p_tick(c, "TTA (slower, steadier)", opts["tta"],
                     lambda v: put("tta", bool(v)),
                     tip="Each in-between frame is made twice (once\n"
                         "mirrored) and averaged. Twice the time;\n"
                         "steadier on complex motion.")
        lay = mb.LAYER["Retime" if retime else "AdjustMotionBlur"]
        c = app._card(self.block_body, "Output")
        self._p_tick(c, self.ADD_LAYER, opts["layer"],
                     lambda v: put("layer", bool(v)),
                     tip="Off: the result is the picture (the main\n"
                         "R, G, B) \u2014 what the nodes after this\n"
                         "one work on.\n\n"
                         "On: the picture stays as it came in and the\n"
                         f"result is added as {lay}.R / {lay}.G /\n"
                         f"{lay}.B. See it with the viewport's Show\n"
                         "dropdown."
                         + ("\n\nRetime changes the number of frames:\n"
                            "each new frame keeps the picture of the\n"
                            "source frame nearest to it." if retime
                            else ""))

    def _ofx_panel(self, n, head, line, buttons):
        """An OpenFX plugin: a control for each parameter it declares
        (sliders for numbers with a range, boxes for the rest, a tick,
        a dropdown), grouped as the plugin groups them."""
        import ofx_node
        app, at, nid = self.app, self.at, n["id"]
        opts = ofx_node.options(n)
        info = ofx_node.find(opts["id"], opts.get("bundle")) \
            if opts["id"] else None
        head(opts.get("label") or "OpenFX",
             "An OpenFX plugin, run by the host built into this app.")
        if info is None:
            c = app._card(self.block_body, "Plugin")
            line(c, (f"\u201c{opts.get('label') or opts['id']}\u201d is not "
                     "installed on this machine.") if opts["id"] else
                 "No plugin chosen: add this node from + Node \u2192 OpenFX.",
                 fg="#FF8A80")
            buttons(c, ("Install OpenFX plugin\u2026",
                        lambda: ofx_install_dialog(app, self)))
            return
        if info.get("problems"):
            c = app._card(self.block_body, "Cannot run here")
            line(c, "; ".join(info["problems"]) + ".", fg="#FF8A80")

        def put(name, value):
            st = dict(((n.get("settings") or {}).get("ofx") or {}))
            vals = dict(st.get("values") or {})
            if vals.get(name) == value:
                return
            vals[name] = value
            st["values"] = vals
            n.setdefault("settings", {})["ofx"] = st
            self.status.pop(nid, None)
            self.redraw()

        def cur(pr):
            v = opts["values"].get(pr["name"])
            d = list(pr.get("default") or [])
            return list(v) if isinstance(v, (list, tuple)) \
                and len(v) == pr["n"] else d

        def finite(pr, k):
            try:
                lo, hi = pr["display_min"][k], pr["display_max"][k]
            except Exception:
                return None
            return (lo, hi) if abs(lo) < 1e6 and abs(hi) < 1e6 and hi > lo \
                else None

        cards = {}

        def card_for(pr):
            g = pr.get("parent") or ""
            if g not in cards:
                gp = next((q for q in info["params"]
                           if q["name"] == g and q["type"] == "Group"), None)
                cards[g] = app._card(self.block_body,
                                     (gp or {}).get("label") or "Parameters")
            return cards[g]

        def label_row(c, pr):
            row = tk.Frame(c, bg=at.S)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=pr["label"][:22], font=at.FSM, bg=at.S,
                     fg=at.G, width=16, anchor="w").pack(side="left")
            if pr.get("hint"):
                i = tk.Label(row, text="\u24d8", font=at.FSM, bg=at.S,
                             fg="#555555", cursor="hand2")
                i.pack(side="left")
                app._tooltip(pr["hint"])(i)
            return row

        shown = 0
        for pr in info["params"]:
            typ = pr["type"]
            if pr.get("secret") or typ in ("Group", "Page", "PushButton") \
                    or not pr.get("n"):
                continue
            shown += 1
            c = card_for(pr)
            val = cur(pr)
            name = pr["name"]
            if typ == "Boolean":
                self._p_tick(c, pr["label"], bool(val[0]),
                             lambda v, name=name: put(name, [int(bool(v))]),
                             tip=pr.get("hint") or None)
            elif typ == "Choice" and pr.get("options"):
                table = [(str(i), o) for i, o in enumerate(pr["options"])]
                i0 = min(max(int(val[0]), 0), len(table) - 1)
                self._p_combo(c, pr["label"][:16], table, str(i0),
                              lambda v, name=name: put(name, [int(v)]),
                              tip=pr.get("hint") or None)
            elif pr["kind"] == "s":
                row = label_row(c, pr)
                v = tk.StringVar(value=str(val[0]))
                e = tk.Entry(row, textvariable=v, font=at.FSM, bg=at.S2,
                             fg=at.W, insertbackground=at.W, relief="flat",
                             highlightthickness=1, highlightbackground=at.BD)
                e.pack(side="left", fill="x", expand=True, padx=(4, 0))
                for ev in ("<Return>", "<FocusOut>"):
                    e.bind(ev, lambda _e, v=v, name=name: put(name, [v.get()]))
                self._block_vars[name] = v
            else:
                # numbers: one slider (when the plugin gives a range) or
                # one box per value
                integer = pr["kind"] == "i"
                tvars = []

                svbox = []

                def commit(name=name, tvars=tvars, integer=integer,
                           fallback=tuple(val), svbox=svbox):
                    out = []
                    for k, tv in enumerate(tvars):
                        try:
                            x = float(tv.get())
                        except Exception:
                            x = float(fallback[k])
                        out.append(int(round(x)) if integer else x)
                    put(name, out)
                    if svbox:                     # the slider follows a typed value
                        try:
                            svbox[0].set(float(out[0]))
                        except Exception:
                            pass
                rng = finite(pr, 0) if pr["n"] == 1 else None
                row = label_row(c, pr)
                for k in range(pr["n"]):
                    tv = tk.StringVar(value=(str(int(val[k])) if integer
                                             else f"{float(val[k]):g}"))
                    tvars.append(tv)
                    e = tk.Entry(row, textvariable=tv, font=at.FM, bg=at.S2,
                                 fg=at.W, insertbackground=at.W, width=7,
                                 relief="flat", highlightthickness=1,
                                 highlightbackground=at.BD, justify="right")
                    e.pack(side="right" if rng else "left", padx=(4, 0))
                    for ev in ("<Return>", "<FocusOut>"):
                        e.bind(ev, lambda _e, commit=commit: commit())
                if rng:
                    lo, hi = rng
                    res = 1 if integer else max((hi - lo) / 200.0, 1e-6)
                    sv = tk.DoubleVar(value=float(val[0]))
                    svbox.append(sv)

                    def slid(_v, sv=sv, tv=tvars[0], integer=integer):
                        x = sv.get()
                        tv.set(str(int(round(x))) if integer else f"{x:g}")
                    sc = tk.Scale(row, variable=sv, from_=lo, to=hi,
                                  resolution=res, orient="horizontal",
                                  bg=at.S, fg=at.W, troughcolor=at.BD,
                                  highlightthickness=0, bd=0, showvalue=False,
                                  activebackground=at.R, command=slid)
                    sc.pack(side="left", fill="x", expand=True)
                    sc.bind("<ButtonRelease-1>",
                            lambda _e, commit=commit: commit())
                self._block_vars[name] = tvars[0]
        if not shown:
            c = app._card(self.block_body, "Parameters")
            line(c, "This plugin has no parameters.")
        c = app._card(self.block_body, "Output")
        lay = ofx_node.layer_name(opts)

        def set_layer(v):
            st = dict(((n.get("settings") or {}).get("ofx") or {}))
            st["layer"] = bool(v)
            self.set_node(nid, settings={"ofx": st})
        self._p_tick(c, self.ADD_LAYER, opts["layer"], set_layer,
                     tip="Off: the plugin's result is the picture (the\n"
                         "main R, G, B).\n\n"
                         "On: the picture stays as it came in and the\n"
                         f"result is added as {lay}.R / {lay}.G / {lay}.B.")
        buttons(c, ("Reset values", lambda: (
            n.setdefault("settings", {}).__setitem__(
                "ofx", dict(opts, values={})),
            self.status.pop(nid, None), self._block_panel(n))))

    def _exrselect_panel(self, n, head, line):
        """EXR Select: which layer of what arrives becomes the picture."""
        import exrselect_node as xs
        app, nid = self.app, n["id"]
        opts = xs.options(n)
        head("EXR Select", "One layer of the EXR that arrives becomes the "
                           "picture (the main R, G, B). Everything else in "
                           "the frames stays as it was.")
        # what arrives, at the frame the playhead is on
        found, up = [], self._upstream_path(nid)
        if up and os.path.isdir(up):
            names = frame_files(up)
            win = window_of_path(up)
            j = int(getattr(self, "_frame", 0) or 0) - (win[0] if win else 0)
            j = min(max(j, 0), len(names) - 1) if names else 0
            if names and names[j].lower().endswith(".exr"):
                try:
                    found = [l for l, _c in xs.layers(
                        os.path.join(up, names[j]))]
                except Exception:
                    found = []
        AUTO = "First added layer"
        table = [("", AUTO)] + [(l, l) for l in found]
        if opts["layer"] and opts["layer"] not in found:
            table.append((opts["layer"], opts["layer"]))   # (kept: not seen yet)

        def put(value):
            st = dict(((n.get("settings") or {}).get("exrselect") or {}))
            if st.get("layer", "") == value:
                return
            st["layer"] = value
            self.set_node(nid, settings={"exrselect": st})
        c = app._card(self.block_body, "Layer")
        self._p_combo(c, "Layer", table, opts["layer"], put,
                      tip="Every layer and channel in the frames that\n"
                          "arrive. The one chosen is copied into the\n"
                          "main R, G, B (a single channel, such as Z\n"
                          "or a matte, as grey).\n\n"
                          f"{AUTO}: the first one that is not the\n"
                          "picture itself.")
        if not found:
            line(c, "The layers are listed once the node before this one "
                    "has been rendered (EXR frames).")
        elif opts["layer"] and opts["layer"] not in found:
            line(c, f"\u201c{opts['layer']}\u201d is not in the frames that "
                    "arrive at this frame.")
        c = app._card(self.block_body, "Back into the stream")
        line(c, "Put this node on a branch (+ Branch) and add an EXR Merge "
                "after it: the layer joins the stream under the name given "
                "in the Merge.")

    def _normals_panel(self, n, head, line, buttons, choose, tick):
        """Normals' settings."""
        import normals_node as mn
        app, nid = self.app, n["id"]
        opts = mn.options(n)
        head("Normals", "A surface normal for every pixel, in camera space.")
        self._p_missing(n)

        def put(key, value):
            st = dict(((n.get("settings") or {}).get("normals") or {}))
            if key in st and st[key] == value:
                return
            st[key] = value
            self.set_node(nid, settings={"normals": st})
        c = app._card(self.block_body, "Quality")
        self._p_combo(c, "Detail", mn.QUALITY, opts["tokens"],
                      lambda v: put("tokens", v),
                      tip="Fine is the model's own setting. Fast and\n"
                          "Standard look at the frame more coarsely\n"
                          "and are quicker.")
        self._p_combo(c, "Steady", mn.STEADY, opts["steady"],
                      lambda v: put("steady", v),
                      tip="The model looks at one frame at a time.\n"
                          "Steady averages each frame with its\n"
                          "neighbours to calm any shimmer (too strong\n"
                          "softens fast motion).")
        c = app._card(self.block_body, "Output")
        self._p_tick(c, self.ADD_LAYER, opts["layer"],
                     lambda v: put("layer", bool(v)),
                     tip="On: the frame stays as it was — every\n"
                         "channel copied bit for bit — with the\n"
                         f"normals added as {mn.LAYER}.R / {mn.LAYER}.G / "
                         f"{mn.LAYER}.B. See them with the viewport's\n"
                         "Show dropdown.\n\n"
                         "Off: the normal picture is the main image\n"
                         "(R, G, B).")
        self._p_combo(c, "Written as", mn.LOOKS, opts["look"],
                      lambda v: put("look", v),
                      tip="The axes the normals are written in.\n\n"
                          "The first matches a renderer's camera-space\n"
                          "N pass: x right, y up, z towards the\n"
                          "camera, \u22121\u20261.")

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
        self._shot_tile_draw()
        self._place()
        out = the(s, "output")
        # The nodes whose input can ride to the Output as a layer: the
        # ones on the stream that reaches it, not those on a branch.
        self._on_stream = set(upstream_chain(s, out["id"])) if out else set()
        try:
            self._shot_out = bool(self.shot() and self.cfg().get("storage"))
        except Exception:
            self._shot_out = False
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
        outline = {"running": "#DDAA44", "done": "#4A8A4A", "cached": "#4A8A4A",
                   "skipped": "#4A8A4A", "failed": "#C04040"}.get(stt, at.BD)
        bypassed = is_bypassed(n, self.shot_mode)
        cached = (not block_type(t)) and not bypassed and self.cache_good(nid)
        shot_only = t in SHOT_ONLY
        asleep = t in self.HIDDEN_WITHOUT_SHOT and not self.shot_mode
        if shot_only and stt is None:
            outline = "#8A3030"
        if nid == self.sel and stt is None:
            outline = "#FF6A5E" if shot_only else "#C04040"
        block = t in ("input", "output")
        fill = {"input": "#16202A", "output": "#1F2A16"}.get(t, "#1E1E1E")
        name_fg, sub_fg = at.W, at.G
        if not block:
            # A node's box says where it stands: GREEN = its result is
            # in the cache, LIGHT GREY = not cached (it will run), and
            # YELLOW = the node that is open -- which keeps a band of
            # its green or grey along the bottom.
            selected = nid == self.sel
            state_col = NODE_CACHED if cached else NODE_UNCACHED
            fill = NODE_SELECTED if selected else state_col
            name_fg = "#FFFFFF" if (cached and not selected) else "#151515"
            sub_fg = "#E4F5E7" if (cached and not selected) else "#3A3A3A"
            outline = {"running": "#FF9A00", "failed": "#E0261B"}.get(
                stt, "#0D0D0D")
            if shot_only:
                outline = {"running": "#FF9A00"}.get(stt, COL_SHOT)
                name_fg = "#8E1B12" if (selected or not cached) else "#FFD9D5"
        cv.create_rectangle(x, y, x + w, y + h, fill=fill, outline=outline,
                            width=1 if block and not (nid == self.sel or stt)
                            else 2 if block else
                            3 if (stt in ("running", "failed") or shot_only)
                            else 1)
        if not block and nid == self.sel:
            cv.create_rectangle(x + 2, y + h - 8, x + w - 2, y + h - 2,
                                fill=NODE_CACHED if cached else NODE_UNCACHED,
                                outline="")
        if block:
            ty = TOP + 14
            cv.create_text(x + 9, ty, anchor="w", text=_LABEL[t].upper(),
                           font=at.FSM, fill=at.W)
            sub_y = ty + 16
        else:
            l1, l2 = NODE_NAME.get(t, (_LABEL[t], ""))
            if t == "ofx":                       # the plugin's own name
                lab = str(((n.get("settings") or {}).get("ofx") or {})
                          .get("label") or "")
                if lab:
                    l1, l2 = lab[:max(6, int(w / 8))], "OpenFX"
            if w < 84 and t == "fixframes":
                l1 = "Fix"                      # crowded: "Fix" / "Frames"
            cv.create_text(x + 9, y + 13, anchor="w", text=l1, font=at.FSM,
                           fill=name_fg)
            cv.create_text(x + 9, y + 28, anchor="w", text=l2, font=at.FSM,
                           fill=name_fg)
            sub_y = y + 47
        run = {"running": "running\u2026", "done": "done", "cached": "cached",
               "skipped": "skipped", "failed": "failed"}.get(stt)
        if cached and stt in (None, "done"):
            run = "cached"
        if t == "input":
            p = n.get("path")
            sub = (os.path.basename(str(p).rstrip(os.sep)) if p
                   else "click to choose")
            sh = n.get("shot")
            if sh:
                # A shot is set: the block names it -- shot, task, and
                # which publish (or "by hand" for a file chosen manually).
                pv = (n.get("publish") or {}).get("version")
                pvs = n.get("preview")
                lines = [("\u25b8 " + pvs) if pvs else (sh.get("task") or ""),
                         "by hand" if n.get("manual") else
                         (f"publish v{int(pv):03d}" if pv else "latest publish")]
                import shot_tracker
                sub = shot_tracker.context_name(sh) or sub
                for k, line in enumerate(x_ for x_ in lines if x_):
                    cv.create_text(x + 9, sub_y + 15 * (k + 1), anchor="w",
                                   text=line[:15], font=at.FSM, fill=at.G)
        elif t == "output":
            p = n.get("path")
            sub = run or (os.path.basename(str(p).rstrip(os.sep)) if p
                          else "shot folder" if self._shot_out
                          else (n.get("name") or OUT_NAME) + "_v##")
        elif t == "merge":
            sub = str(n.get("layer") or "layer") if run in (None, "cached",
                                                            "done") else run
        else:
            sub = "bypassed" if bypassed else run or (
                "Shot Mode" if asleep else
                ("this shot" if w >= 84 else "shot") if shot_only else
                "not cached")
            if run is None and not bypassed and n.get("settings") \
                    and n.get("keep_input") \
                    and t in INPUT_LAYER and nid in self._on_stream:
                sub = "+layer"          # ready, and hands its input on
            if cached and self.app._pipeline_state is None:
                # cached for the whole shot, or for a few frames only
                win = window_of_path(self.cache_path(nid))
                sub = (f"fr {win[0] + 1}\u2013{win[1]}" if win
                       else "all frames")
        room = max(5, int((w - 14) / 7.4))
        if len(sub) > room:
            sub = sub[:max(2, room - 4)] + "\u2026" + sub[-3:]
        cv.create_text(x + 9, sub_y, anchor="w", text=sub, font=at.FSM,
                       fill=sub_fg)
        if shot_only:
            self._draw_gun(x + w - 24, y + 5, name_fg)
        if bypassed:
            # a black X over the node: it is out of the chain
            for x0, y0, x1, y1 in ((x + 5, y + 5, x + w - 5, y + h - 5),
                                   (x + 5, y + h - 5, x + w - 5, y + 5)):
                cv.create_line(x0, y0, x1, y1, fill="#000000", width=4,
                               capstyle="round")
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

    def _draw_gun(self, x, y, col):
        """The Shot Mode hand gun, small, at (x, y): the mark of a node
        whose work belongs to one shot."""
        cv = self.cv
        cv.create_rectangle(x + 2, y + 1, x + 18, y + 5, fill=col, outline="")
        cv.create_rectangle(x, y + 2, x + 3, y + 4, fill=col, outline="")
        cv.create_polygon(x + 12, y + 5, x + 18, y + 5, x + 20, y + 12,
                          x + 15, y + 12, fill=col, outline="")
        cv.create_arc(x + 7, y + 2, x + 14, y + 10, start=180, extent=180,
                      style="arc", outline=col, width=1)
        cv.create_rectangle(x + 16, y - 1, x + 18, y + 1, fill=col, outline="")

    # ── bypass ───────────────────────────────────────────────────────
    def toggle_bypass(self, nid=None):
        """Take a node out of the chain (its frames pass through) or put
        it back. D on the selected node, or right-click."""
        nid = nid or self.sel
        n = node(self.script, nid) if nid else None
        if n is None or n["type"] in ("input", "output", "merge"):
            return self.say("Click a node first: D bypasses the selected "
                            "node.", err=True)
        if self.app._pipeline_state is not None:
            return self.say("Wait for the run to finish.", err=True)
        if not n.get("bypass") and is_bypassed(n, self.shot_mode):
            return self.say(f"{_LABEL[n['type']]} is work on one shot: it is "
                            "bypassed while Shot Mode is off. Turn Shot Mode "
                            "on (top right) to use it.", err=True)
        on = not n.get("bypass")
        self.set_node(nid, bypass=on)
        self.status.pop(nid, None)
        self.__dict__.pop("_hit_memo", None)
        self._loaded_preview.clear()
        self.redraw()
        self.say(f"{_LABEL[n['type']]} is bypassed \u2014 its frames pass "
                 "straight through. D again to put it back." if on else
                 f"{_LABEL[n['type']]} is back in the chain.")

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
            # With shared storage / ShotGrid set up the Input is a shot;
            # without, a file chosen by hand.
            if self.tracker_ready():
                self.pick_shot()
            else:
                self._input_menu(e)
        elif n["type"] == "output":
            self.choose_output()
        elif n["type"] == "merge":
            self.name_layer(n["id"])

    def _menu_type(self, menu, t, prefix, command):
        """One node type in a menu; a shot-only one in red, and saying
        so (macOS draws its menus in one colour). Without Shot Mode a
        node that is only hand work is not offered."""
        if t in self.HIDDEN_WITHOUT_SHOT and not self.shot_mode:
            return
        if t == "ofx":
            return self._menu_ofx(menu, prefix, command)
        if t in SHOT_ONLY and self.shot_mode:
            menu.add_command(label=f"{prefix}{_LABEL[t]}  \u2014  {SHOT_NOTE}",
                             command=command, foreground=COL_SHOT,
                             activeforeground="#FF8A80")
        else:
            menu.add_command(label=prefix + _LABEL[t], command=command)

    def _menu_ofx(self, menu, prefix, command):
        """OpenFX in a node menu: a sub-menu of the installed plugins.
        Choosing one adds the node (as `command` does for any type) and
        gives it that plugin."""
        import ofx_node
        plugins = ofx_node.installed()
        sub = tk.Menu(menu, tearoff=0)

        def add(pl):
            before = {n["id"] for n in self.script["nodes"]}
            command()
            for n in self.script["nodes"]:
                if n["id"] not in before and n["type"] == "ofx":
                    self.set_node(n["id"], settings={"ofx": {
                        "bundle": pl.get("bundle", ""), "id": pl["id"],
                        "label": pl.get("label") or pl["id"],
                        "values": {}, "layer": False}})
        for pl in sorted(plugins, key=lambda q: (q.get("group") or "",
                                                 q.get("label") or q["id"])):
            lab = pl.get("label") or pl["id"]
            if pl.get("group"):
                lab = f"{pl['group']}  /  {lab}"
            if pl.get("problems"):
                sub.add_command(label=lab + "   (cannot run here)",
                                state="disabled")
            else:
                sub.add_command(label=lab, command=lambda pl=pl: add(pl))
        if plugins:
            sub.add_separator()
        sub.add_command(label="Install OpenFX plugin\u2026",
                        command=lambda: ofx_install_dialog(self.app, self))
        menu.add_cascade(label=prefix + "OpenFX", menu=sub)

    def _type_menu(self, e, cmd, prefix="", dy=0):
        m = tk.Menu(self.app, tearoff=0)
        for t in ADDABLE:
            self._menu_type(m, t, prefix, lambda t=t: cmd(t))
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
                m.add_command(label="Choose shot\u2026", command=self.pick_shot)
                if n.get("shot"):
                    m.add_command(label="Read the shot's latest publish again",
                                  command=lambda: self.set_shot(n["shot"]))
                    m.add_command(label="Forget the shot",
                                  command=lambda: self.set_node(
                                      nid, shot=None, manual=None, publish=None))
                m.add_separator()
                m.add_command(label="Choose a movie by hand\u2026",
                              command=lambda: self.choose_input(movie=True))
                m.add_command(label="Choose a frame folder by hand\u2026",
                              command=lambda: self.choose_input(movie=False))
            elif t == "output":
                m.add_command(label="Choose an output folder by hand\u2026",
                              command=self.choose_output)
                m.add_command(
                    label="Use the shot's folder on shared storage"
                          if self.shot() and self.cfg().get("storage") else
                          "Use the default folder (StudioToolbox_v## by the input)",
                    command=lambda: self.set_node(nid, path=None))
                pub = tk.BooleanVar(value=bool(n.get("publish")))
                m.add_checkbutton(
                    label="Register this output in ShotGrid when done",
                    variable=pub,
                    command=lambda: self.set_node(nid, publish=pub.get()))
                m._pub = pub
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
                m.add_command(label="Run to Selected  (this frame)",
                              command=lambda: self.execute(nid))
                m.add_command(label="Run to Selected  (all frames)",
                              command=lambda: self.execute(nid,
                                                           all_frames=True))
                if t != "merge":
                    m.add_command(
                        label=("Un-bypass  (D)" if n.get("bypass")
                               else "Bypass  (D)"),
                        command=lambda: self.toggle_bypass(nid))
                m.add_command(label="Clear the cache",
                              command=self.clear_cache)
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
                    self._menu_type(sub, a, "",
                                    lambda a=a: self.add(a, after=nid))
                m.add_cascade(label="Add after this", menu=sub)
                sub2 = tk.Menu(m, tearoff=0)
                for a in ADDABLE:
                    self._menu_type(sub2, a, "",
                                    lambda a=a: self.branch(nid, a))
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
                self._menu_type(m, a, "Add ", lambda a=a: self.add(a))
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
        m.add_command(label="Save Project", command=self.project_save)
        m.add_command(label="Save Version",
                      command=lambda: self.project_save(version=True))
        m.add_command(label="Load Project", command=self.project_load)
        m.add_separator()
        m.add_command(label="Shots setup (storage & ShotGrid)\u2026",
                      command=self.open_shots_setup)
        try:
            m.tk_popup(e.x_root, e.y_root + 12)
        finally:
            m.grab_release()

    # ── saying which file was saved or loaded ────────────────────────
    def confirm(self, title, text, err=False):
        """A pop-up naming the file a Save or a Load used (the line
        under the graph is easy to miss)."""
        self.say(" ".join(text.split())[:240], err=err)
        try:
            (messagebox.showwarning if err else messagebox.showinfo)(
                title, text, parent=self.app)
        except Exception:
            pass

    def save_as(self):
        p = self.save(ask=True)
        if p:
            self.confirm("Saved", f"Saved the script:\n\n{os.path.basename(p)}"
                                  f"\n\nin  {os.path.dirname(p)}")
        return p

    def project_save(self, version=False):
        """Project \u25be Save Project / Save Version, then say which file."""
        import time
        app = self.app
        t0 = time.time() - 1
        if version:
            app._project_save_version()
        else:
            app._project_save()
        p = getattr(app, "_project_current_path", None)
        try:
            fresh = p and os.path.getmtime(p) >= t0
        except Exception:
            fresh = False
        if fresh:
            self.confirm("Project saved",
                         f"Saved the project:\n\n{os.path.basename(p)}"
                         f"\n\nin  {os.path.dirname(p)}")

    def project_load(self):
        app = self.app
        p = filedialog.askopenfilename(
            title="Load Project",
            filetypes=[("Toolbox Project", "*.adwproj")])
        if not p:
            return
        app._project_load(p)
        if getattr(app, "_project_current_path", None) == p:
            self.confirm("Project loaded",
                         f"Loaded the project:\n\n{os.path.basename(p)}"
                         f"\n\nfrom  {os.path.dirname(p)}")

    # ── editing ──────────────────────────────────────────────────────
    def say(self, text, err=False):
        self.status_lbl.configure(text=text, fg="#FF6666" if err else self.at.G)

    def _is_branch_end(self, nid):
        """A node on a branch row with nothing after it: one that can
        be merged back."""
        s = self.script
        return not targets_of(s, nid) and layout(s)["row"].get(nid, 0) > 0

    def _shot_only_ok(self, ntype):
        if ntype in self.HIDDEN_WITHOUT_SHOT and not self.shot_mode:
            self.say(f"{_LABEL[ntype]} is work on one shot: turn on Shot Mode "
                     "(top right) first.", err=True)
            return False
        return True

    def add(self, ntype, after=None):
        """A new node on the stream: after `after`, else after the
        selected node, else at the end of the top row, just before the
        Output."""
        if not self._shot_only_ok(ntype):
            return None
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
        if not self._shot_only_ok(ntype):
            return None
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
            self._block_refresh()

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
        self._block_refresh()

    TYPING = ("Entry", "TEntry", "Text", "Spinbox", "TSpinbox",
              "TCombobox", "Listbox")

    def _delete_key(self, e):
        w = e.widget
        try:
            if w.winfo_toplevel() is not self.app \
                    or w.winfo_class() in self.TYPING:
                return
        except Exception:
            return
        if getattr(self.app, "_pipeline_state", None) is not None:
            return                          # not while a run is on
        self.delete_selected()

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
        if n["type"] == "input" and "colour" in fields:
            self._loaded_preview.clear()      # every node reads it anew
        self.redraw()
        self._block_refresh()

    def _shot_locked(self, what):
        if self.shot_mode and (self.shot() or {}).get("shot"):
            self.say(f"Shot Mode: the {what} is the shot's. Turn Shot Mode "
                     "off to choose a file by hand.", err=True)
            return True
        return False

    def choose_input(self, movie=True):
        if self._shot_locked("input"):
            return
        if movie:
            p = filedialog.askopenfilename(
                title="Movie for the Input",
                filetypes=[("Movies", " ".join("*" + e for e in MOVIE_EXTS)),
                           ("All files", "*")])
        else:
            p = filedialog.askdirectory(title="Frame folder for the Input")
        if p:
            self.set_input(p)

    def set_input(self, path, keep_shot=False):
        """The Input's file. Chosen by hand while a shot is set, the
        shot stays as the context (Output folder, work files) and the
        file is marked manual so a run does not swap it for the latest
        publish."""
        inp = the(self.script, "input")
        if inp.get("path") != path:
            self._range = None            # another shot: its whole length
        inp["path"] = path
        inp.pop("picked", None)
        if not keep_shot and inp.get("shot"):
            inp["manual"] = True
            inp["picked"] = True          # chosen by hand, on purpose
            inp.pop("publish", None)
        if enforce_converters(self.script):
            self.say("That is a movie — a MOV → EXR node was added "
                     "after the Input.")
        self._loaded_preview.clear()
        self.redraw()
        self._block_refresh()
        self._reload_open()

    def _reload_open(self):
        """The Input changed (another preview shot): the node that is
        open shows the new clip, its timeline and range slider set to
        the clip's full length."""
        n = node(self.script, self.sel) if self.sel else None
        module = _MODULE.get(n["type"]) if n else None
        if not module or self.app._pipeline_state is not None:
            return
        try:
            self._preview(n, module)
            self._follow_frame(module)
        except Exception:
            pass

    def choose_output(self):
        if self._shot_locked("output") and self.cfg().get("storage"):
            return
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
        if n["type"] in self.HIDDEN_WITHOUT_SHOT and not self.shot_mode:
            return self.say(f"{_LABEL[n['type']]} is work on one shot: turn on "
                            "Shot Mode (top right) to open it. Without it the "
                            "node passes its frames through.", err=True)
        if nid != self.sel and not self._offer_work_save():
            return                           # hand work not dealt with yet
        return self._batched(lambda: self._select(nid, n))

    def _select(self, nid, n):
        self.app.after(0, lambda: self._compare_soon(80))
        self.stash()
        again = nid == self.sel
        self.sel, self.sel_edge = nid, None
        module = _MODULE[n["type"]]
        if module:
            inp_ = the(self.script, "input")
            self.app._ng_in_colour = inp_.get("colour")
            up = self._upstream_path(nid)
            apply_settings(
                self.app, module, n.get("settings"),
                raw=bool(up and inp_.get("path")) and os.path.abspath(up)
                == os.path.abspath(str(inp_["path"])))
            if not n.get("settings"):
                # First visit: the tab as it stands becomes this node's.
                n["settings"] = collect_settings(self.app, module)
            self.app.show(module)
            self._uniform_panel(module)
            self._preview(n, module)
            self._follow_frame(module)
            if module == "sam":
                self._sam_tools(n["type"] == "samshot")
            if n["type"] in SHOT_SPECIFIC and not again:
                self._ff_edited = False
                self._load_work(n)
            self.say(f"{_LABEL[n['type']]} \u2014 its settings are on the left "
                     "and belong to this node.")
        else:
            self.app.show(self.BLOCK_TAB)
            self._uniform_panel(self.BLOCK_TAB)
            self._block_panel(n)
            self.say({"merge": "EXR Merge \u2014 its layer name is on the left.",
                      "depth": "Z Depth \u2014 how the depth is written is on "
                               "the left.",
                      "normals": "Normals \u2014 how they are written is on "
                                 "the left.",
                      "motionblur": "AdjustMotionBlur \u2014 the shutter is "
                                    "on the left.",
                      "retime": "Retime \u2014 the speed and the shutter are "
                                "on the left.",
                      "exrselect": "EXR Select \u2014 the layer is chosen on "
                                   "the left.",
                      "ofx": "OpenFX \u2014 the plugin's parameters are on "
                             "the left.",
                      "output": "Output \u2014 where and how the script writes "
                                "is on the left.",
                      "input": "Input \u2014 what the script reads is on the "
                               "left."}[n["type"]])
        self.redraw()

    def show_tool(self, key):
        if not self._offer_work_save():
            return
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
            # its cached result (from this session or an earlier one),
            # else what the last run left
            p = self.cache_path(cur) or self._outputs.get(cur)
            if n["type"] == "input" and not (p and os.path.exists(p)):
                p = n.get("path")        # no working copy (left) on disk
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
        if not p:
            return
        if self._loaded_preview.get(module) == p:
            # already showing it: only keep its colour reading right
            inp = the(self.script, "input")
            self.app._ng_in_colour = inp.get("colour")
            force_working_colour(
                self.app, module,
                raw=bool(inp.get("path")) and os.path.abspath(p)
                == os.path.abspath(str(inp["path"])))
            return
        is_movie = os.path.isfile(p)
        if module != "exr" and module != "fixframes" and is_movie:
            return
        if module == "exr" and not is_movie:
            return
        app = self.app
        # The Input's own files (nothing run yet) are read as the Input
        # says; a node's result or the working copy is tagged, and read
        # by its tag.
        inp = the(self.script, "input")
        raw = bool(inp.get("path")) and os.path.abspath(p) == os.path.abspath(
            str(inp["path"]))
        app._ng_in_colour = inp.get("colour")
        force_working_colour(app, module, raw=raw)
        accept = {"exr": "_e_accept", "fixframes": "_ff_accept",
                  "upstudio": "_ups_accept", "detail": "_det_accept",
                  "upscale": "_usc_accept",
                  "organic": "_organic_load_folder",
                  "smudge": "_smudge_load_folder",
                  "sam": "_sam_load_folder"}[module]
        try:
            getattr(app, accept)(p)
            self._loaded_preview[module] = p
            self.__dict__.setdefault("_framed", {}).pop(module, None)  # frame it anew
        except Exception as ex:
            self.say(f"Could not preview {os.path.basename(p)}: {ex}", err=True)

    # ── script files ─────────────────────────────────────────────────
    def new(self):
        self.script = new_script()
        self.path, self.sel, self.sel_edge = None, None, None
        self.status.clear()
        self.redraw()
        self._block_refresh()
        try:
            self._ctx_apply(read=False)     # a new script, the same context
        except Exception:
            pass

    def _shot_script_dir(self):
        """The folder the script is saved in: the work folder of the
        context (show, sequence, beat or shot), or in Shot Mode with no
        storage set up, beside the input. None: nowhere in particular."""
        if not self.shot_mode and not (self.shot()
                                       and self.cfg().get("storage")):
            return None
        import shot_tracker
        try:
            return shot_tracker.work_dir(self.cfg(), self.shot(),
                                         the(self.script, "input").get("path"))
        except Exception:
            return None

    def save(self, ask=False):
        if not self._offer_work_save():
            return None
        self.stash()
        p = self.path
        shot_dir = self._shot_script_dir()
        if shot_dir and not ask and (not p or os.path.dirname(p) != shot_dir):
            # Shot Mode: the script being worked on is the shot's own.
            name = self.script.get("name") or "untitled"
            if name == "untitled" and self.shot():
                import shot_tracker
                name = shot_tracker.context_name(self.shot()) or name
            try:
                os.makedirs(shot_dir, exist_ok=True)
                p = os.path.join(shot_dir, name + SCRIPT_EXT)
            except Exception:
                p = self.path
        if ask or not p:
            os.makedirs(SCRIPT_DIR, exist_ok=True)
            p = filedialog.asksaveasfilename(
                title="Save the Studio Toolbox script",
                initialdir=shot_dir if shot_dir and os.path.isdir(shot_dir)
                else os.path.dirname(self.path) if self.path else SCRIPT_DIR,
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
        self.say(f"Saved {p}   \u2014   run without the UI:  "
                 f"pipeline.py run --script \"{p}\"")
        self.redraw()
        return p

    def publish_workfile(self):
        """The Publish workfile button: ask for a note, save the script
        into the chosen show / sequence / beat (or shot), and register
        it in ShotGrid as that level's work file with the note."""
        import shot_tracker
        at = self.at
        if self.app._pipeline_state is not None:
            return self.say("Wait for the run to finish.", err=True)
        ctx, cfg = self.shot(), self.cfg()
        if not ctx or not cfg.get("storage"):
            return self.say("Publish needs a show: set the Shows folder and "
                            "the Show in Setup first.", err=True)
        if not shot_tracker.uses_shotgrid(cfg):
            return self.say("Publish needs ShotGrid: fill in the site "
                            "address and script in Setup first. (Save keeps "
                            "the script in the folder without it.)", err=True)
        where = shot_tracker.shot_label(dict(ctx, task=""))
        kind = cfg.get("sg_workfile_type") or "Expansion Workfile"
        old = getattr(self, "_pubnote_win", None)
        if old is not None and old.winfo_exists():
            old.destroy()
        w = tk.Toplevel(self.app)
        self._pubnote_win = w
        w.title("Publish workfile")
        w.configure(bg=at.BG)
        w.geometry("560x360")
        w.transient(self.app)
        tk.Label(w, text=f"Publish to  {where}", font=("Futura", 13),
                 bg=at.BG, fg=at.W, anchor="w").pack(fill="x", padx=16,
                                                     pady=(14, 2))
        tk.Label(w, text=f"The script is saved there and registered in "
                         f"ShotGrid as a new version of its {kind}.",
                 font=at.FSM, bg=at.BG, fg=at.G, anchor="w", justify="left",
                 wraplength=520).pack(fill="x", padx=16)
        tk.Label(w, text="Notes \u2014 what changed, what to look at. They "
                         "go on the publish in ShotGrid.",
                 font=at.FSM, bg=at.BG, fg="#DDAA44", anchor="w",
                 justify="left", wraplength=520).pack(fill="x", padx=16,
                                                      pady=(12, 2))
        txt = tk.Text(w, height=8, bg=at.S2, fg=at.W, insertbackground=at.W,
                      font=at.FSM, relief="flat", wrap="word", padx=8, pady=6,
                      highlightthickness=1, highlightbackground=at.BD)
        txt.pack(fill="both", expand=True, padx=16)
        msg = tk.Label(w, text="", font=at.FSM, bg=at.BG, fg="#FF6666",
                       anchor="w", justify="left", wraplength=520)
        msg.pack(fill="x", padx=16, pady=(4, 0))
        br = tk.Frame(w, bg=at.BG)
        br.pack(fill="x", padx=16, pady=10)
        asked = {"empty": False}

        def go():
            notes = txt.get("1.0", "end").strip()
            if not notes and not asked["empty"]:
                # The reminder: once. A second press publishes without.
                asked["empty"] = True
                txt.focus_set()
                return msg.configure(
                    text="No notes yet. Add a line about what changed \u2014 "
                         "or press Publish again to publish without notes.")
            w.destroy()
            self._do_publish_workfile(notes)
        self.app._mkbtn(br, "Publish", go, bg="#0D1A0D", fg="#66CC66").pack(
            side="left", padx=(0, 4))
        self.app._mkbtn(br, "Cancel", w.destroy).pack(side="left")
        self._pubnote = {"text": txt, "go": go, "msg": msg}
        try:
            w.lift()
            txt.focus_set()
        except Exception:
            pass
        return w

    def _do_publish_workfile(self, notes):
        p = self.save()                      # into the context's work folder
        if not p:
            return
        self._publish_workfile(p, notes)

    def _publish_workfile(self, p, notes=""):
        """Register a saved script in ShotGrid as the context's work
        file, with the artist's notes."""
        import shot_tracker
        ctx, cfg = self.shot(), self.cfg()
        if not ctx or not shot_tracker.uses_shotgrid(cfg):
            return self.confirm(
                "Saved", f"Saved the script:\n\n{os.path.basename(p)}\n\n"
                         f"in  {os.path.dirname(p)}\n\n"
                         + ("Not published: ShotGrid is not set up (Setup)."
                            if ctx else
                            "Not published: no sequence, beat or shot is "
                            "chosen at the top."))
        ctx = dict(ctx)
        name = os.path.splitext(os.path.basename(p))[0]
        where = shot_tracker.shot_label(dict(ctx, task=""))
        self.say(f"Publishing {name} to {where}\u2026")

        def done(res, err):
            if err:
                return self.confirm(
                    "Saved \u2014 not published",
                    f"Saved the script:\n\n{os.path.basename(p)}\n\n"
                    f"in  {os.path.dirname(p)}\n\n"
                    f"But it was NOT published to ShotGrid:\n{err}", err=True)
            if res:
                if res.get("publish_id"):    # results are linked to it
                    self.script["workfile"] = {
                        "id": res["publish_id"], "entity": "PublishedFile",
                        "version": res.get("version")}
                task = (ctx.get("shot") and self.cfg().get("out_task")) or ""
                self.confirm(
                    "Workfile published",
                    "The workfile was saved and published to ShotGrid.\n\n"
                    f"Version:   v{res['version']:03d}\n"
                    f"Target:    {where}"
                    + (f"  \u00b7  task {task}" if task else "") + "\n"
                    f"Type:      {res['type']}\n\n"
                    f"File:   {os.path.basename(res['path'])}\n"
                    f"in  {os.path.dirname(res['path'])}")
        self._bg(lambda: shot_tracker.backend(cfg).publish_workfile(
            ctx, p, name, notes), done)

    def load_latest(self):
        """The Load button. With a sequence, beat or shot chosen at the
        top: load the latest work file published there, no questions.
        With nothing chosen (or nothing published there): the file
        browser."""
        import shot_tracker
        ctx, cfg = self.shot(), self.cfg()
        if self.app._pipeline_state is not None:
            return self.say("Wait for the run to finish.", err=True)
        if not ctx or not ctx.get("sequence") or not cfg.get("storage"):
            return self._load_and_tell()
        if not self._offer_work_save():
            return
        ctx = dict(ctx)
        where = shot_tracker.shot_label(dict(ctx, task=""))
        preview = the(self.script, "input").get("preview")
        self.say(f"Looking for the latest work file of {where}\u2026")

        def done(res, err):
            if err or not res:
                self.say(f"Nothing is published for {where} yet"
                         + (f" ({err})" if err else "")
                         + " \u2014 choose a script file.", err=True)
                folder = None
                try:
                    folder = shot_tracker.work_dir(cfg, ctx)
                except Exception:
                    pass
                return self._load_and_tell(start=folder)
            if not self.load(res["path"], keep_context=(ctx, preview)):
                return
            if res.get("id"):            # results are linked to it
                self.script["workfile"] = {
                    "id": res["id"], "entity": "PublishedFile",
                    "version": res.get("version")}
            v = f" v{int(res['version']):03d}" if res.get("version") else ""
            note = " ".join(str(res.get("notes") or "").split())
            note = note.replace("Studio Toolbox script", "").strip(" \u2014")
            self.confirm(
                "Workfile loaded",
                "The latest published workfile was loaded.\n\n"
                f"Version:   {v.strip() or 'not numbered'}\n"
                f"Target:    {where}\n"
                f"From:      {res['from']}\n\n"
                f"File:   {os.path.basename(res['path'])}\n"
                f"in  {os.path.dirname(res['path'])}"
                + (f"\n\nNotes: \u201c{note[:300]}\u201d" if note else ""))
        self._bg(lambda: shot_tracker.latest_workfile(cfg, ctx), done)

    def _load_and_tell(self, start=None):
        """Load from the file browser, then say which file it was."""
        if not self.load(start=start):
            return False
        import re as _re
        m = _re.search(r"_v(\d+)$", os.path.splitext(
            os.path.basename(self.path))[0])
        self.confirm("Workfile loaded",
                     "The workfile you chose was loaded.\n\n"
                     + (f"Version:   v{int(m.group(1)):03d}\n" if m else "")
                     + f"File:   {os.path.basename(self.path)}\n"
                     f"in  {os.path.dirname(self.path)}")
        return True

    def load(self, path=None, start=None, keep_context=None):
        if not path:
            os.makedirs(SCRIPT_DIR, exist_ok=True)
            path = filedialog.askopenfilename(
                title="Load a Studio Toolbox script",
                initialdir=start if start and os.path.isdir(start)
                else SCRIPT_DIR,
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
        self.say(f"Loaded {os.path.basename(path)} \u2014 click a node to "
                 "see its settings.")
        self.redraw()
        self._block_refresh()
        if keep_context:
            # Loaded for the level chosen at the top: it stays chosen,
            # whatever the file itself was last saved with.
            # A published copy (name_v###) is a record: what is worked
            # on, and saved, is the script it was a copy of.
            import re as _re
            base = _re.sub(r"_v\d+$", "", os.path.splitext(
                os.path.basename(path))[0])
            self.script["name"] = base
            self.path = os.path.join(os.path.dirname(path), base + SCRIPT_EXT)
            inp = the(self.script, "input")
            inp["shot"] = dict(keep_context[0])
            if keep_context[1]:
                inp["preview"] = keep_context[1]
            else:
                inp.pop("preview", None)
        try:
            if self.shot():
                self._ctx_sync()            # the script's own context
            else:
                self._ctx_apply(read=False)
        except Exception:
            pass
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

    def context_shots(self, done):
        """Every shot of the context (its beat, else its sequence), off
        the Tk thread: done(list of shot contexts, error)."""
        import shot_tracker
        ctx, cfg = self.shot() or {}, self.cfg()

        def work():
            be = shot_tracker.backend(cfg)
            return [dict(s, task=ctx.get("task") or cfg.get("task") or "")
                    for s in be.shots(ctx["project"])
                    if s["sequence"] == ctx.get("sequence")
                    and (not ctx.get("beat") or s.get("beat") == ctx["beat"])]
        self._bg(work, done)

    def run(self):
        """Run the script. Shot Mode off with a sequence (or a beat)
        chosen: on every shot in it, each reading its own latest
        publish and writing to its own folder. Otherwise: on the Input
        as it stands."""
        if self.app._pipeline_state is not None:
            return self.say("Wait for the run to finish.", err=True)
        ctx = self.shot() or {}
        inp = the(self.script, "input")
        if not self.shot_mode and ctx.get("sequence") and not ctx.get("shot") \
                and not inp.get("picked") and self.tracker_ready():
            import shot_tracker
            if not self._offer_work_save():
                return
            self.stash()
            where = shot_tracker.context_name(ctx)
            self.say(f"Listing the shots of {where}\u2026")

            def got(shots, err):
                if err:
                    return self.say(str(err), err=True)
                if not shots:
                    return self.say(f"There are no shots in {where} to run "
                                    "on.", err=True)
                self.say(f"Running on the {len(shots)} shot(s) of {where}.")
                self._run_shots(shots)
            return self.context_shots(got)
        return self.run_input()

    # ── the patience notice ──────────────────────────────────────────
    # Only models that run on fal.ai AND take many frames per call
    # (App.FAL_VIDEO_MODELS) are slow enough to warrant it; a script of
    # local nodes (tone map, ESRGAN, Z Depth, RIFE...) runs quietly.

    MANY_SHOTS_TEXT = ("Furthermore, you are running this on multiple shots. "
                       "This can take hours, rather than minutes.")

    def _has_fal_video_node(self):
        """True when a node of the script that will run has a fal.ai
        video model switched on."""
        fal = getattr(self.app, "FAL_VIDEO_MODELS", None) or ()
        for n in self.script["nodes"]:
            if is_bypassed(n, self.shot_mode):
                continue
            models = ((n.get("settings") or {}).get("state")
                      or {}).get("models") or {}
            try:
                if any(on and m in fal for m, on in dict(models).items()):
                    return True
            except Exception:
                pass
        return False

    def patience(self, always=False, many=False):
        """The app's "external models are slow" notice, once at the
        start of a run from the graph: when the script has a node with
        a fal.ai video model switched on, and nothing else. (`always`
        only widens the text for a many-shot run, never the trigger.) "I
        hear you" keeps it away for the rest of the session. (During
        the run itself the modules' own notices stay quiet, or there
        would be one per node per shot.)"""
        app = self.app
        if getattr(app, "_ng_notice_heard", False):
            return False
        if not self._has_fal_video_node():
            return False
        try:
            app._slow_notice_heard = False
            if many:
                # A run over several shots: the notice says more. (One
                # already up from before is replaced, to carry the text.)
                app._slow_notice_close()
                app.SLOW_NOTICE_TEXT = (type(app).SLOW_NOTICE_TEXT + "\n\n"
                                        + self.MANY_SHOTS_TEXT)
            try:
                shown = app._slow_model_notice()
            finally:
                app.__dict__.pop("SLOW_NOTICE_TEXT", None)

            def heard(_e=None):
                app._ng_notice_heard = True
                app._slow_notice_heard = True
                app._slow_notice_close()
            if shown:
                app._slow_notice_small.bind("<Button-1>", heard)
            return bool(shown)
        except Exception:
            return False

    def run_input(self):
        if not self._offer_work_save():
            return
        self.stash()
        self.patience()
        self.status.clear()
        self.log_lines = []
        self.redraw()

        def on_log(msg):
            self.log_lines.append(msg)
            self._block_log_add(msg)
            self.say(msg.strip().splitlines()[-1][:200],
                     err=msg.startswith("✖"))

        def on_node(nid, status):
            self.status[nid] = status
            self.redraw()

        def on_done(ok, outputs):
            self._outputs = outputs
            self._cache_changed()
            self.redraw()
            out = the(self.script, "output")
            if ok and out and outputs.get(out["id"]):
                last = outputs[out["id"]]
                self.say(f"✓ Done — {last}")
        try:
            self._cache.script = self.script
            self._run_window = None               # a Run Chain: every frame
            run_script(self.app, self.script, on_log=on_log, on_done=on_done,
                       on_node=on_node, cache=self._cache)
        except Exception as ex:
            self.say(str(ex), err=True)

    # ── executing a node caches its result ───────────────────────────
    def _cfg_quiet(self):
        try:
            import shot_tracker
            return shot_tracker.load_config()
        except Exception:
            return {}

    def _stamp_now(self, path):
        """input_stamp, asked of the disk at most every few seconds (a
        redraw asks for every node)."""
        import time
        memo = self.__dict__.get("_stamp_memo")
        if memo and memo[0] == path and time.time() - memo[1] < 3.0:
            return memo[2]
        v = input_stamp(path) if path else None
        self._stamp_memo = (path, time.time(), v)
        return v

    _run_window = None        # the frames the run in hand is on (None: all)

    def _sig_now(self, nid):
        """The fingerprint the run in hand records its results under."""
        return self._sig_for(nid, self._run_window)

    def _sig_for(self, nid, window=None):
        inp = the(self.script, "input")
        work = {}
        for n in self.script["nodes"]:
            if n["type"] in SHOT_SPECIFIC and is_upstream(self.script, n["id"], nid):
                try:
                    work[n["id"]] = work_stamp(self.work_folder(n))
                except Exception:
                    pass
        return node_signature(self.script, nid, inp.get("path"), work,
                              self._stamp_now(inp.get("path")),
                              self.shot_mode, window)

    def _windows_here(self):
        """The frame spans in the cache that hold the playhead's frame
        (asked of the disk at most every couple of seconds)."""
        import time
        path = the(self.script, "input").get("path")
        memo = self.__dict__.get("_win_memo")
        if not (memo and memo[0] == path and time.time() - memo[1] < 2.0):
            memo = (path, time.time(),
                    windows_on_disk(self._cache.root, path) if path else [])
            self._win_memo = memo
        f = int(self._frame)
        return [w for w in memo[2] if w[0] <= f < w[1]]

    def cache_path(self, nid):
        """The folder holding this node's result for the frame the
        playhead is on, if it is cached and still good -- else None.
        A result of the whole shot first, then one of a run on a few
        frames that include this one."""
        import time
        wins = [None] + self._windows_here()
        try:
            sigs = [self._sig_for(nid, w) for w in wins]
        except Exception:
            return None
        memo = self.__dict__.setdefault("_hit_memo", {})
        m = memo.get(nid)
        if m and m[0] == sigs and time.time() - m[1] < 2.0:
            return m[2]
        p = None
        for sig in sigs:
            try:
                p = cache_hit(self._cache, nid, sig)
            except Exception:
                p = None
            if p:
                break
        memo[nid] = (sigs, time.time(), p)
        return p

    FRAME_CACHED = "#9A5A1E"      # a timeline box whose frame is cached

    def cached_frames(self):
        """Which of the shot's frames have a node's result in the
        cache: "all", or the spans [(lo, hi), ...] rendered by Run to
        Selected. Asked of the disk at most every couple of seconds."""
        import time
        memo = self.__dict__.get("_cf_memo")
        if memo and time.time() - memo[0] < 2.0:
            return memo[1]
        out = []
        try:
            path = the(self.script, "input").get("path")
            nodes = [n["id"] for n in self.script["nodes"]
                     if _MODULE.get(n["type"])
                     and not is_bypassed(n, self.shot_mode)]
            wins = windows_on_disk(self._cache.root, path) if path else []
            for w in [None] + wins:
                if any(cache_hit(self._cache, i, self._sig_for(i, w))
                       for i in nodes):
                    if w is None:
                        out = "all"
                        break
                    out.append(w)
        except Exception:
            out = []
        self._cf_memo = (time.time(), out)
        return out

    def _view_frame_colour(self, i):
        """The Input's timeline: a cached frame's box is slightly
        orange (the playhead keeps its own colour)."""
        try:
            if i == self._view_tl.current():
                return None
            have = self.cached_frames()
            if have == "all" or any(lo <= i < hi for lo, hi in have):
                return self.FRAME_CACHED
        except Exception:
            pass
        return None

    def _compare_soon(self, ms=60):
        """The compare picture is looked at again, once, shortly (the
        tab shown has to be laid out first; a dragged playhead calls
        this many times)."""
        cmp_ = self.__dict__.get("compare")
        if cmp_ is None:
            return
        if self.__dict__.get("_cmp_due"):
            return
        self._cmp_due = True

        def go():
            self._cmp_due = False
            cmp_.refresh()
        self.app.after(ms, go)

    def _cache_changed(self):
        """A run ended, or the cache was cleared: the boxes and the
        timeline are looked at afresh."""
        for k in ("_hit_memo", "_win_memo", "_cf_memo"):
            self.__dict__.pop(k, None)
        try:
            self._sam_no_wipe()         # (a run leaves SAM 3 in its wipe)
            self.compare.preview = None  # (the render is what counts now)
        except Exception:
            pass
        self._compare_soon()
        try:
            self._view_tl.refresh()
        except Exception:
            pass

    def frame_count(self):
        """How many frames the Input holds (None: not known yet)."""
        p = the(self.script, "input").get("path")
        if not p:
            return None
        if os.path.isdir(str(p)):
            return len(frame_files(p)) or None
        st = self.__dict__.get("_view_state") or {}
        if st.get("path") == p and int(st.get("n") or 0):
            return int(st["n"])
        # A movie whose length the viewer has not read (another node is
        # open, or it has not been looked at yet): asked of the file
        # itself, once. Without a length Render could not pick its few
        # frames and rendered the whole clip.
        try:
            key = (str(p), os.path.getmtime(str(p)))
        except Exception:
            return None
        memo = self.__dict__.setdefault("_movie_len", {})
        if key not in memo:
            cnt = 0
            try:
                app = self.app
                fps = float(app._ff_probe_fps(p) or 24.0)
                info = app._x264_probe(p)
                cnt = int(info.get("nb_frames") or 0) or int(
                    round(float(info.get("duration") or 0) * fps))
            except Exception:
                cnt = 0
            memo[key] = cnt
        return memo[key] or None

    def _whole_clip_node(self, n):
        """A Fix Missing Frames with markers saved for this shot: they
        are placed on the clip's own frames, so it runs on all of it."""
        if n["type"] != "fixframes" or not self.shot_mode:
            return False
        try:
            return bool(load_ff_work(self.work_folder(n)))
        except Exception:
            return False

    def cache_good(self, nid):
        return bool(self.cache_path(nid))

    # ── SAM 3: words only, or words and placed prompts ───────────────
    SAM_PICK_BUTTONS = ("sam_inc_btn", "sam_exc_btn", "sam_box_btn")

    def _sam_tools(self, on):
        """The SAM 3 tab for the node that is open. `on` (SAM 3 - Shot):
        Include / Exclude / Box are there and a click on the picture
        places a prompt. Off (SAM 3): the buttons are gone, a click on
        the picture places nothing, and points or a box left over from
        another node are cleared -- the text prompt is all it has.
        (Pick Opaque / Pick Transparent still read a pixel.)"""
        app = self.app
        self._sam_text_only = not on
        self._sam_gate_clicks()
        self._sam_no_wipe()
        # No AI-Removal and no Out .MOV in the graph: a SAM 3 node adds
        # its mattes to the stream, nothing else. Both are held off, and
        # their row is gone.
        try:
            for v in ("sam_removal_var", "sam_out_mov_var"):
                if getattr(app, v).get():
                    getattr(app, v).set(False)
            app._sam_removal_row.pack_forget()
        except Exception:
            pass
        btns = [getattr(app, b, None) for b in self.SAM_PICK_BUTTONS]
        btns = [b for b in btns if b is not None]
        try:
            for b in btns:
                b.pack_forget()
            if on and btns:
                first = (btns[0].master.pack_slaves() or [None])[0]
                for b in btns:
                    if first is not None:
                        b.pack(side="left", padx=(0, 3), before=first)
                    else:
                        b.pack(side="left", padx=(0, 3))
        except Exception:
            pass
        if not on:
            try:
                for o in getattr(app, "sam_objects", None) or []:
                    o["points"], o["bbox"] = [], None
                app._sam_redraw()
            except Exception:
                pass

    def _sam_no_wipe(self):
        """SAM 3's own wipe is not used in the graph (the viewport's
        Compare is): the module is kept out of its "wipe" mode, which
        it used to switch itself into after a preview or a run and
        which left the picture stuck in a wipe nobody could turn off."""
        app = self.app
        plain = getattr(app, "_sam_set_mode", None)
        if plain is None:
            return
        if not getattr(self, "_sam_mode_wrapped", False):
            self._sam_mode_wrapped = True
            # No playback of its own either: Play, Loop and the speed
            # button go (the graph's frame slider and Compare are the
            # viewer here).
            for name in ("sam_play_btn", "sam_loop_btn", "sam_speed_btn"):
                b = getattr(app, name, None)
                if b is not None:
                    try:
                        b.pack_forget()
                    except Exception:
                        pass

            def set_mode(mode, _plain=plain):
                return _plain("include" if mode == "wipe" else mode)
            app._sam_set_mode = set_mode

            # A preview's result goes to the viewport's Compare (the
            # plate against the masked element over the colour), not
            # to the module's own wipe drawing.
            # Only a preview asked for HERE counts: the module keeps the
            # last preview it ever made (on disk, from any session) and
            # redraws its old wipe from it at any nudge of a slider.
            real_preview = app._sam_preview

            def preview(*a, **k):
                self._sam_prev_for = (self.sel, int(self._frame))
                return real_preview(*a, **k)
            app._sam_preview = preview
            try:
                app.sam_preview_btn.configure(command=preview)
            except Exception:
                pass
            app._wipe_draw = lambda *a, **k: None    # (the old wipe, on resize)

            def to_compare(*_a, **_k):
                import numpy as np
                o = getattr(app, "_wipe_orig_base", None)
                m = getattr(app, "_wipe_mask_base", None)
                cmp_ = self.__dict__.get("compare")
                if o is None or m is None or cmp_ is None:
                    return
                if self.__dict__.get("_sam_prev_for") != (
                        self.sel, int(self._frame)):
                    return                  # a stale preview: not shown
                a = np.asarray(o.convert("RGB"))
                b = np.asarray(m.convert("RGB").resize(o.size))
                al = getattr(app, "_wipe_alpha_base", None)
                if al is not None:
                    al = np.asarray(al.convert("L").resize(o.size),
                                    np.float32) / 255.0
                cmp_.set_preview(self.sel, int(self._frame), a, b, al)
            app._wipe_draw_on_main = to_compare
        try:
            if getattr(app, "sam_mode", None) == "wipe":
                app._sam_set_mode("include")
            # nothing left of an old wipe: the plate, as it is
            app._wipe_orig_raw = app._wipe_mask_raw = None
            app._sam_redraw()
        except Exception:
            pass

    def _sam_gate_clicks(self):
        """Once: the SAM picture's mouse goes through a gate that lets
        nothing be placed while a text-only SAM 3 node is open."""
        app = self.app
        cv = getattr(app, "sam_canvas", None)
        if cv is None or getattr(self, "_sam_gated", False):
            return
        self._sam_gated = True

        def gate(handler):
            def go(e):
                if getattr(self, "_sam_text_only", False) \
                        and not getattr(app, "_sam_pick_luma", None):
                    return "break"
                return handler(e)
            return go
        for seq, name in (("<Button-1>", "_sam_canvas_click"),
                          ("<B1-Motion>", "_sam_canvas_drag"),
                          ("<ButtonRelease-1>", "_sam_canvas_release")):
            h = getattr(app, name, None)
            if h is not None:
                cv.bind(seq, gate(h))

    # Every module's own "stop after the frame in hand" flag.
    STOP_FLAGS = ("_usc_cancel", "_ups_cancel", "_det_cancel",
                  "_organic_cancel", "_sm_run_cancel", "_ip_vace_cancel",
                  "_rife_cancel", "_usc_prev_cancelled",
                  "_ups_prev_cancelled", "_det_prev_cancelled")

    def stop_run(self):
        """Stop: everything that is rendering stops. The script run and
        the shots still queued (Run on shots); Z Depth, Normals,
        AdjustMotionBlur and Retime at once; SAM 3's process is ended;
        a wait on fal.ai is given up; the studios stop after the frame
        in hand; previews too. (MOV -> EXR and Fix Missing Frames have
        no way to be interrupted: they finish their step, and nothing
        after them runs.)"""
        app = self.app
        st = app._pipeline_state
        busy = st is not None
        if st is not None:
            st["cancel"] = True
        q = self.__dict__.get("_shots_queue")
        if q:
            busy = True
            del q[:]
        for flag in self.STOP_FLAGS:
            try:
                setattr(app, flag, True)
            except Exception:
                pass
        try:                                   # SAM 3: its own process
            proc = getattr(app, "_sam_proc", None)
            if proc is not None and proc.poll() is None:
                busy = True
                proc.terminate()
        except Exception:
            pass
        try:                                   # anything out at fal.ai
            if getattr(app, "_fal_hold_n", 0):
                busy = True
                app._fal_cancel_all(ask=False)
        except Exception:
            pass
        for name in ("_usc_previewing", "_ups_previewing", "_det_previewing",
                     "_organic_running", "_usc_running", "_ups_running",
                     "_det_running", "_sm_running"):
            busy = busy or bool(getattr(app, name, False))
        if not busy:
            return self.say("Nothing is running.")
        self.say("Stopping every render\u2026")

    def frames_notice(self, text):
        """A small pop-up saying why a Render is doing more than the
        one frame. It does not hold the run up, and closes by itself."""
        self.last_frames_notice = text
        try:
            old = self.__dict__.get("_fn_win")
            if old is not None and old.winfo_exists():
                old.destroy()
            at = self.at
            win = tk.Toplevel(self.app)
            self._fn_win = win
            win.title("More than one frame")
            win.configure(bg=at.BG)
            win.resizable(False, False)
            try:
                win.transient(self.app)
            except Exception:
                pass
            tk.Label(win, text="This render needs more than one frame",
                     font=("Futura", 13), bg=at.BG, fg="#E0A030",
                     anchor="w").pack(fill="x", padx=20, pady=(16, 6))
            tk.Label(win, text=text, font=at.FSM, bg=at.BG, fg=at.W,
                     justify="left", anchor="w",
                     wraplength=380).pack(fill="x", padx=20)
            self.app._mkbtn(win, "OK", win.destroy).pack(pady=(12, 14))
            win.update_idletasks()
            x = self.app.winfo_rootx() + (self.app.winfo_width()
                                          - win.winfo_width()) // 2
            y = self.app.winfo_rooty() + 120
            win.geometry(f"+{max(0, x)}+{max(0, y)}")
            self.app.after(9000, lambda: win.winfo_exists() and win.destroy())
        except Exception:
            pass

    def _fal_cancelled(self):
        """The fal.ai render was cancelled from the progress bar: the
        script run stops, and a Run on shots ends after this shot."""
        st = self.app._pipeline_state
        if st is not None:
            st["cancel"] = True
        q = self.__dict__.get("_shots_queue")
        if q:
            left = len(q)
            del q[:]
            self.say(f"fal render cancelled \u2014 the {left} shot(s) still "
                     "to run were dropped.", err=True)
        elif st is not None:
            self.say("fal render cancelled \u2014 the run stops.", err=True)

    def execute(self, nid=None, all_frames=False):
        """Run the script as far as one node and keep what it wrote:
        the nodes after it then open on that result, and a later Run
        does not do the work again. A change to the node, to anything
        before it, or to the Input makes the cache stale.

        Only the frames around the playhead are rendered (run_window)
        -- `all_frames` for the whole shot."""
        nid = nid or self.sel
        n = node(self.script, nid) if nid else None
        if n is None or n["type"] in ("input", "output"):
            return self.say("Click the node to run to first.", err=True)
        if not self._offer_work_save():
            return
        self.stash()
        self.patience()
        self.status.clear()
        self.log_lines = []
        self.redraw()

        def on_log(msg):
            self.log_lines.append(msg)
            self._block_log_add(msg)
            self.say(msg.strip().splitlines()[-1][:200],
                     err=msg.startswith("\u2716"))

        def on_node(i, status):
            self.status[i] = status
            self.redraw()

        def on_done(ok, outputs):
            self._outputs.update(outputs)
            self._cache_changed()
            self._loaded_preview.clear()
            self.redraw()
            if not ok:
                return
            self.say(f"\u2713 {_LABEL[n['type']]} is cached \u2014 the nodes "
                     "after it work from this result until something "
                     "before it changes.")
            # The open node may be one that was waiting for these frames.
            cur = node(self.script, self.sel) if self.sel else None
            if cur is not None and _MODULE.get(cur["type"]):
                try:
                    self._preview(cur, _MODULE[cur["type"]])
                except Exception:
                    pass
        try:
            self._cache.script = self.script
            # On what the Input holds right now -- the preview shot, or
            # the shot's file as it was read -- not a fresh look-up of
            # "the latest publish" (with a beat or a sequence chosen
            # there is none, and the run never started).
            inp = the(self.script, "input")
            have = inp.get("path") if inp.get("path") and os.path.exists(
                str(inp.get("path"))) else None
            window, why = None, ""
            if not all_frames and have:
                count = self.frame_count()
                window, why = run_window(
                    self.script, nid, self._frame, count, self.shot_mode,
                    whole=self._whole_clip_node)
                if window:
                    # A span already rendered that holds this frame is
                    # used again: what is cached in it is not redone.
                    size = window[1] - window[0]
                    self.__dict__.pop("_win_memo", None)
                    held = [w for w in self._windows_here()
                            if w[1] - w[0] >= size]
                    if held:
                        window = min(held, key=lambda w: w[1] - w[0])
                if window and window[1] - window[0] == 1:
                    on_log(f"Render \u2014 frame {window[0] + 1} of {count}.")
                elif window:
                    on_log(f"Render \u2014 frames {window[0] + 1}"
                           f"\u2013{window[1]} of {count}"
                           + (f"  ({why})" if why else "") + ".")
                    if why:
                        self.frames_notice(
                            f"{why[0].upper()}{why[1:]}.\n\nRendering frames "
                            f"{window[0] + 1}\u2013{window[1]} "
                            f"({window[1] - window[0]} frames) instead of "
                            "the one frame.")
                elif why:
                    on_log(f"Render \u2014 every frame: {why}.")
                    self.frames_notice(
                        f"{why[0].upper()}{why[1:]}.\n\nRendering all "
                        f"{count or ''} frames instead of the one frame."
                        .replace("  ", " "))
            self._run_window = window
            self.__dict__.pop("_win_memo", None)
            run_script(self.app, self.script, on_log=on_log, on_done=on_done,
                       on_node=on_node, upto=nid, cache=self._cache,
                       input_override=have,
                       shot=inp.get("shot") if have else None,
                       frames=window)
        except Exception as ex:
            self.say(str(ex), err=True)

    def clear_cache(self):
        """Forget every cached result and delete the cache's folders
        (the footage and the Output's results are not in it)."""
        n = self._cache.wipe()
        self._cache_changed()
        self._outputs = {}
        self._loaded_preview.clear()
        self.redraw()
        self.say(f"Cache cleared \u2014 {n} input(s) removed from "
                 f"{self._cache.root}.")

    # ── colour is the Input's and the Output's business ──────────────
    def _hide_colour_rows(self):
        """Take every module's own Input colour / Output colour
        dropdown out of its panel (they are held at Auto / Same as
        input: see force_working_colour). The line under them that
        says what the frames were read as stays."""
        from tkinter import ttk
        hidden = []

        def forget(w):
            m = w.winfo_manager()
            if m == "pack":
                w.pack_forget()
            elif m == "grid":
                w.grid_remove()
            elif m == "place":
                w.place_forget()

        def walk(w, key):
            for c in w.winfo_children():
                try:
                    is_lbl = isinstance(c, tk.Label) and c.cget("text") in (
                        "Input colour", "Output colour")
                except Exception:
                    is_lbl = False
                if is_lbl:
                    row = c.master
                    kids = row.winfo_children()
                    if len(kids) > 6:
                        continue                 # not a row of its own
                    if not any(isinstance(k, ttk.Combobox) for k in kids):
                        # the dropdown is on the next line (a wide one)
                        sibs = row.master.winfo_children()
                        i = sibs.index(row)
                        if i + 1 < len(sibs) and any(
                                isinstance(k, ttk.Combobox)
                                for k in sibs[i + 1].winfo_children()):
                            forget(sibs[i + 1])
                    forget(row)
                    hidden.append((key, c.cget("text")))
                else:
                    walk(c, key)
        for key, tab in self.app.tabs.items():
            if key in ("setup", self.BLOCK_TAB):
                continue
            try:
                walk(tab, key)
            except Exception:
                pass
        # A dropdown built on a line of its own, away from its label.
        held = set()
        for pair in CS_VARS.values():
            for name in pair:
                var = getattr(self.app, name, None)
                if var is not None:
                    held.add(str(var))

        def boxes(w, key):
            for c in w.winfo_children():
                if isinstance(c, ttk.Combobox):
                    try:
                        mine = str(c.cget("textvariable")) in held
                    except Exception:
                        mine = False
                    if mine and c.winfo_manager():
                        forget(c)
                        hidden.append((key, "dropdown"))
                else:
                    boxes(c, key)
        for key, tab in self.app.tabs.items():
            if key not in ("setup", self.BLOCK_TAB):
                try:
                    boxes(tab, key)
                except Exception:
                    pass
        self._colour_rows_hidden = hidden
        for module in CS_VARS:
            force_working_colour(self.app, module)

    # ── the modules take their input from the node before ────────────
    def _lock_inputs(self):
        """A module's own input controls have no place in a graph: a
        node works on what the node before it hands over, and only the
        Input reads a file. Each module's picker ("click to select a
        folder"), Paint's and Lens's load buttons and the Batch "all
        shots in this folder" tick are taken out of its panel; a card
        left with nothing but text in it goes too."""
        app = self.app
        cards = []

        def gone(w):
            try:
                if w.winfo_manager() == "pack":
                    w.pack_forget()
                elif w.winfo_manager() == "grid":
                    w.grid_remove()
            except Exception:
                pass

        for attr in ("el", "ff_pick_lbl", "sam_lbl", "usc_picker_lbl",
                     "ups_picker_lbl", "det_picker_lbl"):
            lbl = getattr(app, attr, None)
            if lbl is None:
                continue
            try:
                gone(lbl.master)                  # the picker box
                cards.append(lbl.master.master)   # the card's inner frame
            except Exception:
                pass
        try:
            gone(app.sm_folder_btn.master)
        except Exception:
            pass
        try:
            inner = app.organic_src_lbl.master
            cards.append(inner)
            for w in inner.winfo_children():
                if isinstance(w, tk.Frame) and len(w.grid_slaves()) == 2:
                    gone(w)
                    break
        except Exception:
            pass
        self._input_cards = cards

    def _drop_empty_input_cards(self):
        """After the pickers and the colour rows are out: a Batch tick
        has no meaning here, and a card with only text left is hidden
        whole."""
        def controls(w):
            n = 0
            for c in w.winfo_children():
                if not c.winfo_manager():
                    continue
                if isinstance(c, tk.Label):
                    continue
                if isinstance(c, tk.Frame):
                    n += controls(c)
                else:
                    n += 1
            return n
        for inner in getattr(self, "_input_cards", []):
            try:
                for row in inner.winfo_children():
                    if isinstance(row, tk.Frame) and any(
                            isinstance(k, tk.Checkbutton)
                            and str(k.cget("text")).startswith("Batch:")
                            for k in row.winfo_children()):
                        row.pack_forget()
                if controls(inner) == 0:
                    inner.master.pack_forget()
            except Exception:
                pass

    def cfg(self):
        import shot_tracker
        return shot_tracker.load_config(
            project=(self.shot() or {}).get("project"))

    def shot(self):
        """The shot the Input is pointed at, or None."""
        inp = the(self.script, "input")
        return inp.get("shot") if inp else None

    def _bg(self, work, done):
        """Run `work()` off the Tk thread (tracker calls go over the
        network); `done(result, error)` back on it."""
        import threading
        box = {}

        def run():
            try:
                box["r"] = work()
            except Exception as ex:
                box["e"] = ex

        def poll():
            if t.is_alive():
                return self.app.after(80, poll)
            done(box.get("r"), box.get("e"))
        t = threading.Thread(target=run, daemon=True)
        t.start()
        self.app.after(80, poll)

    # ── Setup: shared storage and the tracker ────────────────────────
    # (label, setting, what it is in plain words, advanced?)
    SETUP_FIELDS = (
        ("1.  Where your shows are", None, None, False),
        ("Shows folder", "storage",
         "The folder on this Mac that holds every show.  Example: /Volumes/projects",
         False),
        ("Show", "sg_project",
         "The show you work on: its folder name in there, and its project "
         "name in ShotGrid.  Example: SHOWA", False),
        ("2.  ShotGrid  (leave empty to work from the folders only)", None, None, False),
        ("Site address", "sg_url",
         "The web address you open ShotGrid at.  "
         "Example: https://yourstudio.shotgrid.autodesk.com", False),
        ("Script name", "sg_script",
         "The name of the API script your ShotGrid admin made for this tool "
         "(ShotGrid: Admin \u2192 Scripts)", False),
        ("Script key", "sg_key", "That script's key", False),
        ("Folders", None, None, True),
        ("Results go to", "output_template",
         "Words in { } are filled in per shot: {storage} {project} "
         "{sequence} {shot} {task} {version}", True),
        ("Hand work goes to", "work_template",
         "Where a shot's paint, SAM 3 clicks and edited markers are kept", True),
        ("Show settings in", "show_settings",
         "The folder a show keeps its shared settings file in", True),
        ("Publish under task", "out_task",
         "The task results and work files are written and published "
         "under.  Normally: Expansion", True),
        ("Task to read", "task",
         "The task whose newest publish the Input reads at the chosen "
         "level.  Normally: Generation", True),
        ("Result publish type", "sg_output_type",
         "The ShotGrid publish type a shot's result is registered as.  "
         "Normally: Expansion EXR", True),
        ("Shot \u201clatest\u201d field", "sg_latest_field",
         "The Shot field pointed at its newest result (its code name in "
         "ShotGrid).  Normally: sg_latest_expansion.  Empty = leave the "
         "shot alone", True),
        ("Result name", "output_name",
         "What a shot's files and publish are called.  Normally: "
         "{shot}_{task_l}_v{version:03d}  \u2192  SH0120_expansion_v001",
         True),
        ("Preview movie fps", "preview_fps",
         "Frame rate of the .mov made of each published result for "
         "review in ShotGrid.  Normally: 24", True),
        ("Cache folder", "cache_dir",
         "Where the nodes' in-between results are kept (they are big: a "
         "fast local disk).  Empty = ~/.ai_toolbox/cache", True),
        ("ShotGrid extras", None, None, True),
        ("Your own login", "sg_login",
         "Only if you have no script: your ShotGrid login ...", True),
        ("Password", "sg_password", "... and password", True),
        ("Work file type", "sg_workfile_type",
         "The ShotGrid publish type a saved script is registered as", True),
        ("Beat field", "sg_beat_field",
         "The ShotGrid field on a Shot that holds its beat.  Empty = found "
         "by its name (\u201cBeat\u201d).  Example: sg_beat", True),
        ("Publish type", "sg_publish_type",
         "Read only publishes of this type.  Empty = the newest of any type", True),
        ("ShotGrid path", "map_from",
         "Only if ShotGrid stores paths that start differently than on this "
         "Mac.  Example: /mnt/projects ...", True),
        ("is on this Mac", "map_to", "... is here:  /Volumes/projects", True),
    )

    def _make_setup_card(self):
        """The Setup tab gets a card for shared storage and the tracker,
        at the top of its column (the column does not scroll, and the
        fields would not fit under the components): a one-line summary
        and a button that opens the settings window. The settings live
        in ~/.ai_toolbox/tracker.json (shot_tracker.CONFIG_PATH), not in
        a script."""
        app, at = self.app, self.at
        comp = app.__dict__.get("_setup_comp_frame")
        if comp is None:
            return
        comp_card = comp.master
        column = comp_card.master
        card = tk.Frame(column, bg=at.S, highlightthickness=1,
                        highlightbackground=at.BD, highlightcolor=at.BD)
        card.pack(fill="x", padx=16, pady=(4, 0), before=comp_card)
        tk.Label(card, text="Shots \u2014 shared storage & ShotGrid",
                 font=at.FSM, bg=at.S, fg=at.G).pack(anchor="w", padx=10,
                                                     pady=(5, 0))
        row = tk.Frame(card, bg=at.S)
        row.pack(fill="x", padx=10, pady=(2, 8))
        self._setup_summary = tk.Label(row, text="", font=at.FSM, bg=at.S,
                                       fg=at.W, anchor="w", justify="left",
                                       wraplength=220)
        self._setup_summary.pack(side="left", fill="x", expand=True)
        app._mkbtn(row, "Set up\u2026", self.open_shots_setup).pack(side="right")
        self._setup_vars, self._setup_win = {}, None
        self._setup_summary_refresh()

    def _setup_summary_refresh(self):
        import shot_tracker
        cfg = shot_tracker.load_config()
        lbl = self.__dict__.get("_setup_summary")
        if lbl is None:
            return
        if not cfg.get("storage") and not shot_tracker.uses_shotgrid(cfg):
            lbl.configure(text="Not set up \u2014 inputs are chosen by hand.",
                          fg="#DDAA44")
            return
        lbl.configure(
            text=("Storage: " + (cfg.get("storage") or "not set") + "\n"
                  + ("ShotGrid: " + cfg["sg_url"] if shot_tracker.uses_shotgrid(cfg)
                     else "No ShotGrid \u2014 shots are read from the storage folders")),
            fg=at_w(self))

    # ── Shot Mode ────────────────────────────────────────────────────
    # Off (the default): the script is procedural -- it is built to run
    # on any shot, so everything that is work on ONE shot is out of
    # reach: no Paint Studio node, no clicks or boxes in SAM 3 (its text
    # prompt works on any shot), no clearing of Fix Missing Frames
    # markers; no hand work is loaded, saved or used by a run.
    # On: the artist is working on one shot, which must be chosen
    # first. Hand work is saved to that shot without asking, the script
    # is saved in the shot's work folder, and the Input and Output are
    # that shot's and nothing else's.
    shot_mode = False
    HIDDEN_WITHOUT_SHOT = ("smudge",)

    def _make_shot_tile(self):
        """The Shot Mode switch, in the window's top bar: a small tile
        like the model tiles -- a hand gun, "Shot Mode", lit when on."""
        at = self.at
        self.app._ng_shot_mode = False
        logo = self._find_logo()
        try:
            header = logo.master.master
        except Exception:
            header = None
        if header is None:
            return
        tile = tk.Frame(header, bg=at.S, highlightthickness=1,
                        highlightbackground=at.BD, cursor="hand2")
        tile.pack(side="right", padx=(0, 10), pady=6)
        cv = tk.Canvas(tile, width=34, height=24, bg=at.S, highlightthickness=0,
                       cursor="hand2")
        cv.pack(side="left", padx=(8, 4), pady=4)
        col = tk.Frame(tile, bg=at.S)
        col.pack(side="left", padx=(0, 10))
        name = tk.Label(col, text="Shot Mode", font=at.FSM, bg=at.S, fg=at.W,
                        cursor="hand2", anchor="w")
        name.pack(anchor="w")
        state = tk.Label(col, text="off", font=at.FSM, bg=at.S, fg=at.G,
                         cursor="hand2", anchor="w")
        state.pack(anchor="w")
        self._shot_tile = (tile, cv, col, name, state)
        for w in (tile, cv, col, name, state):
            w.bind("<Button-1>", lambda _e: self.toggle_shot_mode())
        self._shot_tile_draw()

    def _shot_tile_draw(self):
        tile = getattr(self, "_shot_tile", None)
        if not tile:
            return
        at = self.at
        frame, cv, col, name, state = tile
        on = self.shot_mode
        bg = "#2A2110" if on else at.S
        fg = "#E0A030" if on else "#8A8A8A"
        frame.configure(bg=bg, highlightbackground="#E0A030" if on else at.BD)
        for w in (cv, col, name, state):
            w.configure(bg=bg)
        name.configure(fg="#E0A030" if on else at.W)
        text = "off"
        if on:
            sh = self.shot()
            text = (sh.get("shot") if sh else "") or "this input"
        state.configure(text=text, fg="#E0A030" if on else at.G)
        try:
            # Without Shot Mode the script is for every shot of the beat
            # or sequence; the one chosen is only the one looked at.
            self._ctx_labels["shot"].configure(
                text="Shot" if on else "Preview shot",
                fg="#E0A030" if on else at.G)
        except Exception:
            pass
        cv.delete("all")
        # a hand gun, pointing left
        cv.create_rectangle(3, 6, 27, 11, fill=fg, outline="")       # slide
        cv.create_rectangle(1, 7, 4, 10, fill=fg, outline="")        # muzzle
        cv.create_polygon(19, 11, 28, 11, 31, 22, 23, 22, fill=fg,
                          outline="")                               # grip
        cv.create_arc(12, 8, 22, 18, start=180, extent=180, style="arc",
                      outline=fg, width=1)                           # guard
        cv.create_line(18, 11, 17, 15, fill=fg, width=1)             # trigger
        cv.create_rectangle(24, 4, 27, 6, fill=fg, outline="")       # sight

    def toggle_shot_mode(self, on=None):
        on = (not self.shot_mode) if on is None else bool(on)
        if self.app._pipeline_state is not None:
            return self.say("Wait for the run to finish.", err=True)
        if not on:
            if not self._offer_work_save():       # the shot's work is kept
                return
            self._set_shot_mode(False)
            # Back to the beat / sequence; the shot stays as the preview.
            return self._ctx_apply(read=False)
        inp = the(self.script, "input")
        if (self.shot() or {}).get("shot"):
            return self._set_shot_mode(True)
        if self.tracker_ready() and getattr(self, "_ctx_vars", None) \
                and self._ctx_get("shot"):
            # The preview shot becomes THE shot.
            self.shot_mode = True
            self._ctx_apply(read=False)
            return self._set_shot_mode(True)
        if self.tracker_ready():
            # A shot has to be chosen before going on.
            try:
                self._ctx_boxes["shot"].focus_set()
            except Exception:
                pass
            return self.say("Shot Mode needs a shot: choose one in the "
                            "Preview shot drop-down (top right) first.",
                            err=True)
        if inp.get("path"):
            self._set_shot_mode(True)
            return self.say("Shot Mode is on for this input \u2014 its work "
                            "is saved beside the input files. Set the Shows "
                            "folder in Setup to choose shots by name.")
        self.say("Shot Mode needs a shot: set the Shows folder in Setup, or "
                 "choose an input first.", err=True)

    def _set_shot_mode(self, on):
        self.shot_mode = bool(on)
        self.app._ng_shot_mode = self.shot_mode
        if on:
            out = the(self.script, "output")
            if out.get("path") and self.shot() and self.cfg().get("storage"):
                out.pop("path", None)          # the output is the shot's
        self._shot_widgets()
        self._shot_tile_draw()
        self._loaded_preview.clear()
        self.redraw()
        self._block_refresh()
        n = node(self.script, self.sel) if self.sel else None
        if on and n is not None and n["type"] in SHOT_SPECIFIC:
            self._load_work(n)
        if not on and n is not None and n["type"] in self.HIDDEN_WITHOUT_SHOT:
            self.sel = None
            self.app.show(self.BLOCK_TAB)
            self._block_panel(None)
            self.redraw()
        sh = self.shot()
        if on:
            import shot_tracker
            self.say("Shot Mode on \u2014 "
                     + (shot_tracker.shot_label(sh) if sh else "this input")
                     + ". Paint, SAM 3 clicks and marker edits are saved to "
                       "this shot.")
        else:
            self.say("Shot Mode off \u2014 the script runs on any shot; work "
                     "that belongs to one shot is put away.")

    def _shot_widgets(self):
        """Show or hide the controls that are work on one shot."""
        app, on = self.app, self.shot_mode

        def vis(w, show):
            try:
                if show and not w.winfo_manager():
                    w.pack(**self._shot_packs[w])
                elif not show and w.winfo_manager() == "pack":
                    self._shot_packs[w] = {k: v for k, v in w.pack_info().items()
                                           if k != "in"}
                    w.pack_forget()
            except Exception:
                pass
        if not hasattr(self, "_shot_packs"):
            self._shot_packs = {}
            ws = []
            # SAM 3: Include / Exclude / Box / Clear (the clicks)
            for a in ("sam_inc_btn", "sam_exc_btn", "sam_box_btn"):
                w = getattr(app, a, None)
                if w is not None:
                    ws.append(w)
            try:
                sibs = app.sam_box_btn.master.winfo_children()
                ws.append(sibs[sibs.index(app.sam_box_btn) + 1])     # Clear
            except Exception:
                pass
            # Fix Missing Frames: the two "clear marker" buttons (they
            # sit in the timeline bar, which is not inside the tab)
            roots = [app.tabs.get("fixframes"),
                     (getattr(app, "_tl_frames", None) or {}).get("fixframes")]
            stack = [r for r in roots if r is not None]
            while stack:
                w = stack.pop()
                try:
                    kids = w.winfo_children()
                except Exception:
                    continue
                for c in kids:
                    try:
                        if isinstance(c, tk.Label) and c.cget("text") in (
                                "Remove all in timeline", "Remove selected"):
                            ws.append(c.master)       # the button is a frame
                            continue
                    except Exception:
                        pass
                    stack.append(c)
            self._shot_ws = ws
            # SAM 3's viewer: a click places a point -- only in Shot Mode.
            cvs = getattr(app, "sam_canvas", None)
            if cvs is not None:
                def guard(fn):
                    def run(e):
                        if self.shot_mode:
                            return fn(e)
                        self.say("Clicks and boxes are work on one shot: "
                                 "turn on Shot Mode (top right). The text "
                                 "prompt works on any shot.", err=True)
                        return "break"
                    return run
                for ev, fn in (("<Button-1>", app._sam_canvas_click),
                               ("<B1-Motion>", app._sam_canvas_drag),
                               ("<ButtonRelease-1>", app._sam_canvas_release)):
                    quiet = ev != "<Button-1>"
                    g = guard(fn)
                    cvs.bind(ev, (lambda e, fn=fn: fn(e) if self.shot_mode
                                  else "break") if quiet else g)
        for w in self._shot_ws:
            vis(w, on)

    # ── the context: Sequence / Beat / Shot ──────────────────────────
    # Three drop-downs left of the Shot Mode tile, each "-" until one
    # is chosen. The deepest level chosen is the context everything
    # follows: what the Input reads (that level's latest publish), where
    # Save puts the script and where the Output writes. Nothing chosen
    # is the show itself. A launcher sets it from outside with the
    # environment variable STUDIO_TOOLBOX_CONTEXT=SHOW/SEQ/BEAT/SHOT
    # ("-" for a level not set); it is the variable the multi-shot
    # workflow turns on.
    CTX_LEVELS = (("sequence", "Sequence"), ("beat", "Beat"), ("shot", "Shot"))

    def _make_context_bar(self):
        from tkinter import ttk
        import shot_tracker
        at = self.at
        self._ctx_vars, self._ctx_boxes, self._ctx_labels = {}, {}, {}
        self._ctx_project = None          # a launcher's show, else Setup's
        logo = self._find_logo()
        try:
            header = logo.master.master
        except Exception:
            return
        bar = tk.Frame(header, bg=at.BG)
        bar.pack(side="right", padx=(0, 10))
        self._ctx_show_lbl = tk.Label(bar, text="", font=at.FSM, bg=at.BG,
                                      fg="#C6A455")
        self._ctx_show_lbl.pack(side="left", padx=(0, 8))
        self._ctx_show_lbl.bind(
            "<Button-1>", lambda _e: self.open_shots_setup()
            if getattr(self, "_ctx_why", None) else None)
        for key, label in self.CTX_LEVELS:
            col = tk.Frame(bar, bg=at.BG)
            col.pack(side="left", padx=(0, 6))
            lb = tk.Label(col, text=label, font=at.FSM, bg=at.BG, fg=at.G,
                          anchor="w")
            lb.pack(anchor="w")
            self._ctx_labels[key] = lb
            v = tk.StringVar(value=shot_tracker.UNSET)
            cb = ttk.Combobox(col, textvariable=v, values=[shot_tracker.UNSET],
                              state="readonly", font=at.FSM, width=11)
            cb.pack()
            cb.bind("<<ComboboxSelected>>",
                    lambda _e, k=key: self._ctx_changed(k))
            self._ctx_vars[key], self._ctx_boxes[key] = v, cb
        # Refresh: read the lists, and what is published, again.
        rf = tk.Label(bar, text="\u27f3 Refresh", font=at.FSM, bg=at.BG,
                      fg="#C6A455", cursor="hand2")
        rf.pack(side="left", padx=(2, 0), anchor="s", pady=(0, 2))
        rf.bind("<Button-1>", lambda _e: self.refresh_context())
        self._ctx_refresh_lbl = rf
        self._ctx_last = None
        self.app.after(700, self._ctx_start)

    def _ctx_show(self):
        return self._ctx_project or self.cfg().get("sg_project") or ""

    def _ctx_start(self):
        """At launch: the context a launcher set, else the show."""
        import shot_tracker
        ctx = shot_tracker.env_context()
        if ctx:
            self._ctx_project = ctx["project"]
            return self.set_context(ctx)
        self._ctx_fill()
        self._ctx_apply(read=False)

    def _ctx_get(self, key):
        import shot_tracker
        v = self._ctx_vars[key].get()
        return "" if v == shot_tracker.UNSET else v

    def context(self):
        """The context the drop-downs say, or None (no show known)."""
        import shot_tracker
        show = self._ctx_show()
        if not show or not getattr(self, "_ctx_vars", None):
            return None
        return shot_tracker.shot_context(
            show, self._ctx_get("sequence"),
            self._ctx_get("shot") if self.shot_mode else "",
            self.cfg().get("task") or "", beat=self._ctx_get("beat"))

    def preview_shot(self):
        """Shot Mode off: the shot looked at while the script is built
        for all of them ("" = none chosen)."""
        if self.shot_mode or not getattr(self, "_ctx_vars", None):
            return ""
        return self._ctx_get("shot")

    def _ctx_fill(self, then=None):
        """Fill the three lists for what is chosen above each (off the
        Tk thread: ShotGrid is a network call)."""
        import shot_tracker
        if not getattr(self, "_ctx_vars", None):
            return
        show = self._ctx_show()
        self._ctx_show_lbl.configure(text=show)
        seq, beat = self._ctx_get("sequence"), self._ctx_get("beat")
        cfg = self.cfg()
        ready = bool(show) and self.tracker_ready()

        def work():
            if not ready:
                return [], [], []
            be = shot_tracker.backend(cfg)
            seqs = be.sequences(show)
            beats = be.beats(show, seq) if seq else []
            shots = be.shots_in(show, seq, beat) if seq else []
            return seqs, beats, shots

        def done(res, err):
            lists = res if res and not err else ([], [], [])
            # Empty lists say why, where the show's name would be.
            why = None
            if err:
                why = str(err)
            elif not self.tracker_ready():
                why = "Set the Shows folder in Setup"
            elif not show:
                why = "Set the Show in Setup"
            elif not lists[0]:
                if shot_tracker.uses_shotgrid(cfg):
                    why = (f"ShotGrid has no shots with a sequence in "
                           f"project \u201c{show}\u201d")
                else:
                    base = os.path.join(str(cfg.get("storage")), show)
                    why = (f"No sequence folders in {base}"
                           if os.path.isdir(base) else f"Not found: {base}")
                    if not os.path.isdir(base) and shot_tracker.holding_folder(
                            cfg.get("storage"), show):
                        why = "The Shows folder is set one level too deep"
            self._ctx_why = why
            self._ctx_show_lbl.configure(
                text=((why[:64] + "  \u2014 click to fix") if why else show),
                fg="#FF6666" if why else "#C6A455",
                cursor="hand2" if why else "")
            if why:
                self.say("Sequence / Beat / Shot: " + why, err=True)
            for (key, _l), vals in zip(self.CTX_LEVELS, lists):
                cb = self._ctx_boxes[key]
                cb.configure(values=[shot_tracker.UNSET] + list(vals))
                if self._ctx_get(key) and self._ctx_get(key) not in vals:
                    # keep a launcher's value even if the list lacks it
                    cb.configure(values=[shot_tracker.UNSET] + list(vals)
                                 + [self._ctx_get(key)])
            if then:
                then()
        self._bg(work, done)

    def refresh_context(self):
        """Ask ShotGrid (or the folders) again: the three lists, and the
        latest publish of the level chosen -- a new version published
        since is picked up. A file chosen by hand on the Input stays."""
        if self.app._pipeline_state is not None:
            return self.say("Wait for the run to finish.", err=True)
        if not self._offer_work_save():
            return
        self.say("Refreshing\u2026")
        try:
            self._ctx_refresh_lbl.configure(fg=self.at.G)
        except Exception:
            pass

        def then():
            try:
                self._ctx_refresh_lbl.configure(fg="#C6A455")
            except Exception:
                pass
            if getattr(self, "_ctx_why", None):
                return                      # the reason is already shown
            ctx = self.shot() or self.context()
            inp = the(self.script, "input")
            if not ctx or not self.cfg().get("storage"):
                return self.say("Refreshed.")
            if inp.get("manual") and inp.get("path") and inp.get("publish") is None \
                    and self._ctx_manual_kept(inp):
                return self.say("Lists refreshed. The Input keeps the file "
                                "chosen by hand.")
            self.set_context(ctx, read=True, sync=False)
        self._ctx_fill(then=then)

    @staticmethod
    def _ctx_manual_kept(inp):
        """A file the user picked on the Input (not one merely left in
        place because nothing was published) is not replaced."""
        return bool(inp.get("picked"))

    def _ctx_changed(self, key):
        """A drop-down was used: everything below it starts over."""
        import shot_tracker
        if self.app._pipeline_state is not None or not self._offer_work_save():
            return self._ctx_sync()               # put the boxes back
        order = [k for k, _l in self.CTX_LEVELS]
        for k in order[order.index(key) + 1:]:
            self._ctx_vars[k].set(shot_tracker.UNSET)
        if not self._ctx_show():
            self.say("Set the Show in Setup first (Setup \u2192 Shots).",
                     err=True)
            return self._ctx_sync()
        if key == "shot" and self._ctx_get("shot") and not self._ctx_get("beat"):
            # A shot picked with no beat chosen: fill its own beat in,
            # so the shot is always the same place whichever way it
            # was reached.
            show, seq, shot = (self._ctx_show(), self._ctx_get("sequence"),
                               self._ctx_get("shot"))
            cfg = self.cfg()

            def found(beat, err):
                if beat and self._ctx_get("shot") == shot:
                    self._ctx_vars["beat"].set(beat)
                self._ctx_fill(then=self._ctx_apply)
            return self._bg(lambda: shot_tracker.backend(cfg).beat_of(
                show, seq, shot), found)
        self._ctx_fill(then=self._ctx_apply)

    def _ctx_apply(self, read=True):
        ctx = self.context()
        if ctx is None or not self.cfg().get("storage"):
            return
        self.set_context(ctx, read=read, sync=False,
                         preview=self.preview_shot())

    def _ctx_sync(self):
        """The drop-downs as the script's Input has it."""
        import shot_tracker
        if not getattr(self, "_ctx_vars", None):
            return
        self._ctx_normalise()
        ctx = self.shot() or {}
        if ctx.get("project") and ctx["project"] != self._ctx_show():
            self._ctx_project = ctx["project"]
        for key, _l in self.CTX_LEVELS:
            self._ctx_vars[key].set(ctx.get(key) or shot_tracker.UNSET)
        pv = the(self.script, "input").get("preview")
        if pv and not ctx.get("shot"):
            self._ctx_vars["shot"].set(pv)
        self._ctx_fill()

    def _ctx_normalise(self):
        """Shot Mode off: a shot named in the script's Input (a saved
        script, the shot picker, a launcher) is the preview shot, and
        the context is its beat or sequence."""
        inp = the(self.script, "input")
        ctx = inp.get("shot")
        if ctx and ctx.get("shot") and not self.shot_mode \
                and self.cfg().get("storage"):
            inp["preview"] = ctx["shot"]
            inp["shot"] = dict(ctx, shot="")
            for k in ("shot_id", "task_id"):
                inp["shot"].pop(k, None)

    def set_context(self, ctx, read=True, sync=True, preview=None):
        """Work in this context (show, sequence, beat or shot level):
        Save and the Output go to it, and the Input reads its latest
        publish -- or, with Shot Mode off and a preview shot chosen,
        that one shot's, to look at while the script is built for all
        of them. With nothing published the Input keeps its file."""
        import shot_tracker
        ctx = dict(ctx)
        ctx["task"] = ctx.get("task") or self.cfg().get("task") or ""
        inp = the(self.script, "input")
        had = inp.get("shot")
        if ctx.get("shot") and not self.shot_mode and preview is None \
                and self.cfg().get("storage"):
            preview, ctx["shot"] = ctx["shot"], ""       # (a launcher's shot)
        inp["shot"] = ctx
        if preview:
            inp["preview"] = preview
        else:
            inp.pop("preview", None)
        if sync:
            self._ctx_sync()
        if self.shot_mode and not ctx.get("shot"):
            self._set_shot_mode(False)            # no shot, no shot work
        self._work_sig = {}
        self._loaded_preview.clear()
        self.redraw()
        self._block_refresh()
        where = shot_tracker.shot_label(ctx)
        if not read:
            if had is None and inp.get("path"):
                inp["manual"] = True
            return
        cfg = self.cfg()
        rctx = dict(ctx, shot=preview) if preview else ctx   # what is read
        looking = f" (previewing {preview})" if preview else ""

        def done(res, err):
            if the(self.script, "input").get("shot") is not ctx:
                return                            # changed again meanwhile
            if err:
                if inp.get("path"):
                    inp["manual"] = True          # keep the file there is
                inp.pop("publish", None)
                self.redraw()
                self._block_refresh()
                return self.say(
                    f"{shot_tracker.shot_label(rctx)}: nothing published to read"
                    + ". The script is saved under "
                    + (shot_tracker.context_name(ctx) or "the show")
                    + (" and Run works on every shot in it."
                       if preview or not ctx.get("shot") else
                       " and the Output goes there."))
            path, pub = res
            inp.pop("manual", None)
            inp["publish"] = {"name": pub.get("name"),
                              "version": pub.get("version"),
                              "id": pub.get("id"),
                              "entity": pub.get("entity")}
            self.set_input(path, keep_shot=True)
            self.say(f"{where}{looking} \u2014 reading "
                     f"{os.path.basename(path)}."
                     + (f" ShotGrid had several things: {pub['why']}."
                        if pub.get("why") else "")
                     + (f" \u2716 No heads and tails: {pub['note']}."
                        if pub.get("note") else "")
                     + (" Run works on every shot of "
                        + shot_tracker.context_name(ctx) + "."
                        if not self.shot_mode and ctx.get("sequence") else ""),
                     err=bool(pub.get("note")))
        self._bg(lambda: shot_tracker.resolve_input(cfg, rctx), done)

    # ── what is published for the shot being read ────────────────────
    def read_context(self):
        """The context the Input reads: the shot (Shot Mode), the
        preview shot, or the level chosen."""
        inp = the(self.script, "input")
        ctx = inp.get("shot")
        if ctx and inp.get("preview") and not ctx.get("shot"):
            ctx = dict(ctx, shot=inp["preview"])
        return ctx

    def show_publishes(self):
        """A list of everything published for the shot being read --
        task, type, version, file -- to pick the right one from when
        the latest is not it, and to make its type the one always read."""
        import shot_tracker
        from tkinter import ttk
        at = self.at
        ctx = self.read_context()
        if not ctx:
            return self.say("Choose a shot first.", err=True)
        cfg = self.cfg()
        w = tk.Toplevel(self.app)
        w.title("Published \u2014 " + shot_tracker.shot_label(ctx))
        w.configure(bg=at.BG)
        w.geometry("980x460")
        info = tk.Label(w, text="Reading\u2026", font=at.FSM, bg=at.BG, fg=at.G,
                        anchor="w", justify="left", wraplength=940)
        info.pack(fill="x", padx=12, pady=(10, 4))
        cols = ("task", "type", "version", "frames", "name", "file")
        tv = ttk.Treeview(w, columns=cols, show="headings", height=12)
        for c, wd in zip(cols, (100, 120, 60, 70, 200, 400)):
            tv.heading(c, text=c.capitalize())
            tv.column(c, width=wd, anchor="w")
        tv.pack(fill="both", expand=True, padx=12)
        br = tk.Frame(w, bg=at.BG)
        br.pack(fill="x", padx=12, pady=8)
        rows = {}

        def chosen():
            sel = tv.selection()
            return rows.get(sel[0]) if sel else None

        def use():
            r = chosen()
            if not r:
                return info.configure(text="Click a line first.", fg="#FF6666")
            if not r["path"] or not os.path.exists(r["path"]):
                return info.configure(
                    text=f"That file is not on this Mac: {r['raw_path']}",
                    fg="#FF6666")
            self.set_input(r["path"])
            w.destroy()
            self.say(f"Input: {os.path.basename(r['path'])} (chosen from "
                     "the publishes).")

        def always():
            r = chosen()
            if not r:
                return info.configure(text="Click a line first.", fg="#FF6666")
            new = dict(shot_tracker.load_config())
            if r.get("type") and r["type"] != "folder":
                new["sg_publish_type"] = r["type"]     # ("Version" = Versions)
            if r.get("task"):
                new["task"] = r["task"]
            shot_tracker.save_config(new)
            w.destroy()
            self.say(f"From now on the Input reads task \u201c{new.get('task')}\u201d"
                     + (f", type \u201c{new['sg_publish_type']}\u201d"
                        if new.get("sg_publish_type") else "") + ".")
            the(self.script, "input").pop("picked", None)
            self.refresh_context()
        self.app._mkbtn(br, "Use this one now", use).pack(side="left",
                                                          padx=(0, 4))
        self.app._mkbtn(br, "Always read this task / type", always).pack(
            side="left", padx=(0, 4))
        self.app._mkbtn(br, "Close", w.destroy).pack(side="left")

        def work():
            be = shot_tracker.backend(cfg)
            pubs = be.publishes(ctx)
            for r in pubs[:25]:                  # how long each one is
                r["frames"] = shot_tracker.media_length(r.get("path"))
            return pubs, be.shot_info(ctx)

        def done(res, err):
            if not w.winfo_exists():
                return
            if err:
                return info.configure(text=str(err), fg="#FF6666")
            pubs, cut = res
            text = f"{len(pubs)} thing(s) published for " \
                   + shot_tracker.shot_label(dict(ctx, task="")) + "."
            if cut:
                nice = {"sg_cut_in": "cut in", "sg_cut_out": "cut out",
                        "sg_cut_duration": "cut length", "sg_head_in": "head in",
                        "sg_tail_out": "tail out",
                        "sg_working_duration": "working length"}
                text += "  ShotGrid has the shot as: " + ", ".join(
                    f"{nice.get(k, k)} {v}" for k, v in cut.items()) + "."
            now = cfg.get("task")
            text += (f"\nThe Input reads the newest one on task \u201c{now}\u201d"
                     + (f" of type \u201c{cfg['sg_publish_type']}\u201d"
                        if cfg.get("sg_publish_type") else
                        "; when there are several kinds, the one whose length "
                        "matches the shot's cut (else the shortest), so the "
                        "shot and not its source clip") + ".")
            info.configure(text=text, fg=at.G)
            for r in pubs:
                iid = tv.insert("", "end", values=(
                    r.get("task") or "", r.get("type") or "",
                    f"v{int(r['version']):03d}" if r.get("version") else "",
                    r.get("frames") or "",
                    r.get("name") or "", r.get("raw_path") or r.get("path") or ""))
                rows[iid] = r
        self._bg(work, done)
        self._pub_win = w
        return w

    # ── the ShotGrid key is not for everyone ─────────────────────────
    # The Script key is not shown in the settings window, and cannot be
    # changed there, until the Amazon MGM logo at the top of the window
    # has been clicked UNLOCK_CLICKS times (for this session).
    LOCKED_FIELDS = ("sg_key",)
    _setup_imported = {}
    UNLOCK_CLICKS = 10
    _sg_unlocked = False

    def _find_logo(self):
        app = self.app
        photo = str(getattr(app, "_amgm_photo", "") or "")

        def walk(w):
            for c in w.winfo_children():
                if isinstance(c, tk.Label):
                    try:
                        if (photo and str(c.cget("image")) == photo) \
                                or c.cget("text") == "Amazon MGM Studios":
                            return c
                    except Exception:
                        pass
                r = walk(c)
                if r is not None:
                    return r
            return None
        return walk(app)

    def _bind_unlock(self):
        logo = self._find_logo()
        self._unlock_clicks = []
        if logo is not None:
            logo.bind("<Button-1>", self._logo_click, add="+")
        return logo

    def _logo_click(self, _e=None):
        import time
        now = time.time()
        # ten clicks in a row: a pause of more than 2 s starts over
        if self._unlock_clicks and now - self._unlock_clicks[-1] > 3.0:
            self._unlock_clicks = []
        self._unlock_clicks.append(now)
        if len(self._unlock_clicks) < self.UNLOCK_CLICKS or self._sg_unlocked:
            return
        self._sg_unlocked = True
        self._unlock_clicks = []
        self.say("ShotGrid key unlocked for this session.")
        # Straight to it: the settings window, with the key's row in it.
        if self._setup_win is not None and self._setup_win.winfo_exists():
            self._setup_win.destroy()
        w = self.open_shots_setup()
        try:
            w.lift()
            w.focus_force()
            self._setup_entries["sg_key"].focus_set()
            self._setup_msg.configure(
                text="The Script key can be edited now (until the app is "
                     "closed). Save to keep a change.", fg="#DDAA44")
        except Exception:
            pass

    def open_shots_setup(self):
        """The settings window: shared storage, templates, ShotGrid."""
        import shot_tracker
        app, at = self.app, self.at
        if self._setup_win is not None and self._setup_win.winfo_exists():
            return self._setup_win.lift()
        w = tk.Toplevel(app)
        self._setup_win = w
        w.title("Shots \u2014 where they are, and ShotGrid")
        w.configure(bg=at.S)
        w.geometry("720x640")
        w.transient(app)
        c = tk.Frame(w, bg=at.S)
        c.pack(fill="both", expand=True, padx=16, pady=12)
        cfg = shot_tracker.load_config()
        self._setup_vars, self._setup_entries = {}, {}
        self._setup_imported = {}
        tk.Label(c, text=(
            "Two things to fill in: where your shows are, and \u2014 if you "
            "use it \u2014 your ShotGrid site. Then choose a shot on the Input "
            "node: the app reads that shot's latest publish and writes the "
            "result back into the shot's folder."),
            font=at.FSM, bg=at.S, fg=at.G, anchor="w", justify="left",
            wraplength=680).pack(fill="x")
        basic = tk.Frame(c, bg=at.S)
        basic.pack(fill="x")
        foot = tk.Frame(c, bg=at.S)      # the buttons stay in reach
        foot.pack(fill="x")
        more = tk.Label(c, text="\u25b8 More settings", font=at.FSM, bg=at.S,
                        fg="#C6A455", cursor="hand2", anchor="w")
        more.pack(fill="x", pady=(10, 0))
        adv = tk.Frame(c, bg=at.S)
        self._setup_adv = adv

        def toggle(_e=None, show=None):
            show = (not adv.winfo_manager()) if show is None else show
            if show:
                adv.pack(fill="x", after=more)
                more.configure(text="\u25be More settings")
                w.geometry(f"720x{min(1040, w.winfo_screenheight() - 90)}")
            else:
                adv.pack_forget()
                more.configure(text="\u25b8 More settings")
                w.geometry("720x640")
        more.bind("<Button-1>", toggle)
        self._setup_more = toggle
        for label, key, tip, advanced in self.SETUP_FIELDS:
            c_ = adv if advanced else basic
            if key is None:
                tk.Label(c_, text=label, font=at.FM, bg=at.S, fg=at.W,
                         anchor="w").pack(fill="x", pady=(10, 2))
                continue
            if key in self.LOCKED_FIELDS and not self._sg_unlocked:
                continue          # not shown, not editable, kept as saved
            row = tk.Frame(c_, bg=at.S)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=label, font=at.FSM, bg=at.S, fg=at.G, width=16,
                     anchor="w").pack(side="left")
            v = tk.StringVar(value=str(cfg.get(key) or ""))
            self._setup_vars[key] = v
            ent = tk.Entry(row, textvariable=v, font=at.FSM, bg=at.S2, fg=at.W,
                           insertbackground=at.W, relief="flat",
                           highlightthickness=1, highlightbackground=at.BD,
                           show="\u2022" if key in ("sg_key", "sg_password") else "")
            ent.pack(side="left", fill="x", expand=True)
            self._setup_entries[key] = ent
            if key == "storage":
                def browse(v=v):
                    p = filedialog.askdirectory(
                        title="The folder that HOLDS your shows (not a "
                              "show's own folder)", parent=w)
                    if p:
                        v.set(p)
                        self._setup_checked_quiet()
                app._mkbtn(row, "Browse\u2026", browse
                           ).pack(side="left", padx=(4, 0))
            if tip:
                tk.Label(c_, text=tip, font=at.FSM, bg=at.S, fg="#777777",
                         anchor="w", justify="left", wraplength=540
                         ).pack(fill="x", padx=(136, 0))
        self._setup_publish = tk.BooleanVar(value=bool(cfg.get("sg_publish")))
        tk.Checkbutton(
            adv, text="Publish every result to ShotGrid (a Version and a "
                      "Published File on the shot)",
            variable=self._setup_publish, bg=at.S, fg=at.W, selectcolor="#2A2A14",
            activebackground=at.S, activeforeground=at.W, font=at.FSM,
            highlightthickness=0, bd=0, anchor="w").pack(anchor="w", pady=(8, 2))
        br = tk.Frame(foot, bg=at.S)
        br.pack(fill="x", pady=(8, 0))
        app._mkbtn(br, "Save", self.setup_save, bg="#0D1A0D",
                   fg="#66CC66").pack(side="left", padx=(0, 4))
        app._mkbtn(br, "Test ShotGrid", self.setup_test).pack(
            side="left", padx=(0, 4))
        app._mkbtn(br, "Install Python add-on", self.setup_install_sg
                   ).pack(side="left", padx=(0, 4))
        app._mkbtn(br, "Close", w.destroy).pack(side="left")
        br2 = tk.Frame(foot, bg=at.S)
        br2.pack(fill="x", pady=(6, 0))
        app._mkbtn(br2, "Import\u2026", self.setup_import).pack(
            side="left", padx=(0, 4))
        app._mkbtn(br2, "Export\u2026", self.setup_export).pack(
            side="left", padx=(0, 4))
        app._mkbtn(br2, "Save for the show",
                   self.setup_export_show).pack(side="left")
        self._setup_show = tk.Label(foot, text="", font=at.FSM, bg=at.S, fg=at.G,
                                    anchor="w", justify="left", wraplength=680)
        self._setup_show.pack(fill="x", pady=(8, 0))
        self._setup_msg = tk.Label(foot, text="", font=at.FSM, bg=at.S, fg=at.G,
                                   anchor="w", justify="left", wraplength=680)
        self._setup_msg.pack(fill="x", pady=(4, 0))
        self._setup_show_refresh()
        # What is saved may already be wrong (an earlier version let a
        # bad path through): say so at once, with the correction filled in.
        self._setup_checked_quiet()
        return w

    # ── shared settings: the show's file, import, export ─────────────
    def _setup_show_refresh(self):
        import shot_tracker
        try:
            cfg = self.setup_values()
            p = shot_tracker.show_settings_file(cfg)
            if not p:
                text, fg = ("Show settings: set the Storage folder and the "
                            "Default project to share settings per show."), self.at.G
            elif os.path.isfile(p):
                text, fg = (f"Show settings in use: {p}"), "#66CC66"
            else:
                text, fg = (f"Show settings: none yet at {p}"), self.at.G
            self._setup_show.configure(text=text, fg=fg)
        except Exception:
            pass

    def setup_import(self, path=None):
        """Fill the window from a settings file (not saved until Save)."""
        import shot_tracker
        from tkinter import filedialog
        cfg = self.setup_values()
        show = shot_tracker.show_settings_file(cfg)
        path = path or filedialog.askopenfilename(
            title="Import Studio Toolbox settings", parent=self._setup_win,
            initialdir=os.path.dirname(show) if show and os.path.isdir(
                os.path.dirname(show)) else None,
            filetypes=[("Settings", "*.json"), ("All files", "*")])
        if not path:
            return
        try:
            d = shot_tracker.read_settings(path)
        except Exception as ex:
            return self._setup_msg.configure(
                text=f"Could not read {os.path.basename(path)}: {ex}",
                fg="#FF6666")
        n = 0
        for k, v in d.items():
            if k == "sg_publish":
                self._setup_publish.set(bool(v))
                n += 1
            elif k in self._setup_vars:
                self._setup_vars[k].set(str(v or ""))
                n += 1
            elif k in self.LOCKED_FIELDS and v:
                self._setup_imported[k] = v       # kept out of sight
                n += 1
        self._setup_msg.configure(
            text=f"Imported {n} setting(s) from {path} \u2014 Save to keep them.",
            fg="#DDAA44")
        self._setup_show_refresh()

    def setup_export(self, path=None):
        """The settings as shown, as a file to hand to someone else."""
        import shot_tracker
        from tkinter import filedialog
        cfg = self.setup_values()
        path = path or filedialog.asksaveasfilename(
            title="Export Studio Toolbox settings", parent=self._setup_win,
            defaultextension=".json", initialfile=shot_tracker.SHOW_FILE,
            filetypes=[("Settings", "*.json")])
        if not path:
            return
        try:
            # The ShotGrid key goes into the file (it is what lets the
            # next artist's app connect without anyone typing it); it
            # stays out of sight in this window all the same.
            shot_tracker.export_settings(cfg, path, secrets=True)
        except Exception as ex:
            return self._setup_msg.configure(text=f"Could not export: {ex}",
                                             fg="#FF6666")
        self._setup_msg.configure(
            text=f"Exported to {path}"
                 + (" \u2014 with the ShotGrid key." if cfg.get("sg_key")
                    else " \u2014 no ShotGrid key is set, so none is in it."),
            fg="#66CC66")
        self._setup_show_refresh()
        return path

    def setup_export_show(self):
        """Write the show's shared file, where every artist's app reads
        it by default."""
        import shot_tracker
        p = shot_tracker.show_settings_file(self.setup_values())
        if not p:
            return self._setup_msg.configure(
                text="Set the Storage folder and the Default project first: "
                     "they say where the show's Settings folder is.",
                fg="#FF6666")
        return self.setup_export(p)

    def setup_values(self):
        import shot_tracker
        cfg = shot_tracker.load_config()
        cfg.update(self._setup_imported)
        for k, v in self._setup_vars.items():
            cfg[k] = v.get().strip()
        cfg["sg_publish"] = bool(self._setup_publish.get())
        for k in ("output_template", "work_template"):
            cfg[k] = cfg[k] or shot_tracker.DEFAULTS[k]
        return cfg

    def _setup_checked(self):
        """The window's values, checked: (cfg, ok). What can be put
        right by itself is put right in the fields and said; what is
        wrong is said in red on its field and nothing is to be saved."""
        import shot_tracker
        at = self.at
        cfg, errors, notes = shot_tracker.validate_settings(self.setup_values())
        for key, ent in self._setup_entries.items():
            try:
                ent.configure(highlightbackground="#FF4444" if key in errors
                              else at.BD,
                              highlightcolor="#FF4444" if key in errors
                              else at.BD)
            except Exception:
                pass
        for key in ("storage", "sg_project", "sg_url"):
            v = self._setup_vars.get(key)
            if v is not None and key not in errors \
                    and v.get().strip() != str(cfg.get(key) or ""):
                v.set(cfg.get(key) or "")
        if errors:
            if any(k in errors for k in ("output_template", "work_template",
                                         "plate_template", "show_settings")):
                self._setup_more(show=True)      # the field is under More
            self._setup_msg.configure(
                text="\u2716 Not saved.  " + "  ".join(errors.values()),
                fg="#FF6666")
            first = next(iter(errors))
            try:
                self._setup_entries[first].focus_set()
            except Exception:
                pass
            return cfg, False, notes
        return cfg, True, notes

    def _setup_checked_quiet(self):
        """After Browse, or on opening: correct what can be corrected
        and say so; say what is wrong. Nothing is saved."""
        _cfg, ok, notes = self._setup_checked()
        if ok and notes:
            self._setup_msg.configure(
                text="  ".join(notes) + "  Press Save to keep it.",
                fg="#DDAA44")

    def setup_save(self):
        import shot_tracker
        cfg, ok, notes = self._setup_checked()
        if not ok:
            return False
        p = shot_tracker.save_config(cfg)
        self._setup_msg.configure(
            text=("  ".join(notes) + "  " if notes else "") + f"Saved to {p}",
            fg="#DDAA44" if notes else "#66CC66")
        try:
            self._ctx_fill(then=lambda: self._ctx_apply(read=False))
        except Exception:
            pass
        self._setup_summary_refresh()
        self.redraw()

    def setup_test(self):
        """Test the shots setup, ShotGrid included, step by step: each
        line says what was checked and, when it is wrong, what to do."""
        import shot_tracker
        cfg, ok, _notes = self._setup_checked()
        if ok:
            shot_tracker.save_config(cfg)     # only what passed the checks
        else:
            return                            # the red message says what
        self._setup_msg.configure(text="Testing\u2026", fg=self.at.G)

        def done(steps, err):
            if err:
                steps = [(False, f"The test itself failed: {err}")]
            bad = [t for st, t in steps if st is False]
            self._setup_msg.configure(
                text=("\u2716 " + bad[0]) if bad else "\u2713 Everything checked is fine.",
                fg="#FF6666" if bad else "#66CC66")
            self._show_test(steps)
            try:
                self._ctx_fill(then=lambda: self._ctx_apply(read=False))
            except Exception:
                pass
        self._bg(lambda: shot_tracker.diagnose(cfg), done)

    def _show_test(self, steps):
        at = self.at
        old = getattr(self, "_test_win", None)
        if old is not None and old.winfo_exists():
            old.destroy()
        w = tk.Toplevel(self.app)
        w.title("Shots & ShotGrid \u2014 test")
        w.configure(bg=at.BG)
        w.geometry("760x420")
        self._test_win = w
        txt = tk.Text(w, bg=at.S, fg=at.W, font=at.FSM, relief="flat",
                      wrap="word", padx=14, pady=12, highlightthickness=0)
        txt.pack(fill="both", expand=True, padx=10, pady=(10, 4))
        txt.tag_configure("ok", foreground="#66CC66")
        txt.tag_configure("bad", foreground="#FF6666")
        txt.tag_configure("note", foreground="#DDAA44")
        for state, text in steps:
            mark, tag = {True: ("\u2713", "ok"), False: ("\u2716", "bad"),
                         None: ("\u2022", "note")}[state]
            txt.insert("end", mark + "  ", tag)
            txt.insert("end", text + "\n\n", tag if state is False else ())
        txt.configure(state="disabled")
        self.app._mkbtn(w, "Close", w.destroy).pack(pady=(0, 10))
        try:
            w.lift()
        except Exception:
            pass
        return w

    def setup_install_sg(self):
        import sys
        import threading
        app = self.app
        self._setup_msg.configure(text="Installing shotgun-api3…",
                                  fg=self.at.G)

        def go():
            code = app.runcmd([sys.executable, "-m", "pip", "install",
                               "--upgrade", "shotgun-api3"], app.setup_log)
            app.after(0, lambda: self._setup_msg.configure(
                text="ShotGrid library installed ✓" if code == 0
                else "pip install failed — see the Setup log",
                fg="#66CC66" if code == 0 else "#FF6666"))
        threading.Thread(target=go, daemon=True).start()

    # ── choosing the shot ────────────────────────────────────────────
    def tracker_ready(self):
        import shot_tracker
        cfg = self.cfg()
        return bool(cfg.get("storage")) or shot_tracker.uses_shotgrid(cfg)

    def pick_shot(self, multi=False, on_pick=None, title=None, button=None,
                  scope=None):
        """The shot picker: project, shots (filter as you type), task,
        and what the latest publish is. Single: sets the Input. Multi:
        hands the chosen shots to `on_pick`. `scope` (a context): only
        the shots of that sequence -- of that beat, if it names one --
        are listed, and all of them start selected."""
        import shot_tracker
        if not self.tracker_ready():
            self.say("Set the shared storage folder (and ShotGrid, if you "
                     "use it) first.", err=True)
            return self.open_shots_setup()
        at, cfg = self.at, self.cfg()
        be = shot_tracker.backend(cfg)
        w = tk.Toplevel(self.app)
        w.title(title or ("Run on shots" if multi else "Choose shot"))
        w.configure(bg=at.BG)
        w.geometry("560x560")
        w.transient(self.app)
        state = {"shots": [], "shown": []}
        tk.Label(w, text=f"Source: {be.name}", font=at.FSM, bg=at.BG,
                 fg=at.G, anchor="w").pack(fill="x", padx=14, pady=(12, 4))
        row = tk.Frame(w, bg=at.BG)
        row.pack(fill="x", padx=14)
        tk.Label(row, text="Project", font=at.FSM, bg=at.BG, fg=at.G,
                 width=8, anchor="w").pack(side="left")
        proj = tk.StringVar(value=(scope or {}).get("project") or
                            cfg.get("sg_project") or
                            (self.shot() or {}).get("project", ""))
        from tkinter import ttk
        pcb = ttk.Combobox(row, textvariable=proj, values=[], font=at.FSM,
                           width=34)
        pcb.pack(side="left")
        row = tk.Frame(w, bg=at.BG)
        row.pack(fill="x", padx=14, pady=(6, 0))
        tk.Label(row, text="Filter", font=at.FSM, bg=at.BG, fg=at.G,
                 width=8, anchor="w").pack(side="left")
        flt = tk.StringVar()
        tk.Entry(row, textvariable=flt, font=at.FSM, bg=at.S2, fg=at.W,
                 insertbackground=at.W, relief="flat", highlightthickness=1,
                 highlightbackground=at.BD).pack(side="left", fill="x",
                                                expand=True)
        lb = tk.Listbox(w, height=12, bg=at.S2, fg=at.W, font=at.FM, bd=0,
                        highlightthickness=1, highlightbackground=at.BD,
                        selectbackground="#333333", selectforeground=at.W,
                        activestyle="none", exportselection=False,
                        selectmode="extended" if multi else "browse")
        lb.pack(fill="both", expand=True, padx=14, pady=6)
        row = tk.Frame(w, bg=at.BG)
        row.pack(fill="x", padx=14)
        tk.Label(row, text="Input Source", font=at.FSM, bg=at.BG, fg=at.G,
                 width=12, anchor="w").pack(side="left")
        task = tk.StringVar(value=(self.shot() or {}).get("task", "")
                            or cfg.get("task") or "")
        tcb = ttk.Combobox(row, textvariable=task, values=[], font=at.FSM,
                           width=34)                # a task can be typed too
        tcb.pack(side="left")
        info = tk.Label(w, text="", font=at.FSM, bg=at.BG, fg=at.G,
                        anchor="w", justify="left", wraplength=520)
        info.pack(fill="x", padx=14, pady=(8, 4))
        br = tk.Frame(w, bg=at.BG)
        br.pack(fill="x", padx=14, pady=(4, 12))

        def say(text, err=False):
            info.configure(text=text, fg="#FF6666" if err else at.G)

        def chosen():
            return [dict(state["shown"][i]) for i in lb.curselection()]

        def show_shots(*_):
            f = flt.get().strip().lower()
            state["shown"] = [s for s in state["shots"]
                              if f in "/".join(
                                  [s["sequence"], s.get("beat") or "",
                                   s["shot"]]).lower()]
            lb.delete(0, "end")
            for s in state["shown"]:
                lb.insert("end", " / ".join(
                    p for p in (s["sequence"], s.get("beat"), s["shot"]) if p))

        def load_shots(*_):
            name = proj.get().strip()
            if not name:
                return
            say("Loading shots…")

            def done(rows, err):
                if not w.winfo_exists():
                    return
                if err:
                    return say(str(err), err=True)
                sc = scope if scope and scope.get("sequence") \
                    and scope.get("project") == name else None
                if sc:
                    # Only what the drop-downs at the top cover.
                    rows = [r for r in rows
                            if r["sequence"] == sc["sequence"]
                            and (not sc.get("beat")
                                 or r.get("beat") == sc["beat"])]
                state["shots"] = rows
                show_shots()
                if sc:
                    lb.selection_set(0, "end")           # all of them
                    where = shot_tracker.context_name(sc)
                    return say(f"The {len(rows)} shot(s) of {where}, all "
                               "selected. Click to change the selection "
                               "(Cmd-click adds or removes one)."
                               if rows else f"There are no shots in {where}.",
                               err=not rows)
                say(f"{len(rows)} shot(s) in {name}.")
            self._bg(lambda: be.shots(name), done)

        def load_tasks(*_):
            sel = chosen()
            if not sel:
                return
            ctx = sel[0]

            def done(rows, err):
                if not w.winfo_exists() or err:
                    return say(str(err), err=True) if err else None
                names = [r["name"] for r in rows if r.get("name")]
                tcb.configure(values=names)
                if names and task.get() not in names:
                    task.set(names[0])
                preview()
            self._bg(lambda: be.tasks(ctx), done)

        def preview(*_):
            sel = chosen()
            if len(sel) != 1:
                return say(f"{len(sel)} shots selected.") if sel else None
            ctx = dict(sel[0], task=task.get().strip())
            say("Looking up the latest publish…")

            def done(pub, err):
                if not w.winfo_exists():
                    return
                if err:
                    return say(str(err), err=True)
                if not pub:
                    return say(f"Nothing is published for "
                               f"{shot_tracker.shot_label(ctx)}.", err=True)
                ok = os.path.exists(pub["path"])
                v = f"v{int(pub['version']):03d}  " if pub.get("version") else ""
                nm = pub.get("name") or ""
                if nm.lower() == v.strip().lower():
                    nm = ""
                say(f"Latest publish: {v}{nm}\n{pub['path']}"
                    + ("" if ok else "\nNOT FOUND on this machine — "
                       "check the mount or the path mapping in Setup."),
                    err=not ok)
            self._bg(lambda: be.latest_publish(ctx), done)

        def accept():
            sel = chosen()
            if not sel:
                return say("Select a shot.", err=True)
            for s in sel:
                s["task"] = task.get().strip()
            w.destroy()
            if on_pick is not None:
                return on_pick(sel)
            self.set_shot(sel[0])

        def manual():
            w.destroy()
            self._manual_input_menu()

        self.app._mkbtn(br, button or ("Run on these shots" if multi
                                       else "Load shot"),
                        accept, bg="#0D1A0D", fg="#66CC66").pack(side="left",
                                                                 padx=(0, 4))
        if on_pick is None:
            self.app._mkbtn(br, "By hand\u2026", manual).pack(
                side="left", padx=(0, 4))
        self.app._mkbtn(br, "Cancel", w.destroy).pack(side="left")
        pcb.bind("<<ComboboxSelected>>", load_shots)
        pcb.bind("<Return>", load_shots)
        flt.trace_add("write", show_shots)
        lb.bind("<<ListboxSelect>>", load_tasks)
        tcb.bind("<<ComboboxSelected>>", preview)
        tcb.bind("<Return>", preview)

        def got_projects(rows, err):
            if not w.winfo_exists():
                return
            if err:
                return say(str(err), err=True)
            names = [r["name"] for r in rows]
            pcb.configure(values=names)
            if not proj.get() and names:
                proj.set(names[0])
            load_shots()
        say("Connecting…")
        self._bg(be.projects, got_projects)
        return w

    def set_shot(self, ctx, quiet=False):
        """Point the Input at a shot: read its latest publish."""
        import shot_tracker
        self.say(f"Loading {shot_tracker.shot_label(ctx)}…")
        cfg = self.cfg()

        def done(res, err):
            if err:
                return self.say(str(err), err=True)
            path, pub = res
            inp = the(self.script, "input")
            inp["shot"] = dict(ctx)
            inp.pop("manual", None)
            inp["publish"] = {"name": pub.get("name"),
                              "version": pub.get("version"),
                              "id": pub.get("id"),
                              "entity": pub.get("entity")}
            self.set_input(path, keep_shot=True)
            self._work_sig = {}
            self._ctx_sync()                 # (a shot becomes the preview shot)
            self.say(f"Input: {shot_tracker.shot_label(ctx)} \u2014 "
                     f"{os.path.basename(path)}. The Output goes to this "
                     "shot's folder.")
        self._bg(lambda: shot_tracker.resolve_input(cfg, ctx), done)

    def _manual_input_menu(self):
        """Choose a movie or a folder by hand. The shot (if one is set)
        stays as the context for the Output and the work files."""
        m = tk.Menu(self.app, tearoff=0)
        m.add_command(label="Movie file…",
                      command=lambda: self.choose_input(movie=True))
        m.add_command(label="Frame folder…",
                      command=lambda: self.choose_input(movie=False))
        try:
            m.tk_popup(self.app.winfo_pointerx(), self.app.winfo_pointery())
        finally:
            m.grab_release()

    # ── the same script over many shots ──────────────────────────────
    def run_on_shots(self):
        if self.app._pipeline_state is not None:
            return self.say("Wait for the run to finish.", err=True)
        if self.shot_mode:
            return self.say("Shot Mode is on: this is one shot's work. Turn "
                            "it off to run the script on many shots.",
                            err=True)
        if not self._offer_work_save():
            return
        self.stash()
        # The list opens on what the Sequence / Beat drop-downs cover,
        # all of it selected.
        self.pick_shot(multi=True, on_pick=self._run_shots,
                       scope=self.shot())

    def _run_shots(self, shots):
        """One shot after another; a shot that fails is noted and the
        next one starts. The summary goes to the log."""
        import shot_tracker
        queue, results = list(shots), []
        self._shots_queue = queue
        pub = {}                     # shot label -> its ShotGrid line
        self.log_lines = [f"Running on {len(queue)} shot(s)"]
        # many shots: it will take a while, and the notice says so
        self.patience(always=True, many=len(queue) > 1)
        # The log is on screen while it runs: the Input is opened (its
        # viewer shows the shot being worked on, the log is under it).
        try:
            self.select(the(self.script, "input")["id"])
            self._block_log_add(self.log_lines[0])
        except Exception:
            pass

        # The progress bar under the timeline shows the whole job: every
        # module's own progress is folded into "shot 2 of 5".
        app = self.app
        total = max(1, len(queue))
        plain = type(app).progress.__get__(app)
        now = {"ctx": None}

        def overall(value=None, label=""):
            try:
                i = len(results)
                steps = max(1, len(self.script["nodes"]))
                k = sum(1 for v in self.status.values()
                        if v in ("done", "skipped", "cached"))
                inner = float(value) if isinstance(value, (int, float)) \
                    and 0.0 <= value <= 1.0 else 0.0
                frac = (i + min(1.0, (k + inner) / steps)) / total
                name = (now["ctx"] or {}).get("shot") or ""
                plain(min(1.0, frac),
                      f"Shot {min(i + 1, total)}/{total}"
                      + (f"  \u00b7  {name}" if name else "")
                      + (f"  \u00b7  {label}" if label else ""))
            except Exception:
                pass
        app.progress = overall

        def follow(ctx):
            """The preview is the shot being run -- and so, at the end,
            the last one."""
            if self.shot_mode or not ctx.get("shot"):
                return
            try:
                st = self.app._pipeline_state or {}
                inp = the(self.script, "input")
                inp["preview"] = ctx["shot"]
                if st.get("override") and os.path.exists(str(st["override"])):
                    inp["path"] = st["override"]
                if getattr(self, "_ctx_vars", None):
                    self._ctx_vars["shot"].set(ctx["shot"])
                self._loaded_preview.clear()
                self.redraw()
                self._block_refresh()
            except Exception:
                pass

        def next_shot():
            if not queue:
                good = sum(1 for _s, ok, _o in results if ok)
                self.log_lines.append(f"Finished: {good} of {len(results)} "
                                      "shot(s) succeeded.")
                for s, ok, out in results:
                    self.log_lines.append(
                        ("  ✓ " if ok else "  ✖ ")
                        + shot_tracker.shot_label(s) + (f"  → {out}" if out else ""))
                    if pub.get(shot_tracker.shot_label(s)):
                        self.log_lines.append(
                            "      " + pub[shot_tracker.shot_label(s)])
                try:
                    del app.progress              # the modules' own again
                except Exception:
                    pass
                app.progress(1.0, f"Run on shots done \u2014 {good} of "
                                  f"{len(results)} shot(s)")
                done_pub = sum(1 for v in pub.values() if v.startswith("\u2713"))
                if pub:
                    self.log_lines.append(
                        f"Published to ShotGrid: {done_pub} of {good} "
                        "rendered shot(s).")
                nlines = 1 + len(results) + len(pub) + bool(pub)
                for line in self.log_lines[-nlines:]:
                    self._block_log_add(line)

                self.say(f"Finished: {good} of {len(results)} shot(s) "
                         "succeeded. Log has the list.", err=good < len(results))
                # One pop-up at the end: every shot, the version it
                # was written as, and whether ShotGrid has it.
                rows = []
                for sh, ok, out in results:
                    name = sh.get("shot") or shot_tracker.context_name(sh)
                    line = pub.get(shot_tracker.shot_label(sh), "")
                    if not ok or not out:
                        rows.append(f"\u2716  {name}   failed \u2014 see the Log")
                        continue
                    try:
                        ver = f"v{int(shot_tracker.output_version(out)):03d}"
                    except Exception:
                        ver = os.path.basename(str(out).rstrip(os.sep))
                    if line.startswith("\u2713"):
                        state = "published to ShotGrid"
                    elif line:
                        state = "rendered, NOT published to ShotGrid"
                    else:
                        state = "written to storage"
                    mark = "\u2713" if (not line or line.startswith("\u2713")) \
                        else "\u2716"
                    rows.append(f"{mark}  {name}   {ver}   {state}")
                why = next((v for v in pub.values()
                            if not v.startswith("\u2713")), "")
                task = self.cfg().get("out_task") or ""
                bad = good < len(results) or (pub and done_pub < good)
                self.confirm(
                    "Run on shots \u2014 finished",
                    f"{good} of {len(results)} shot(s) rendered"
                    + (f", {done_pub} published to ShotGrid" if pub else "")
                    + (f" under {task}" if task else "") + ".\n\n"
                    + "\n".join(rows[:40])
                    + (f"\n\u2026 and {len(rows) - 40} more (see the Log)"
                       if len(rows) > 40 else "")
                    + (("\n\n" + why.lstrip("\u2716 ")) if why else ""),
                    err=bool(bad))
                return self.show_log() if good < len(results) else None
            ctx = queue.pop(0)
            self.status.clear()
            self.redraw()
            now["ctx"] = ctx
            overall(0.0, "starting")

            def on_log(msg):
                self.log_lines.append(msg)
                self._block_log_add(msg)
                if "published to ShotGrid" in msg:
                    pub[shot_tracker.shot_label(ctx)] = msg.strip()
                self.say(f"[{len(results) + 1}/{len(results) + len(queue) + 1}] "
                         + msg.strip().splitlines()[-1][:160],
                         err=msg.startswith("✖"))

            def on_node(nid, status):
                self.status[nid] = status
                self.redraw()
                n_ = node(self.script, nid)
                overall(0.0, (_LABEL[n_["type"]] if n_ else "") + " "
                        + str(status))

            def on_done(ok, outputs):
                out = outputs.get(the(self.script, "output")["id"])
                results.append((ctx, ok, out))
                self.app.after(100, next_shot)
            try:
                run_script(self.app, self.script, shot=ctx, on_log=on_log,
                           on_done=on_done, on_node=on_node)
                follow(ctx)
            except Exception as ex:
                self.log_lines.append(f"✖ {shot_tracker.shot_label(ctx)}: {ex}")
                self._block_log_add(self.log_lines[-1])
                results.append((ctx, False, None))
                self.app.after(100, next_shot)
        next_shot()

    # ── hand work belongs to a shot ──────────────────────────────────
    def _hand_work(self, n):
        """(what, payload, signature) for the open node's hand work as
        its tab holds it now, or None when there is none."""
        app = self.app
        t = n["type"]
        if t == "fixframes":
            if not self._ff_edited:
                return None
            faults = [dict(f) for f in app.ff_faults]
            sig = tuple((f["kind"], f["first"], f["last"], f.get("on", True))
                        for f in faults)
            return ("edited Fix Missing Frames markers", faults, sig)
        if t == "smudge":
            edits = dict(getattr(app, "sm_edits", {}) or {})
            if getattr(app, "sm_img", None) is not None:
                edits[app.sm_idx] = (app.sm_img, app.sm_mask)
            edits = {i: e for i, e in edits.items() if e[0] is not None}
            if not edits:
                return None
            return (f"paint on {len(edits)} frame(s)", edits,
                    paint_signature(edits))
        if t == "samshot":
            try:
                app._sam_sync_active_obj()
                cur = app.sam_objects[app.sam_active_obj]
                cur["text_prompt"] = app.sam_text_var.get()
                cur["frame_link"] = app.sam_track_var.get()
            except Exception:
                pass
            objs = getattr(app, "sam_objects", None) or []
            # A text prompt alone is the node's setting (it works on any
            # shot); clicks and boxes are this shot's.
            if not any(o.get("points") or o.get("bbox") for o in objs):
                return None
            try:
                frame = max(0, app.sam_frame_cb.current())
            except Exception:
                frame = 0
            payload = {"objects": sam_objects_clean(objs),
                       "active": getattr(app, "sam_active_obj", 0),
                       "frame": frame}
            n_obj = sum(1 for o in objs if o.get("points") or o.get("bbox"))
            return (f"SAM 3 prompts for {n_obj} object(s)", payload,
                    sam_signature(objs, payload["active"], frame))
        return None

    def _offer_work_save(self):
        """Before leaving a node, saving or running: if the open node
        has hand work that is not saved under a shot yet, ask where it
        belongs. Returns False only when the artist cancels."""
        n = node(self.script, self.sel) if self.sel else None
        if n is None or n["type"] not in SHOT_SPECIFIC or not self.shot_mode:
            return True
        work = self._hand_work(n)
        if work is None or self._work_sig.get(n["id"]) == work[2]:
            return True
        what, payload, sig = work
        # Shot Mode: the shot is known -- the work goes to it, no question.
        answer = "save" if self.shot_mode else self._ask_work_save(n, what)
        if answer == "cancel":
            return False
        if answer == "discard":
            self._work_sig[n["id"]] = sig
            return True
        ctx = answer if isinstance(answer, dict) else self.shot()
        self.save_work(n, payload, ctx)
        self._work_sig[n["id"]] = sig
        return True

    def _ask_work_save(self, n, what):
        """The dialog. Returns "save" (under the Input's shot), a shot
        context (another shot), "discard" or "cancel"."""
        import shot_tracker
        at = self.at
        ctx = self.shot()
        w = tk.Toplevel(self.app)
        w.title("Shot-specific work")
        w.configure(bg=at.BG)
        w.transient(self.app)
        w.grab_set()
        out = {"v": "cancel"}
        where = shot_tracker.shot_label(ctx) if ctx else None
        tk.Label(w, text=f"{_LABEL[n['type']]}: {what}", font=at.FM, bg=at.BG,
                 fg=at.W, anchor="w").pack(fill="x", padx=18, pady=(16, 4))
        tk.Label(w, text=(
            "This was done by hand for one shot, so it is not kept in the "
            "script — the script stays the same for every shot. Save "
            "it as that shot's work file and it is used whenever the "
            "script runs on that shot."
            + (f"\n\nShot: {where}" if where else
               "\n\nNo shot is chosen for the Input: the work file would be "
               "saved beside the input files.")),
            font=at.FSM, bg=at.BG, fg=at.G, justify="left", anchor="w",
            wraplength=440).pack(fill="x", padx=18, pady=(0, 12))
        br = tk.Frame(w, bg=at.BG)
        br.pack(fill="x", padx=18, pady=(0, 16))

        def close(v):
            out["v"] = v
            w.destroy()

        def other():
            # Stop what was being done; the picker saves under the shot
            # chosen there, after which the artist carries on.
            w.destroy()

            def picked(sel):
                work = self._hand_work(n)
                if work and self.save_work(n, work[1], sel[0]):
                    self._work_sig[n["id"]] = work[2]
            self.pick_shot(title="Save the work under which shot?",
                           button="Save under this shot", on_pick=picked)
        self.app._mkbtn(br, f"Save under {shot_tracker.context_name(ctx)}"
                        if ctx else "Save beside the input",
                        lambda: close("save"), bg="#0D1A0D",
                        fg="#66CC66").pack(side="left", padx=(0, 4))
        if self.tracker_ready():
            self.app._mkbtn(br, "Another shot…", other).pack(
                side="left", padx=(0, 4))
        self.app._mkbtn(br, "Don't save", lambda: close("discard")).pack(
            side="left", padx=(0, 4))
        self.app._mkbtn(br, "Cancel", lambda: close("cancel")).pack(side="left")
        self.app.wait_window(w)
        return out["v"]

    def work_folder(self, n, ctx=None):
        import shot_tracker
        inp = the(self.script, "input")
        return shot_tracker.work_file(self.cfg(), ctx or self.shot() or {},
                                      n["id"], SHOT_SPECIFIC[n["type"]],
                                      fallback=inp.get("path"))

    def save_work(self, n, payload, ctx=None):
        """Write a node's hand work as the shot's work file."""
        folder = self.work_folder(n, ctx)
        if not folder:
            return self.say("Choose a shot or an input first — there is "
                            "nowhere to save this work.", err=True)
        try:
            if n["type"] == "fixframes":
                save_ff_work(folder, payload, len(getattr(self.app, "ff_names", []) or []))
            elif n["type"] == "samshot":
                save_sam_work(folder, payload["objects"], payload["active"],
                              payload["frame"],
                              len(getattr(self.app, "sam_frames", []) or []))
            else:
                save_paint_work(folder, payload,
                                len(getattr(self.app, "sm_frames", []) or []))
        except Exception as ex:
            return self.say(f"Could not save the work file: {ex}", err=True)
        self.say(f"Saved this shot's work → {folder}")
        return folder

    def _load_work(self, n):
        """Opening a hand-work node on a shot that has a work file:
        show the saved work in the tab, to carry on from."""
        app = self.app
        if not self.shot_mode:
            return
        folder = self.work_folder(n)
        if not has_work(folder):
            if n["type"] == "samshot" and getattr(app, "sam_objects", None):
                # Another shot's clicks must not ride along onto this one.
                for o in app.sam_objects:
                    o["points"], o["bbox"] = [], None
                try:
                    app._sam_redraw()
                except Exception:
                    pass
            return
        try:
            if n["type"] == "fixframes" and getattr(app, "ff_input", None):
                faults = load_ff_work(folder)
                if faults is not None:
                    app.ff_faults = faults
                    app._ff_list_refresh()
                    app._ff_redraw()
                    self._ff_edited = True
                    self._work_sig[n["id"]] = tuple(
                        (f["kind"], f["first"], f["last"]) for f in faults)
            elif n["type"] == "smudge" and getattr(app, "sm_frames", None):
                edits = load_paint_work(folder) or {}
                app.sm_edits = {i: e for i, e in edits.items()
                                if i < len(app.sm_frames)}
                self._work_sig[n["id"]] = paint_signature(app.sm_edits)
                try:
                    app.sm_frame_cb.refresh()
                    app._smudge_show_frame(getattr(app, "sm_idx", 0))
                except Exception:
                    pass
            elif n["type"] == "samshot" and getattr(app, "sam_frames", None):
                work = load_sam_work(folder)
                if work:
                    apply_sam_work(app, work, show=True)
                    self._work_sig[n["id"]] = sam_signature(
                        work["objects"], work["active"], work["frame"])
            self.say(f"{_LABEL[n['type']]} \u2014 this shot's saved work is "
                     "loaded. Changes are saved back when you leave the node.")
        except Exception as ex:
            self.say(f"Could not load this shot's work file: {ex}", err=True)


def at_w(ui):
    return ui.at.W


def install(app):
    """Called by App._node_graph_install: put the strip where the tab
    bar was. The Batch tab stays built (its engine is what runs the
    nodes) but nothing points at it any more."""
    ui = NodeGraphUI(app)
    # The progress bar's "Cancel fal render": the run stops too (and
    # Run on shots does not go on to the next shot).
    app.__dict__.setdefault("_fal_cancel_hooks", []).append(ui._fal_cancelled)
    try:
        setup_models_card(app)
    except Exception:
        pass
    try:
        setup_ofx_card(app)
    except Exception:
        pass
    return ui


def ofx_install_dialog(app, ui=None, folder=False):
    """Setup -> Install OpenFX plugin...: choose a plugin, have the host
    read it, list it. Says in a pop-up (and the Setup log) what was
    added, or why it could not be."""
    import threading
    from tkinter import filedialog
    import ofx_node
    start = next((d for d in ofx_node.system_dirs() if os.path.isdir(d)),
                 os.path.expanduser("~"))
    if folder:
        path = filedialog.askdirectory(
            parent=app, initialdir=start,
            title="A .ofx.bundle, or a folder of them")
    else:
        path = filedialog.askopenfilename(
            parent=app, initialdir=start,
            title="OpenFX plugin (.ofx.bundle, or the .ofx inside it)",
            filetypes=[("OpenFX plugin", "*.bundle *.ofx"),
                       ("All files", "*")])
    if not path:
        return
    paths = [path]
    if os.path.isdir(path) and not path.rstrip("/\\").lower().endswith(".bundle"):
        inside = sorted(os.path.join(path, f) for f in os.listdir(path)
                        if f.lower().endswith(".ofx.bundle"))
        paths = inside or [path]
    box = {"added": [], "errors": []}

    def log(text, tag="hi"):
        try:
            app.after(0, lambda: app.log(app.setup_log, text, tag))
        except Exception:
            pass

    def work():
        for p in paths:
            log(f"OpenFX: reading {os.path.basename(p)}\u2026")
            try:
                box["added"] += ofx_node.install(p, log=log)
            except Exception as ex:
                box["errors"].append(f"{os.path.basename(p)}: {ex}")
                log(f"\u2716 {os.path.basename(p)}: {ex}", "err")
        box["done"] = True

    def poll():
        if not box.get("done"):
            return app.after(200, poll)
        ok = [p for p in box["added"] if not p.get("problems")]
        bad = [p for p in box["added"] if p.get("problems")]
        text = ""
        if ok:
            text += "Added to + Node \u2192 OpenFX:\n\n" + "\n".join(
                "  " + (p.get("label") or p["id"]) for p in ok)
        if bad:
            text += "\n\nListed, but cannot run in this host:\n\n" + "\n".join(
                f"  {p.get('label') or p['id']} \u2014 "
                + "; ".join(p["problems"]) for p in bad)
        if box["errors"]:
            text += "\n\nCould not be read:\n\n" + "\n".join(
                "  " + e for e in box["errors"])
        try:
            (messagebox.showinfo if ok else messagebox.showwarning)(
                "OpenFX plugin", text.strip() or "Nothing was added.",
                parent=app)
        except Exception:
            pass
        fresh = app.__dict__.get("_ofx_setup_refresh")
        if fresh:
            fresh()
        if ui is not None and ui.sel:
            n = node(ui.script, ui.sel)
            if n is not None and n["type"] == "ofx":
                ui._block_panel(n)
    threading.Thread(target=work, daemon=True).start()
    app.after(200, poll)


def setup_ofx_card(app):
    """Setup & Install: the OpenFX plugins that are installed, with
    Install... and Remove."""
    import sys
    import ofx_node
    at_ = sys.modules[type(app).__module__]
    comp = getattr(app, "_setup_comp_frame", None)
    if comp is None:
        return
    # (comp is the inside of the Components card: one up is the card,
    # two up the page the cards are stacked on)
    card = app._card(comp.master.master, "OpenFX plugins")
    try:
        card.master.pack_configure(after=comp.master)
    except Exception:
        pass
    tk.Label(card, text="Third-party OpenFX effects as nodes (+ Node \u2192 "
                        "OpenFX). CPU plugins that take 32-bit float "
                        "pictures; no GPU rendering or on-screen handles. "
                        "Many commercial plugins are licensed for specific "
                        "hosts and will refuse to load here.",
             font=at_.FSM, bg=at_.S, fg=at_.G, justify="left", anchor="w",
             wraplength=330).pack(anchor="w", pady=(0, 4))
    row = tk.Frame(card, bg=at_.S)
    row.pack(fill="x", pady=(0, 4))
    app._mkbtn(row, "Install plugin\u2026",
               lambda: ofx_install_dialog(app, getattr(app, "node_graph",
                                                       None))).pack(side="left")
    app._mkbtn(row, "Install folder\u2026",
               lambda: ofx_install_dialog(app, getattr(app, "node_graph", None),
                                          folder=True)).pack(side="left",
                                                             padx=(4, 0))
    listing = tk.Frame(card, bg=at_.S)
    listing.pack(fill="x")

    def refresh():
        for w in listing.winfo_children():
            w.destroy()
        plugins = ofx_node.installed()
        if not plugins:
            tk.Label(listing, text="None installed.", font=at_.FSM, bg=at_.S,
                     fg="#666666").pack(anchor="w")
        for pl in plugins:
            r = tk.Frame(listing, bg=at_.S)
            r.pack(fill="x", pady=1)
            bad = bool(pl.get("problems"))
            tk.Label(r, text=("\u25cf " if not bad else "\u25cb ")
                     + (pl.get("label") or pl["id"]), font=at_.FSM, bg=at_.S,
                     fg=at_.W if not bad else "#FF8A80",
                     anchor="w").pack(side="left")

            def rm(pl=pl):
                ofx_node.remove(pl["bundle"])
                refresh()
            x = tk.Label(r, text="Remove", font=at_.FSM, bg=at_.S,
                         fg="#888888", cursor="hand2")
            x.pack(side="right")
            x.bind("<Button-1>", lambda _e, rm=rm: rm())
            if bad:
                tk.Label(listing, text="   cannot run: "
                         + "; ".join(pl["problems"]), font=at_.FSM,
                         bg=at_.S, fg="#888888", anchor="w", justify="left",
                         wraplength=330).pack(anchor="w")
    app._ofx_setup_refresh = refresh
    refresh()


def setup_models_card(app):
    """Setup & Install -> Components: a row each for Z Depth and
    Normals, like every other component -- a dot, what is there, and
    Install (or Working, which checks again). The install is here and
    nowhere else; a run still fetches a missing model by itself."""
    import sys
    import threading
    at_ = sys.modules[type(app).__module__]      # (ai_toolbox, or __main__)
    comp = getattr(app, "_setup_comp_frame", None)
    if comp is None or not hasattr(app, "_step_ui"):
        return
    DESC = {"depth": "Video Depth Anything Small — depth per frame, "
                     "local, Apache-2.0  (~116 MB)",
            "normals": "MoGe-2 small — surface normals, local, MIT  "
                       "(~140 MB)"}

    def show(t, state, detail):
        key = "ng_" + t
        app._step_set(key, state, detail)
        info = app._setup_steps[key]
        if at_.STEP_CONF[state]["active"]:
            info["btn"].configure(
                command=(lambda t=t: check(t))
                if state == at_.ST_WORKING else (lambda t=t: install(t)))

    def check(t):
        try:
            ready, said = estimator(t).status()
        except Exception as ex:
            return show(t, at_.ST_BROKEN, str(ex))
        show(t, at_.ST_WORKING if ready else at_.ST_MISSING,
             said if ready else "Not installed — click Install")

    def install(t):
        lines = []
        show(t, at_.ST_INSTALLING, "Downloading…")

        def work():
            try:
                estimator(t).ensure(lines.append)
                lines.append(("ok", f"✓ {_LABEL[t]}: installed."))
            except Exception as ex:
                lines.append(("err", f"✖ {_LABEL[t]}: install failed "
                                     f"— {ex}"))

        def pump():
            while lines:
                ln = lines.pop(0)
                end = isinstance(ln, tuple)
                text = ln[1] if end else ln
                try:
                    app.log(app.setup_log, text,
                            ln[0] if end else "hi")
                except Exception:
                    pass
                if end:
                    if ln[0] == "ok":
                        return check(t)
                    return show(t, at_.ST_BROKEN,
                                "Install failed — see log")
                app._setup_steps["ng_" + t]["status_lbl"].configure(
                    text=text.strip()[:60])
            app.after(300, pump)
        threading.Thread(target=work, daemon=True).start()
        app.after(300, pump)

    for t in ESTIMATORS:
        if not getattr(estimator(t), "SETUP_ROW", True):
            continue          # (installed by a row Setup already has)
        app._step_ui(comp, "ng_" + t, _LABEL[t], DESC.get(t, ""))
        check(t)
