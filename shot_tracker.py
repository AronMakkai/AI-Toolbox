"""Shots, shared storage and ShotGrid / Flow Production Tracking for
Studio Toolbox Nodes.

A script is procedural: it holds no shot. The shot comes from here --
the artist picks a shot and a task, the latest published file for that
pair gives the path to read on shared storage, and the result goes back
to a folder on shared storage worked out from a template (and, when
asked, is registered in ShotGrid as a Version and a Published File).
Anything done by hand for ONE shot -- Paint Studio strokes, markers
edited in Fix Missing Frames -- is saved as a work file under that shot
(work_dir), never in the script, so the same script runs on any number
of shots and each picks up only its own hand work.

Two backends, one interface (projects / shots / tasks / latest_publish
/ publish):
  ShotgunBackend   talks to ShotGrid through the shotgun_api3 library
                   (pip install shotgun-api3), with a script name + API
                   key or a personal login.
  FolderBackend    no tracker at all: reads the same structure straight
                   off shared storage ({storage}/{project}/{sequence}/
                   {shot}/{task}/v###), so everything works -- and can
                   be tested -- without a ShotGrid site.

No widgets in this file: node_graph.py draws the dialogs, pipeline.py
uses the same functions headless.
"""
import json
import os
import re

CONFIG_PATH = os.path.expanduser("~/.ai_toolbox/tracker.json")

DEFAULTS = {
    # Shared storage
    "storage": "",                # the mount everything lives under on THIS machine
    "show_settings":              # where a show keeps the settings its artists share
        "{storage}/{project}/Settings",
    "map_from": "",               # a path prefix as ShotGrid records it ...
    "map_to": "",                 # ... and what it is on this machine
    # {context} is the show, down to whatever level is chosen:
    # SHOW, SHOW/SEQ, SHOW/SEQ/BEAT or SHOW/SEQ/BEAT/SHOT.
    # {shot_path} is SHOW/SEQ/SHOT for a shot (no beat folder) and the
    # context for any other level; {task_l} is the task in lower case.
    #   MOMR/Go-Kart/SH0120/expansion/v001/SH0120_expansion_v001.0951.exr
    "output_template":
        "{storage}/{shot_path}/{task_l}/v{version:03d}",
    "output_name":                # a shot's files, and its publish's name
        "{shot}_{task_l}_v{version:03d}",
    "work_template":
        "{storage}/{context}/studio_toolbox/work",
    "plate_template":             # FolderBackend: where a task's publishes are
        "{storage}/{context}/{task}",
    "task": "Generation",         # the task whose latest publish is read
    "out_task": "Expansion",      # the task results and work files are published under
    # ShotGrid / Flow Production Tracking
    "sg_url": "",                 # https://yourstudio.shotgrid.autodesk.com
    "sg_script": "",              # script name ...
    "sg_key": "",                 # ... and its application key
    "sg_login": "",               # or a personal login
    "sg_password": "",
    "sg_project": "",             # default project name
    "sg_publish_type": "",        # only publishes of this type (blank = any)
    "sg_output_type": "Expansion EXR",   # the publish type of a result
    "sg_latest_field":            # the Shot field that points at its newest result
        "sg_latest_expansion",
    "cache_dir": "",              # where the nodes' in-between results are kept
    "sg_workfile_type":           # the publish type a saved script is registered as
        "Expansion Workfile",
    "sg_beat_field": "",          # the Shot field that holds its beat (blank = find it)
    "sg_publish": True,          # register outputs in ShotGrid
    "preview_movie": True,       # a .mov of each published result, for review
    "preview_fps": "24",         # its frame rate
    "preview_handles": False,    # False: the cut only, heads and tails left out
}

# The templates of before there were levels: a settings file that still
# holds one of these has not set a template, it only wrote the default.
OLD_DEFAULTS = {
    "output_template": (
        "{storage}/{project}/{sequence}/{shot}/{task}/studio_toolbox/v{version:03d}",
        "{storage}/{context}/{task}/studio_toolbox/v{version:03d}"),
    "work_template": "{storage}/{project}/{sequence}/{shot}/studio_toolbox/work",
    "plate_template": "{storage}/{project}/{sequence}/{shot}/{task}",
}
# Settings files carry a version. Before 2 the task read by default
# was "plate", and every save wrote it out: in such a file "plate" is
# that old default, not a choice.
# Before 3, results were not registered in ShotGrid unless asked, and
# every save wrote that "no" out: in such a file it is the old default.
SETTINGS_VERSION = 3
OLD_TASK = "plate"


def _drop_stale(d, version):
    version = int(version or 1)
    if version < 2 and d.get("task") == OLD_TASK:
        d = dict(d)
        d.pop("task")
    if version < 3 and d.get("sg_publish") is False:
        d = dict(d)
        d.pop("sg_publish")
    return d


LEVELS = ("project", "sequence", "beat", "shot")
ENV_CONTEXT = "STUDIO_TOOLBOX_CONTEXT"    # SHOW/SEQUENCE/BEAT/SHOT, set by a launcher
UNSET = "-"

MOVIE_EXTS = (".mov", ".mp4", ".mxf", ".avi", ".mkv", ".m4v", ".webm")
FRAME_EXTS = (".exr", ".png", ".tif", ".tiff", ".dpx", ".jpg", ".jpeg")


# ── configuration ────────────────────────────────────────────────────

# A studio's own values, shipped beside the app and never in git (see
# .gitignore): tracker_site.json, the same keys as DEFAULTS. It is how
# an API key reaches every artist's install without anyone typing it,
# or seeing it -- a value the user's own file leaves blank comes from
# here, and a value that only repeats it is not written to their file.
SITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "tracker_site.json")
SECRET_KEYS = ("sg_key", "sg_password")


def load_site(path=None):
    try:
        with open(path or SITE_PATH, encoding="utf-8") as fh:
            d = json.load(fh)
        return {k: v for k, v in d.items() if k in DEFAULTS} \
            if isinstance(d, dict) else {}
    except Exception:
        return {}


# A show's shared settings: one file in the show's Settings folder on
# shared storage. Every artist's app reads it by default, so the
# templates, the ShotGrid site and the path mapping are set once per
# show. What is this machine's or this person's own never comes from it.
SHOW_FILE = "studio_toolbox_settings.json"
LOCAL_ONLY = ("storage", "show_settings", "sg_login", "sg_password",
              "cache_dir")
SETTINGS_KIND = "studio-toolbox-settings"


def show_settings_file(cfg, project=None):
    """The show's settings file for `project` (default: the default
    project), or None when storage or the project is not known."""
    project = project or cfg.get("sg_project")
    storage = cfg.get("storage")
    if not (project and storage):
        return None
    folder = cfg.get("show_settings") or DEFAULTS["show_settings"]
    folder = folder.replace("{storage}", str(storage).rstrip("/\\")) \
                   .replace("{project}", str(project))
    return os.path.join(folder, SHOW_FILE)


def read_settings(path):
    """A settings file (exported, or a show's) as {key: value} of the
    keys this app knows. Raises ValueError for a file that is not one."""
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if not isinstance(d, dict):
        raise ValueError("not a settings file")
    version = d.get("version") or d.get("settings_version") or 1
    d = d.get("settings") if isinstance(d.get("settings"), dict) else d
    out = _drop_stale({k: v for k, v in d.items() if k in DEFAULTS}, version)
    if not out:
        raise ValueError("no Studio Toolbox settings in this file")
    return out


def export_settings(cfg, path, secrets=False):
    """The settings as a file to share: everything but this machine's
    and this person's own (a personal login never; the ShotGrid script
    key only when `secrets`)."""
    import time
    out = {k: cfg.get(k, v) for k, v in DEFAULTS.items()
           if k not in ("sg_login", "sg_password")}
    if not secrets:
        out.pop("sg_key", None)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"kind": SETTINGS_KIND, "version": SETTINGS_VERSION,
                   "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "settings": out}, fh, indent=1)
    return path


def load_show(cfg, project=None):
    """The show's shared settings, {} when there is no file."""
    p = show_settings_file(cfg, project)
    if not p:
        return {}
    try:
        return {k: v for k, v in read_settings(p).items()
                if k not in LOCAL_ONLY}
    except Exception:
        return {}


def _read_local(path=None):
    try:
        with open(path or CONFIG_PATH, encoding="utf-8") as fh:
            d = json.load(fh)
        if not isinstance(d, dict):
            return {}
        return _drop_stale({k: v for k, v in d.items() if k in DEFAULTS},
                           d.get("settings_version"))
    except Exception:
        return {}


def is_old_default(k, v):
    """Is this value only a built-in default of an earlier version,
    written out by a save? (Then it is no one's choice.)"""
    old = OLD_DEFAULTS.get(k)
    return v == old or (isinstance(old, tuple) and v in old)


def _local_counts(k, v, site, show):
    """Does this value in the user's own file override what is shared?
    Blank does not, and neither does a value that is only the built-in
    default written out by an earlier save."""
    if v in ("", None):
        return not (k in site or k in show or DEFAULTS.get(k))
    if is_old_default(k, v):
        return False
    if k in show and v == DEFAULTS.get(k):
        return False
    return True


def load_config(path=None, site=None, project=None, show=None):
    """The settings in force: built-in defaults, then the studio's file
    beside the app, then the show's shared file, then what this user
    set on this machine."""
    site = load_site() if site is None else site
    local = _read_local(path)
    cfg = dict(DEFAULTS)
    site = {k: v for k, v in site.items() if not is_old_default(k, v)}
    cfg.update(site)
    if show is None:
        first = dict(cfg)
        first.update({k: v for k, v in local.items() if v not in ("", None)})
        show = load_show(first, project)
    # (a show's file exported by an earlier version carries that
    # version's built-in templates: they are not the show's choice)
    show = {k: v for k, v in show.items() if not is_old_default(k, v)}
    cfg.update(show)
    cfg.update({k: v for k, v in local.items()
                if _local_counts(k, v, site, show)})
    return cfg


def save_config(cfg, path=None, site=None, show=None):
    """This user's own file. A value that only repeats the show's is
    left blank, so a later change to the show's file still reaches this
    machine; a studio or show secret is never copied in."""
    path = path or CONFIG_PATH
    site = load_site() if site is None else site
    show = load_show(cfg) if show is None else show
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    for k in SECRET_KEYS:
        if (site.get(k) and out.get(k) == site[k]) \
                or (show.get(k) and out.get(k) == show[k]):
            out[k] = ""               # the studio's key stays in one place
    for k, v in show.items():
        # (not the project: it is what says which show's file to read)
        if isinstance(v, str) and out.get(k) == v and k != "sg_project":
            out[k] = ""
    out["settings_version"] = SETTINGS_VERSION
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    try:
        os.chmod(path, 0o600)         # it holds an API key
    except Exception:
        pass
    return path


def uses_shotgrid(cfg):
    """True when enough is filled in to talk to a ShotGrid site."""
    return bool(cfg.get("sg_url") and (
        (cfg.get("sg_script") and cfg.get("sg_key"))
        or (cfg.get("sg_login") and cfg.get("sg_password"))))


# ── a shot, as the rest of the app carries it ────────────────────────

def shot_context(project, sequence="", shot="", task="", beat="", **ids):
    """The context work is done in: a show, and optionally a sequence,
    a beat and a shot in it -- {"project", "sequence", "beat", "shot",
    "task"} names (unset levels ""), plus whatever ids the backend
    needs to find them again (project_id, shot_id, task_id). What is
    read, where the script is saved and where the output goes all
    follow the deepest level that is set."""
    d = {"project": str(project or ""), "sequence": str(sequence or ""),
         "beat": str(beat or ""), "shot": str(shot or ""),
         "task": str(task or "")}
    d.update({k: v for k, v in ids.items() if v is not None})
    return d


def context_level(ctx):
    """"shot", "beat", "sequence" or "project": the deepest level set."""
    for k in reversed(LEVELS):
        if (ctx or {}).get(k):
            return k
    return None


def context_name(ctx):
    """The name of the deepest level set (a shot's code, else the
    beat's, the sequence's, the show's)."""
    k = context_level(ctx)
    return ctx[k] if k else ""


def context_parts(ctx):
    return [_safe(ctx.get(k)) for k in LEVELS if (ctx or {}).get(k)]


def context_text(ctx):
    """SHOW/SEQUENCE/BEAT/SHOT with "-" for a level that is not set --
    what a launcher passes (see parse_context)."""
    vals = [(ctx or {}).get(k) or UNSET for k in LEVELS]
    while len(vals) > 1 and vals[-1] == UNSET:
        vals.pop()
    return "/".join(vals)


def parse_context(text, task=""):
    """"SHOW", "SHOW/SEQ", "SHOW/SEQ/BEAT" or "SHOW/SEQ/BEAT/SHOT" as a
    context; "-" (or nothing) leaves a level unset, so a shot straight
    under a sequence is SHOW/SEQ/-/SHOT."""
    parts = [p.strip() for p in str(text or "").strip().strip("/").split("/")]
    parts = ["" if p in (UNSET, "") else p for p in parts]
    if not parts or not parts[0] or len(parts) > 4:
        raise ValueError("a context is written SHOW/SEQUENCE/BEAT/SHOT "
                         "(use - for a level that is not set)")
    parts += [""] * (4 - len(parts))
    return shot_context(parts[0], parts[1], parts[3], task, beat=parts[2])


def env_context(task=""):
    """The context a launcher set in the environment, or None."""
    text = os.environ.get(ENV_CONTEXT, "").strip()
    if not text:
        return None
    try:
        return parse_context(text, task)
    except ValueError:
        return None


def shot_label(ctx):
    if not ctx:
        return ""
    parts = [ctx.get(k) for k in LEVELS]
    s = " / ".join(p for p in parts if p)
    return s + (f"  ·  {ctx['task']}" if ctx.get("task") else "")


def parse_shot(text, task=""):
    """"PROJECT/SEQUENCE/SHOT" (or "PROJECT/SHOT") as a context -- the
    form the command line takes."""
    parts = [p for p in str(text or "").strip().strip("/").split("/") if p]
    if len(parts) == 3:
        return shot_context(parts[0], parts[1], parts[2], task)
    if len(parts) == 2:
        return shot_context(parts[0], "", parts[1], task)
    raise ValueError("a shot is written PROJECT/SEQUENCE/SHOT")


def _safe(name):
    """A name as one path component."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip()).strip("_")


def fill(template, cfg, ctx, **extra):
    """A path template with the shot filled in. Empty parts (a project
    with no sequences) leave no double slash behind."""
    vals = {"storage": str(cfg.get("storage") or "").rstrip("/"),
            "project": _safe(ctx.get("project")),
            "sequence": _safe(ctx.get("sequence")),
            "beat": _safe(ctx.get("beat")),
            "shot": _safe(ctx.get("shot")),
            "context": "/".join(context_parts(ctx)),
            "shot_path": "/".join(
                [_safe(ctx.get(k)) for k in ("project", "sequence", "shot")
                 if ctx.get(k)] if ctx.get("shot") else context_parts(ctx)),
            "task": _safe(ctx.get("task")) or "main",
            "task_l": (_safe(ctx.get("task")) or "main").lower(),
            "version": 1}
    vals.update(extra)
    out = str(template).format(**vals)
    lead = "/" if out.startswith("/") else ""
    return lead + "/".join(p for p in out.split("/") if p)


def out_context(cfg, ctx):
    """The context a result is written and published under: the same
    level, on the output task (Setup's "Publish under task" -- what is
    read comes from one task, what is made goes to another)."""
    task = str(cfg.get("out_task") or "").strip()
    if not ctx or not task or task == ctx.get("task"):
        return ctx
    out = dict(ctx, task=task)
    out.pop("task_id", None)             # that id was the read task's
    return out


def output_dir(cfg, ctx):
    """The folder a script's result goes to for this shot: the output
    template, on the output task, at the next free version."""
    ctx = out_context(cfg, ctx)
    tpl = cfg.get("output_template") or DEFAULTS["output_template"]
    if "{version" not in tpl:
        return fill(tpl, cfg, ctx)
    v = 1
    while os.path.exists(fill(tpl, cfg, ctx, version=v)):
        v += 1
    return fill(tpl, cfg, ctx, version=v)


def output_name(cfg, ctx, version):
    """What a shot's result is called -- its files (<name>.0951.exr)
    and its publish: SH0120_expansion_v001. None when this is not a
    shot (the Output node's own name is used)."""
    if not ctx or not ctx.get("shot"):
        return None
    tpl = str(cfg.get("output_name") or "").strip()
    if not tpl:
        return None
    try:
        return os.path.basename(fill(tpl, cfg, out_context(cfg, ctx),
                                     version=int(version)))
    except Exception:
        return None


def frames_pattern(folder):
    """(pattern, first, last, count) of a frame folder:
    .../SH0120_expansion_v001.%04d.exr, 951, 1127, 177."""
    frames = sorted(f for f in os.listdir(folder)
                    if os.path.splitext(f)[1].lower() in FRAME_EXTS)
    if not frames:
        return os.path.join(folder, "%04d.exr"), None, None, 0
    nums = []
    for f in frames:
        m = re.search(r"(\d+)(\.[^.]+)$", f)
        if m:
            nums.append(int(m.group(1)))
    m = re.search(r"^(.*?)(\d+)(\.[^.]+)$", frames[0])
    if not m:
        return os.path.join(folder, frames[0]), None, None, len(frames)
    pat = f"{m.group(1)}%0{len(m.group(2))}d{m.group(3)}"
    return (os.path.join(folder, pat), min(nums) if nums else None,
            max(nums) if nums else None, len(frames))


def output_version(path):
    """The version number in an output folder's name (…/v007 -> 7)."""
    m = re.search(r"v(\d+)$", os.path.basename(str(path).rstrip("/")))
    return int(m.group(1)) if m else 1


def work_dir(cfg, ctx, fallback=None):
    """Where a shot's hand work is kept. With no shared storage set, it
    sits beside the shot's input (`fallback`, a path) instead."""
    if cfg.get("storage") and ctx and ctx.get("project"):
        return fill(cfg.get("work_template") or DEFAULTS["work_template"],
                    cfg, ctx)
    if fallback:
        p = os.path.abspath(str(fallback)).rstrip("/")
        return os.path.join(os.path.dirname(p), "studio_toolbox_work")
    return None


def work_file(cfg, ctx, node_id, kind, fallback=None):
    """<work_dir>/<kind>_<node id> -- a folder for that node's hand
    work on that shot (kind: "fixframes", "paint")."""
    d = work_dir(cfg, ctx, fallback)
    return os.path.join(d, f"{_safe(kind)}_{_safe(node_id)}") if d else None


# ── paths ────────────────────────────────────────────────────────────

def map_path(cfg, path):
    """A path as ShotGrid recorded it, as it is on this machine."""
    p = str(path or "")
    a, b = str(cfg.get("map_from") or ""), str(cfg.get("map_to") or "")
    if a and b and p.startswith(a):
        p = b.rstrip("/") + "/" + p[len(a):].lstrip("/")
    return p


def publish_local_path(cfg, path_field):
    """The file path out of a PublishedFile's `path` field (a dict with
    local_path / local_path_mac / url, or already a string)."""
    if isinstance(path_field, dict):
        import sys
        keys = (["local_path_mac"] if sys.platform == "darwin" else
                ["local_path_windows"] if sys.platform == "win32" else
                ["local_path_linux"]) + ["local_path"]
        p = next((path_field[k] for k in keys if path_field.get(k)), "")
        if not p and str(path_field.get("url") or "").startswith("file://"):
            from urllib.parse import unquote
            p = unquote(path_field["url"][7:])
    else:
        p = str(path_field or "")
    return map_path(cfg, p)


def readable_input(path):
    """What the Input should read for a published path: a movie stays
    a file; a frame of a sequence (plate.%04d.exr, plate.####.exr,
    plate.1001.exr) becomes its folder; a folder holding versions
    (v001, v002) becomes the newest of them."""
    p = str(path or "")
    if not p:
        return ""
    ext = os.path.splitext(p)[1].lower()
    if ext in MOVIE_EXTS:
        return p
    if ext in FRAME_EXTS or re.search(r"(%0?\d*d|#+|\$F\d*)", os.path.basename(p)):
        return os.path.dirname(p)
    if os.path.isdir(p):
        vers = sorted((int(m.group(1)), d) for d in os.listdir(p)
                      for m in [re.match(r"^v(\d+)$", d)]
                      if m and os.path.isdir(os.path.join(p, d)))
        if vers:
            return os.path.join(p, vers[-1][1])
    return p


def media_length(path):
    """How many frames a frame folder or a movie holds (None when it
    cannot be told, or is not on this machine)."""
    p = str(path or "")
    try:
        if os.path.isdir(p):
            n = sum(1 for f in os.listdir(p)
                    if os.path.splitext(f)[1].lower() in FRAME_EXTS)
            return n or None
        if os.path.isfile(p) and os.path.splitext(p)[1].lower() in MOVIE_EXTS:
            import subprocess
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=nb_frames,r_frame_rate,duration",
                 "-of", "json", p], capture_output=True, text=True, timeout=30)
            st = (json.loads(r.stdout or "{}").get("streams") or [{}])[0]
            if str(st.get("nb_frames") or "").isdigit():
                return int(st["nb_frames"])
            num, _, den = str(st.get("r_frame_rate") or "24/1").partition("/")
            fps = float(num) / float(den or 1)
            return int(round(float(st.get("duration") or 0) * fps)) or None
    except Exception:
        pass
    return None


MAX_HANDLES = 24        # frames a head or a tail is taken to be, at most


def shot_lengths(info):
    """(cut, with heads and tails) frame counts from shot_info() --
    None for what ShotGrid does not say."""
    def num(k):
        try:
            return int(info.get(k))
        except Exception:
            return None
    info = info or {}
    cut = num("sg_cut_duration")
    if not cut and None not in (num("sg_cut_in"), num("sg_cut_out")):
        cut = num("sg_cut_out") - num("sg_cut_in") + 1
    whole = None
    if None not in (num("sg_head_in"), num("sg_tail_out")):
        whole = num("sg_tail_out") - num("sg_head_in") + 1
    if not whole:
        whole = num("sg_working_duration")
    return (cut if cut and cut > 0 else None,
            whole if whole and whole > 0 else None)


def pick_the_shot(cands, cut_frames=None, measure=media_length,
                  whole_frames=None):
    """Of several things published for a shot, the one that IS the
    shot, WITH its heads and tails: the source clip it was cut from is
    much longer, a cut-only copy has no handles. With the shot's whole
    length known (ShotGrid's head in .. tail out: `whole_frames`) the
    one closest to it wins; with only the cut's length known, the
    longest that is the cut plus plausible handles (MAX_HANDLES each
    side), else the one closest to the cut; with nothing known, the
    shortest. `cands` are newest first, which settles a tie. Returns
    (candidate, why) -- why is a sentence when a choice was made, ""
    when there was nothing to choose between."""
    cands = [c for c in cands if c.get("path")]
    if len(cands) <= 1:
        return (cands[0] if cands else None), ""
    for c in cands:
        if "frames" not in c:
            c["frames"] = measure(c["path"])
    known = [c for c in cands if c.get("frames")]
    if len(known) <= 1 or len({c["frames"] for c in known}) == 1:
        return (known or cands)[0], ""
    if whole_frames:
        best = min(known, key=lambda c: abs(c["frames"] - whole_frames))
    elif cut_frames:
        # (never more than the cut again: that is another clip)
        room = min(2 * MAX_HANDLES, cut_frames)
        handled = [c for c in known
                   if cut_frames < c["frames"] <= cut_frames + room]
        best = max(handled, key=lambda c: c["frames"]) if handled else \
            min(known, key=lambda c: abs(c["frames"] - cut_frames))
    else:
        best = min(known, key=lambda c: c["frames"])
    longest = max(known, key=lambda c: c["frames"])
    what = lambda c: (c.get("type") or "publish") + (
        f" v{int(c['version']):03d}" if c.get("version") else "")
    other = longest if longest is not best else \
        min(known, key=lambda c: c["frames"])
    said = (f" (the shot with heads and tails is {whole_frames} frames)"
            if whole_frames else
            f" (the cut is {cut_frames} frames)" if cut_frames else "")
    why = (f"read the {best['frames']}-frame {what(best)}{said}"
           f", not the {other['frames']}-frame {what(other)}")
    return best, why


def handles_note(frames, info):
    """A sentence when what was read is shorter than the shot with its
    heads and tails (so they are not in it), else ""."""
    cut, whole = shot_lengths(info)
    if not frames or not whole or frames >= whole:
        return ""
    if cut and frames <= cut:
        return (f"this publish is {frames} frames \u2014 the cut only: the "
                f"shot with heads and tails is {whole}")
    return (f"this publish is {frames} frames; the shot with heads and "
            f"tails is {whole}")


# ── backends ─────────────────────────────────────────────────────────

class TrackerError(Exception):
    pass


class FolderBackend:
    """Shots read straight off shared storage: {storage}/{project}/
    {sequence}/{shot}/{task}[/v###]. No tracker, nothing to log in to."""
    name = "shared storage (no ShotGrid)"

    def __init__(self, cfg):
        self.cfg = cfg
        self.root = str(cfg.get("storage") or "")

    def _dirs(self, path):
        try:
            return sorted(d for d in os.listdir(path)
                          if not d.startswith((".", "_"))
                          and os.path.isdir(os.path.join(path, d)))
        except Exception:
            return []

    def test(self):
        if not self.root:
            raise TrackerError("Set the shared storage folder first.")
        if not os.path.isdir(self.root):
            raise TrackerError(f"Shared storage not found: {self.root}")
        return f"Shared storage OK — {len(self._dirs(self.root))} project folder(s)"

    def projects(self):
        return [{"name": d, "id": None} for d in self._dirs(self.root)]

    # What is a level and what is a task's folder is read off the
    # folders themselves: a task folder holds versions (v001 ...) or
    # the frames / movie; a beat holds shots; a shot holds task folders.
    RESERVED = ("studio_toolbox", "studiotoolbox", "settings", "adw")

    def _is_task(self, path):
        try:
            names = os.listdir(path)
        except Exception:
            return False
        for f in names:
            if re.match(r"^v\d+$", f, re.I):
                return True
            if os.path.splitext(f)[1].lower() in FRAME_EXTS + MOVIE_EXTS:
                return True
        return False

    def _levels(self, path):
        """The folders in `path` that are a level down (not a task's
        folder, not the app's own)."""
        return [d for d in self._dirs(path)
                if d.lower() not in self.RESERVED
                and not self._is_task(os.path.join(path, d))]

    def sequences(self, project):
        return self._levels(os.path.join(self.root, project))

    def beats(self, project, sequence):
        """The beats of a sequence: its folders that hold shots."""
        base = os.path.join(self.root, project, sequence)
        return [d for d in self._levels(base)
                if self._levels(os.path.join(base, d))]

    def shots_in(self, project, sequence, beat=""):
        """The shots of a beat -- or, with no beat, the shots that sit
        straight under the sequence."""
        base = os.path.join(self.root, project, sequence)
        if beat:
            return self._levels(os.path.join(base, beat))
        return [d for d in self._levels(base)
                if not self._levels(os.path.join(base, d))]

    def beat_of(self, project, sequence, shot):
        return ""        # on disk a shot is listed under its beat already

    def shots(self, project):
        out = []
        for seq in self.sequences(project):
            for sh in self.shots_in(project, seq):
                out.append(shot_context(project, seq, sh))
            for beat in self.beats(project, seq):
                for sh in self.shots_in(project, seq, beat):
                    out.append(shot_context(project, seq, sh, beat=beat))
        return out

    def tasks(self, ctx):
        base = os.path.join(self.root, *[ctx.get(k) for k in LEVELS
                                         if ctx.get(k)])
        return [{"name": d, "id": None} for d in self._dirs(base)
                if d.lower() not in self.RESERVED
                and self._is_task(os.path.join(base, d))]

    def latest_publish(self, ctx):
        tpl = self.cfg.get("plate_template") or DEFAULTS["plate_template"]
        base = fill(tpl, self.cfg, ctx)
        if not os.path.isdir(base):
            return None
        p = readable_input(base)
        movies = [f for f in sorted(os.listdir(p))
                  if os.path.splitext(f)[1].lower() in MOVIE_EXTS]
        frames = [f for f in os.listdir(p)
                  if os.path.splitext(f)[1].lower() in FRAME_EXTS]
        if not frames and movies:
            p = os.path.join(p, movies[-1])
        elif not frames:
            return None
        return {"name": os.path.basename(p), "path": p,
                "version": output_version(p) if p != base else None,
                "id": None}

    def publish(self, ctx, folder, name, version, description=""):
        return None                       # the files on storage are the publish

    def publish_workfile(self, ctx, path, name, description=""):
        return None                       # no tracker: the file is the record

    def workfiles(self, ctx, limit=20):
        return []                         # (the folder is looked in instead)

    def publishes(self, ctx, limit=60):
        """Everything there is to read at this level: every version of
        every task folder, newest first."""
        base = os.path.join(self.root, *[ctx.get(k) for k in LEVELS
                                         if ctx.get(k)])
        out = []
        for task in self.tasks(ctx):
            tdir = os.path.join(base, task["name"])
            vers = sorted((d for d in self._dirs(tdir)
                           if re.match(r"^v\d+$", d, re.I)), reverse=True)
            for v in vers or [""]:
                p = os.path.join(tdir, v) if v else tdir
                out.append({"name": v or task["name"], "type": "folder",
                            "task": task["name"],
                            "version": output_version(p) if v else None,
                            "path": readable_input(p), "raw_path": p})
        return out[:limit]

    def shot_info(self, ctx):
        return {}


class ShotgunBackend:
    """ShotGrid / Flow Production Tracking through shotgun_api3."""
    name = "ShotGrid"

    def __init__(self, cfg, connection=None):
        self.cfg = cfg
        self._sg = connection             # tests hand a fake one in

    @property
    def sg(self):
        if self._sg is None:
            try:
                import shotgun_api3
            except ImportError:
                raise TrackerError(
                    "The ShotGrid library is not installed in this Python. "
                    "Press “Install Python add-on” in Setup "
                    "(pip install shotgun-api3).")
            c = self.cfg
            try:
                if c.get("sg_script") and c.get("sg_key"):
                    self._sg = shotgun_api3.Shotgun(
                        c["sg_url"], script_name=c["sg_script"],
                        api_key=c["sg_key"])
                else:
                    self._sg = shotgun_api3.Shotgun(
                        c["sg_url"], login=c["sg_login"],
                        password=c["sg_password"])
            except Exception as ex:
                raise TrackerError(f"Could not connect to ShotGrid: {ex}")
        return self._sg

    def _find(self, *a, **k):
        try:
            return self.sg.find(*a, **k)
        except TrackerError:
            raise
        except Exception as ex:
            raise TrackerError(f"ShotGrid: {ex}")

    def test(self):
        n = len(self._find("Project", [["archived", "is", False]], ["name"]))
        return f"Connected to {self.cfg.get('sg_url')} — {n} project(s)"

    def projects(self):
        rows = self._find("Project", [["archived", "is", False]], ["name"],
                          order=[{"field_name": "name", "direction": "asc"}])
        return [{"name": r.get("name"), "id": r["id"]} for r in rows]

    def _project(self, name):
        rows = self._find("Project", [["name", "is", name]], ["name"])
        if not rows:
            raise TrackerError(f"No ShotGrid project named {name!r}")
        return rows[0]

    # A beat is not a stock ShotGrid level: studios add it as a field
    # on the Shot (text, a list, or a link to a Beat entity). Which
    # field is found from the Shot's schema -- the one called "Beat" --
    # unless Setup names it.
    def beat_field(self):
        """The Shot field that holds a shot's beat, or None."""
        if "_beat_field" in self.__dict__:
            return self._beat_field
        name = str(self.cfg.get("sg_beat_field") or "").strip() or None
        if not name:
            try:
                schema = self.sg.schema_field_read("Shot")
            except Exception:
                schema = {}
            label = {}
            for f, info in (schema or {}).items():
                try:
                    label[f] = str(info["name"]["value"]).strip().lower()
                except Exception:
                    label[f] = ""
            exact = [f for f in label if label[f] == "beat"
                     or f.lower() in ("sg_beat", "beat")]
            loose = [f for f in label if "beat" in label[f] or "beat" in f.lower()]
            pick = sorted(exact) or sorted(loose)
            name = pick[0] if pick else None
        self._beat_field = name
        return name

    @staticmethod
    def _text(v):
        """A field's value as a name: a link's name, a list's first."""
        if isinstance(v, (list, tuple)):
            v = v[0] if v else ""
        if isinstance(v, dict):
            v = v.get("name") or v.get("code") or ""
        return str(v or "").strip()

    def shots(self, project):
        cache = self.__dict__.setdefault("_shots", {})
        if project in cache:
            return cache[project]
        proj = self._project(project)
        bf = self.beat_field()
        rows = self._find(
            "Shot", [["project", "is", {"type": "Project", "id": proj["id"]}]],
            ["code", "sg_sequence", "sg_status_list"] + ([bf] if bf else []),
            order=[{"field_name": "code", "direction": "asc"}])
        cache[project] = [
            shot_context(project, (r.get("sg_sequence") or {}).get("name", ""),
                         r.get("code"), beat=self._text(r.get(bf)) if bf else "",
                         shot_id=r["id"], project_id=proj["id"]) for r in rows]
        return cache[project]

    # Sequences, beats and shots all come from ShotGrid. With no beat
    # chosen the Shot list is every shot of the sequence; a shot's own
    # beat is filled in when it is picked (beat_of). Only when ShotGrid
    # has no beat field at all are beats looked for in the folders.
    def sequences(self, project):
        return sorted({s["sequence"] for s in self.shots(project)
                       if s["sequence"]})

    def beats(self, project, sequence):
        if not self.beat_field():
            return FolderBackend(self.cfg).beats(project, sequence)
        return sorted({s["beat"] for s in self.shots(project)
                       if s["sequence"] == sequence and s["beat"]})

    def shots_in(self, project, sequence, beat=""):
        if beat and not self.beat_field():
            return FolderBackend(self.cfg).shots_in(project, sequence, beat)
        return [s["shot"] for s in self.shots(project)
                if s["sequence"] == sequence and (not beat or s["beat"] == beat)]

    def beat_of(self, project, sequence, shot):
        """The beat a shot belongs to ("" when it has none)."""
        for s in self.shots(project):
            if s["sequence"] == sequence and s["shot"] == shot:
                return s["beat"]
        return ""

    def _shot_entity(self, ctx):
        if ctx.get("shot_id"):
            return {"type": "Shot", "id": ctx["shot_id"]}
        proj = self._project(ctx["project"])
        rows = self._find("Shot", [
            ["project", "is", {"type": "Project", "id": proj["id"]}],
            ["code", "is", ctx["shot"]]], ["code"])
        if not rows:
            raise TrackerError(f"No shot {ctx['shot']!r} in {ctx['project']!r}")
        ctx["shot_id"], ctx["project_id"] = rows[0]["id"], proj["id"]
        return {"type": "Shot", "id": rows[0]["id"]}

    def tasks(self, ctx):
        rows = self._find("Task", [["entity", "is", self._shot_entity(ctx)]],
                          ["content", "step", "sg_status_list"],
                          order=[{"field_name": "content", "direction": "asc"}])
        return [{"name": r.get("content"), "id": r["id"]} for r in rows]

    def _task_entity(self, ctx, create=False):
        """The shot's task of that name. `create`: a task to publish
        under is made on the shot when it is not there yet."""
        if ctx.get("task_id"):
            return {"type": "Task", "id": ctx["task_id"]}
        if not ctx.get("task"):
            return None
        shot = self._shot_entity(ctx)
        rows = self._find("Task", [["entity", "is", shot],
                                   ["content", "is", ctx["task"]]], ["content"])
        if not rows and create:
            try:
                made = self.sg.create("Task", {
                    "content": ctx["task"], "entity": shot,
                    "project": {"type": "Project", "id": ctx["project_id"]}})
                rows = [made]
            except Exception as ex:
                raise TrackerError(
                    f"No task {ctx['task']!r} on {ctx['shot']!r}, and it "
                    f"could not be created ({ex})")
        if not rows:
            raise TrackerError(f"No task {ctx['task']!r} on {ctx['shot']!r}")
        ctx["task_id"] = rows[0]["id"]
        return {"type": "Task", "id": rows[0]["id"]}

    def latest_publish(self, ctx):
        """The newest Published File on the shot's task (highest version,
        then most recent), or None."""
        if not ctx.get("shot"):          # show / sequence / beat level
            return FolderBackend(self.cfg).latest_publish(ctx)
        filters = [["entity", "is", self._shot_entity(ctx)]]
        task = self._task_entity(ctx)
        if task:
            filters.append(["task", "is", task])
        want = str(self.cfg.get("sg_publish_type") or "").strip()
        if want.lower() == "version":        # Setup: read the Versions
            vers = self.versions(ctx, limit=1)
            return vers[0] if vers else None
        if want:
            filters.append(["published_file_type.PublishedFileType.code",
                            "is", want])
        rows = self._find(
            "PublishedFile", filters,
            ["code", "name", "path", "version_number", "created_at",
             "published_file_type", "task"],
            order=[{"field_name": "version_number", "direction": "desc"},
                   {"field_name": "created_at", "direction": "desc"}],
            limit=1 if want else 40)
        cands, seen = [], set()
        for r in rows:                       # the newest of each type
            kind = self._text(r.get("published_file_type"))
            if kind in seen:
                continue
            seen.add(kind)
            cands.append(self._pub_row(r))
        if not want:
            cands += self.versions(ctx, limit=1)
        if not cands:
            return None
        info = self.shot_info(ctx)
        if len(cands) == 1:
            best = cands[0]
        else:
            # Several kinds of thing are published (the shot with its
            # heads and tails, a cut-only copy, the source it came
            # from ...): the shot with its handles is the one to read.
            cut, whole = shot_lengths(info)
            on_disk = [c for c in cands
                       if c["path"] and os.path.exists(c["path"])]
            best, why = pick_the_shot(on_disk or cands, cut,
                                      whole_frames=whole)
            if why:
                best = dict(best, why=why)
        # ... and say so when what there is has no heads and tails
        try:
            note = handles_note(best.get("frames")
                                or media_length(best.get("path")), info)
        except Exception:
            note = ""
        return dict(best, note=note) if note else best

    def _pub_row(self, r):
        raw = publish_local_path(self.cfg, r.get("path"))
        return {"name": r.get("code") or r.get("name") or "",
                "type": self._text(r.get("published_file_type")),
                "task": self._text(r.get("task")),
                "version": r.get("version_number"),
                "path": readable_input(raw) if raw else "",
                "raw_path": raw or "", "id": r["id"],
                "entity": "PublishedFile"}

    def versions(self, ctx, limit=10):
        """The shot's Versions that have media on disk (frames or a
        movie), newest first -- where a shot's cut often lives."""
        if not ctx.get("shot"):
            return []
        try:
            rows = self._find(
                "Version", [["entity", "is", self._shot_entity(ctx)]],
                ["code", "sg_path_to_frames", "sg_path_to_movie", "sg_task",
                 "created_at"],
                order=[{"field_name": "created_at", "direction": "desc"}],
                limit=max(limit, 1) * 4)
        except Exception:
            return []
        out = []
        for r in rows:
            raw = publish_local_path(self.cfg, r.get("sg_path_to_frames")
                                     or r.get("sg_path_to_movie"))
            if not raw:
                continue
            out.append({"name": r.get("code") or "", "type": "Version",
                        "task": self._text(r.get("sg_task")), "version": None,
                        "path": readable_input(raw), "raw_path": raw,
                        "id": r["id"], "entity": "Version"})
        return out[:limit]

    def publishes(self, ctx, limit=60):
        """Every Published File on the shot, whatever its task or type,
        newest first -- to see what there is when the latest one is not
        the right thing to read."""
        if not ctx.get("shot"):
            return FolderBackend(self.cfg).publishes(ctx, limit)
        rows = self._find(
            "PublishedFile", [["entity", "is", self._shot_entity(ctx)]],
            ["code", "name", "path", "version_number", "created_at",
             "published_file_type", "task"],
            order=[{"field_name": "created_at", "direction": "desc"}],
            limit=limit)
        return [self._pub_row(r) for r in rows] + self.versions(ctx, 10)

    CUT_FIELDS = ("sg_cut_in", "sg_cut_out", "sg_cut_duration",
                  "sg_head_in", "sg_tail_out", "sg_working_duration")

    def shot_info(self, ctx):
        """The shot's frame range as ShotGrid has it ({} when it has
        none, or the fields are not on this site)."""
        if not ctx.get("shot"):
            return {}
        try:
            rows = self._find("Shot", [["id", "is", self._shot_entity(ctx)["id"]]],
                              list(self.CUT_FIELDS))
        except Exception:
            return {}
        return {k: v for k, v in (rows[0] if rows else {}).items()
                if k in self.CUT_FIELDS and v is not None}

    def _context_entity(self, ctx):
        """What a publish at this level is linked to: the Shot, else the
        Sequence, else the Project (a beat is not an entity of its own:
        a beat-level publish hangs on its sequence)."""
        proj = self._project(ctx["project"])
        pe = {"type": "Project", "id": proj["id"]}
        if ctx.get("shot"):
            return self._shot_entity(ctx), pe
        if ctx.get("sequence"):
            rows = self._find("Sequence", [["project", "is", pe],
                                           ["code", "is", ctx["sequence"]]],
                              ["code"])
            if rows:
                return {"type": "Sequence", "id": rows[0]["id"]}, pe
        return pe, pe

    def _publish_type(self, name):
        """The PublishedFileType called `name`, made if the site does
        not have it yet."""
        rows = self._find("PublishedFileType", [["code", "is", name]], ["code"])
        if rows:
            return {"type": "PublishedFileType", "id": rows[0]["id"]}
        try:
            made = self.sg.create("PublishedFileType", {"code": name})
        except Exception as ex:
            raise TrackerError(
                f"ShotGrid has no publish type \u201c{name}\u201d and this "
                f"script may not create one ({ex}). Ask a ShotGrid admin to "
                "add it, or name an existing type in Setup.")
        return {"type": "PublishedFileType", "id": made["id"]}

    def workfiles(self, ctx, limit=20):
        """The work files published at this level, newest first:
        [{"path", "version", "name", "notes"}]."""
        kind = str(self.cfg.get("sg_workfile_type") or "").strip() \
            or DEFAULTS["sg_workfile_type"]
        entity, _proj = self._context_entity(ctx)
        rows = self._find(
            "PublishedFile",
            [["entity", "is", entity],
             ["published_file_type.PublishedFileType.code", "is", kind]],
            ["code", "name", "path", "version_number", "description",
             "created_at"],
            order=[{"field_name": "created_at", "direction": "desc"}],
            limit=limit)
        out = []
        for r in rows:
            p = publish_local_path(self.cfg, r.get("path"))
            if p:
                out.append({"path": p, "version": r.get("version_number"),
                            "name": r.get("name") or r.get("code") or "",
                            "notes": r.get("description") or "",
                            "id": r.get("id"), "entity": "PublishedFile"})
        return out

    def publish_workfile(self, ctx, path, name, description=""):
        """Register a saved script as the context's work file: a copy
        of it under a version number (so each publish stays what it
        was) and a Published File of the work-file type pointing at it.
        Returns {"version", "path", "publish_id", "code", "type"}."""
        import shutil
        kind = str(self.cfg.get("sg_workfile_type") or "").strip() \
            or DEFAULTS["sg_workfile_type"]
        try:
            entity, proj = self._context_entity(ctx)
            ptype = self._publish_type(kind)
            rows = self._find(
                "PublishedFile",
                [["entity", "is", entity], ["name", "is", name],
                 ["published_file_type", "is", ptype]],
                ["version_number"],
                order=[{"field_name": "version_number", "direction": "desc"}],
                limit=1)
            version = int((rows[0].get("version_number") or 0) if rows else 0) + 1
            base, ext = os.path.splitext(path)
            while os.path.exists(f"{base}_v{version:03d}{ext}"):
                version += 1                       # never over an older one
            copy = f"{base}_v{version:03d}{ext}"
            shutil.copy2(path, copy)
            code = os.path.basename(copy)
            data = {"project": proj, "code": code, "name": name,
                    "entity": entity, "version_number": version,
                    "published_file_type": ptype,
                    "path": {"local_path": copy},
                    "description": ((description.strip() + "\n\n")
                                    if description and description.strip()
                                    else "")
                    + "Studio Toolbox script" + (f" \u2014 beat {ctx['beat']}"
                                                 if ctx.get("beat") else "")}
            ctx = out_context(self.cfg, ctx)       # under the output task
            if ctx.get("shot") and ctx.get("task"):
                try:
                    task = self._task_entity(ctx, create=True)
                    if task:
                        data["task"] = task
                except TrackerError:
                    pass                           # no such task: unlinked
            pub = self.sg.create("PublishedFile", data)
        except TrackerError:
            raise
        except Exception as ex:
            raise TrackerError(f"ShotGrid work-file publish failed: {ex}")
        return {"version": version, "path": copy, "publish_id": pub["id"],
                "code": code, "type": kind}

    def publish(self, ctx, folder, name, version, description="",
                code=None, upstream=()):
        """Register a finished output: a Version for review and a
        Published File other tools can pick up.

        `code`: what both are called (SH0120_expansion_v001; default
        <shot>_<name>_v###). `upstream`: the Published Files it was made
        from -- [{"id", "entity"}], the work file and what the Input
        read. The Version carries the frame range found in the folder;
        the Published File is of Setup's output type; the task is set
        to In Progress when it has not been started; the shot's "latest"
        field is pointed at the result. Returns the ids, and `notes`:
        what was done and what the site refused, for the log."""
        if not ctx.get("shot"):
            return None                   # only a shot's output is registered
        ctx = out_context(self.cfg, ctx)  # under the output task
        shot = self._shot_entity(ctx)
        try:
            task = self._task_entity(ctx, create=True)
        except TrackerError:
            task = None                   # published on the shot, unlinked
        proj = {"type": "Project", "id": ctx["project_id"]}
        code = code or f"{ctx['shot']}_{name}_v{int(version):03d}"
        pattern, first, last, count = frames_pattern(folder)
        notes = []
        data = {"project": proj, "code": code, "entity": shot,
                "sg_path_to_frames": pattern, "description": description}
        if task:
            data["sg_task"] = task
        frange = {}
        if first is not None:
            frange = {"sg_first_frame": first, "sg_last_frame": last,
                      "frame_count": count, "frame_range": f"{first}-{last}"}
        try:
            try:
                ver = self.sg.create("Version", dict(data, **frange))
                if frange:
                    notes.append(f"frames {first}\u2013{last} on the Version")
            except Exception as ex:
                if not frange:
                    raise
                ver = self.sg.create("Version", data)
                notes.append("\u2716 the frame range was not taken by the "
                             f"Version ({ex})")
        except Exception as ex:
            raise TrackerError(f"ShotGrid publish failed: {ex}")
        out = {"version_id": ver["id"], "publish_id": None, "code": code,
               "task": ctx.get("task") if task else None, "warning": "",
               "notes": notes, "first": first, "last": last}
        pname = re.sub(r"_v\d+$", "", code)
        pdata = {"project": proj, "code": code, "name": pname,
                 "entity": shot, "version_number": int(version),
                 "path": {"local_path": pattern},
                 "description": description,
                 "version": {"type": "Version", "id": ver["id"]}}
        if task:
            pdata["task"] = task
        kind = str(self.cfg.get("sg_output_type") or "").strip()
        if kind:
            try:
                pdata["published_file_type"] = self._publish_type(kind)
                out["type"] = kind
            except Exception as ex:
                notes.append(f"\u2716 no publish type: {ex}")
        ups = [{"type": "PublishedFile", "id": u["id"]} for u in upstream
               if u and u.get("id")
               and u.get("entity", "PublishedFile") == "PublishedFile"]

        def make(extra):
            try:
                return self.sg.create("PublishedFile", dict(pdata, **extra))
            except Exception as first_ex:
                # ShotGrid takes a local path only under one of the
                # site's Local File Storages. Outside them the path is
                # stored as a link instead, so the publish is still
                # there to be found.
                linked = dict(pdata, **extra)
                linked["path"] = {"url": "file://" + pattern,
                                  "name": os.path.basename(pattern)}
                made = self.sg.create("PublishedFile", linked)
                out["warning"] = (
                    "the path is stored as a link: ShotGrid has no Local "
                    f"File Storage covering {folder} ({first_ex})")
                return made
        try:
            try:
                pub = make({"upstream_published_files": ups} if ups else {})
                if ups:
                    notes.append(f"linked to {len(ups)} upstream publish(es)")
            except Exception as ex:
                if not ups:
                    raise
                pub = make({})
                notes.append(f"\u2716 not linked to what it was made from ({ex})")
            out["publish_id"] = pub["id"]
        except Exception as ex:
            out["warning"] = ("the Version was made but the Published File "
                              f"was refused: {ex}")
        if task:
            said = self._start_task(task)
            if said:
                notes.append(said)
        said = self._set_latest(shot, out, code)
        if said:
            notes.append(said)
        return out

    NOT_STARTED = ("wtg", "rdy", "", None)

    def _start_task(self, task):
        """A task that has not been started is In Progress once
        something is published under it. Returns a sentence, or ""."""
        try:
            rows = self._find("Task", [["id", "is", task["id"]]],
                              ["sg_status_list"])
            if rows and rows[0].get("sg_status_list") in self.NOT_STARTED:
                self.sg.update("Task", task["id"], {"sg_status_list": "ip"})
                return "the task is now In Progress"
        except Exception as ex:
            return f"\u2716 the task's status was not changed ({ex})"
        return ""

    def _set_latest(self, shot, out, code):
        """Point the shot's "latest" field (Setup: sg_latest_field) at
        this result: the Published File or the Version where the field
        links to one, else its name. Returns a sentence, or ""."""
        field = str(self.cfg.get("sg_latest_field") or "").strip()
        if not field:
            return ""
        pub = {"type": "PublishedFile", "id": out["publish_id"]} \
            if out.get("publish_id") else None
        ver = {"type": "Version", "id": out["version_id"]}
        tries = [v for v in (pub, ver, code) if v]
        try:                              # what the field holds, if it says
            sch = self.sg.schema_field_read("Shot", field)[field]
            kind = (sch.get("data_type") or {}).get("value")
            valid = ((sch.get("properties") or {}).get("valid_types") or {}
                     ).get("value") or []
            if kind in ("text", "url"):
                tries = [code]
            elif kind in ("entity", "multi_entity"):
                tries = [v for v in (pub, ver)
                         if v and (not valid or v["type"] in valid)]
                if kind == "multi_entity":
                    tries = [[v] for v in tries]
        except Exception:
            pass
        err = "nothing fits it"
        for v in tries:
            try:
                self.sg.update("Shot", shot["id"], {field: v})
                return f"the shot's {field} is this result"
            except Exception as ex:
                err = str(ex)
        return f"\u2716 the shot's {field} was not set ({err})"


def cut_span(info, count):
    """Where the cut sits in a clip of `count` frames that may carry
    handles: ((lo, hi), heads, tails) -- hi not included -- or None
    when ShotGrid's numbers (shot_info) do not say, or do not fit the
    clip. `info`: sg_head_in / sg_cut_in / sg_cut_out / sg_tail_out,
    sg_cut_duration."""
    def num(k):
        try:
            return int(info.get(k))
        except Exception:
            return None
    if not info or not count:
        return None
    head_in, cut_in = num("sg_head_in"), num("sg_cut_in")
    cut_out, tail_out = num("sg_cut_out"), num("sg_tail_out")
    dur = num("sg_cut_duration")
    if dur is None and cut_in is not None and cut_out is not None:
        dur = cut_out - cut_in + 1
    if not dur or dur <= 0 or dur > count:
        return None
    if dur == count:
        return (0, count), 0, 0                 # no handles on it
    heads = cut_in - head_in if None not in (cut_in, head_in) else None
    tails = tail_out - cut_out if None not in (tail_out, cut_out) else None
    if heads is None and tails is not None:
        heads = count - dur - tails
    if heads is None or heads < 0 or heads + dur > count:
        return None
    # (a clip longer or shorter at its tail than ShotGrid says is cut
    # by its head and the cut's length, which are what matter)
    return (heads, heads + dur), heads, count - heads - dur


def preview_movie_path(out_dir, code):
    """Where a result's review movie goes: beside its version folder
    (.../studio_toolbox/<code>.mov next to .../studio_toolbox/v003)."""
    out_dir = str(out_dir).rstrip("/")
    return os.path.join(os.path.dirname(out_dir), f"{code}.mov")


def _attach_movie(self, version_id, movie):
    """Put a review movie on a Version: uploaded, so ShotGrid plays it
    in the browser, and its path noted. Returns a sentence."""
    try:
        self.sg.update("Version", version_id, {"sg_path_to_movie": movie})
    except Exception:
        pass                                  # (a site without that field)
    try:
        self.sg.upload("Version", version_id, movie,
                       field_name="sg_uploaded_movie")
    except Exception as ex:
        raise TrackerError(f"the movie could not be uploaded ({ex})")
    return "uploaded to the Version for review"


ShotgunBackend.attach_movie = _attach_movie
FolderBackend.attach_movie = lambda self, version_id, movie: None


def backend(cfg=None, connection=None):
    """The backend the configuration calls for."""
    cfg = cfg or load_config()
    if connection is not None or uses_shotgrid(cfg):
        return ShotgunBackend(cfg, connection)
    return FolderBackend(cfg)


def holding_folder(storage, show):
    """The folder that really holds the show, when `storage` was set a
    level or two too deep -- the show's own folder, or its Settings
    folder, picked instead of the folder the show sits in. None when
    there is nothing to correct (or no way to tell)."""
    storage = os.path.abspath(os.path.expanduser(str(storage))).rstrip("/")
    if not show:
        return None
    p = storage
    for _ in range(3):
        if os.path.basename(p) == show and os.path.isdir(p):
            return os.path.dirname(p)
        p = os.path.dirname(p)
    return None


def validate_settings(cfg):
    """Settings checked before they are kept. Returns (cfg, errors,
    notes): `cfg` with what could be put right by itself put right
    (each said in `notes`), and `errors` -- {setting: sentence} for what
    must not be saved as it is."""
    cfg = dict(cfg)
    errors, notes = {}, []
    storage = str(cfg.get("storage") or "").strip()
    show = str(cfg.get("sg_project") or "").strip()
    cfg["sg_project"] = show
    if storage:
        storage = os.path.abspath(os.path.expanduser(storage)).rstrip("/") or "/"
        cfg["storage"] = storage
        if "/" in show or show in (".", ".."):
            errors["sg_project"] = ("Show is a name, not a path: the show's "
                                    "folder name inside the Shows folder.")
        elif show and not os.path.isdir(os.path.join(storage, show)):
            better = holding_folder(storage, show)
            if better:
                notes.append(
                    f"Shows folder corrected to {better} \u2014 it is the "
                    f"folder that HOLDS {show}, not {storage}.")
                cfg["storage"] = storage = better
            elif not os.path.isdir(storage):
                errors["storage"] = (f"Shows folder not found: {storage}. Is "
                                     "the storage mounted, or the path mistyped?")
            else:
                try:
                    there = sorted(d for d in os.listdir(storage)
                                   if os.path.isdir(os.path.join(storage, d))
                                   and not d.startswith("."))
                except Exception:
                    there = []
                near = [d for d in there if d.lower() == show.lower()]
                if near:
                    notes.append(f"Show corrected to \u201c{near[0]}\u201d "
                                 "(capitals matter in a folder's name).")
                    cfg["sg_project"] = near[0]
                else:
                    errors["sg_project"] = (
                        f"There is no folder \u201c{show}\u201d in {storage}. "
                        + ("In it: " + ", ".join(there[:10]) + "."
                           if there else "That folder is empty."))
        elif not os.path.isdir(storage):
            errors["storage"] = (f"Shows folder not found: {storage}. Is the "
                                 "storage mounted, or the path mistyped?")
    url = str(cfg.get("sg_url") or "").strip().rstrip("/")
    if url and not url.lower().startswith(("https://", "http://")):
        if "." in url and " " not in url:
            notes.append(f"Site address: https:// added in front of {url}.")
            url = "https://" + url
        else:
            errors["sg_url"] = ("Site address should look like "
                                "https://yourstudio.shotgrid.autodesk.com")
    cfg["sg_url"] = url
    probe = shot_context("SHOW", "SEQ", "SHOT", "task", beat="BEAT")
    for key in ("output_template", "work_template", "plate_template"):
        tpl = cfg.get(key) or DEFAULTS[key]
        try:
            fill(tpl, dict(cfg, storage="/x"), probe)
        except Exception:
            errors[key] = ("This folder pattern has a word in { } that is not "
                           "known. Known: {storage} {context} {project} "
                           "{sequence} {beat} {shot} {task} {version}")
            continue
        if "{storage}" not in tpl and not str(tpl).startswith("/"):
            errors[key] = "This folder pattern should start with {storage}."
    ss = cfg.get("show_settings") or DEFAULTS["show_settings"]
    if re.sub(r"\{(storage|project)\}", "", ss).count("{"):
        errors["show_settings"] = ("Only {storage} and {project} can be used "
                                   "in the show settings folder.")
    return cfg, errors, notes


def latest_workfile(cfg, ctx, be=None, ext=".stscript"):
    """The newest work file published at this level (show, sequence,
    beat or shot): {"path", "version", "notes", "from"} or None.
    ShotGrid is asked first; what it names has to be on this machine
    and inside this level's work folder (a beat's script is registered
    on its sequence, so the folder is what tells beats apart). Failing
    that the work folder itself is looked in: the highest _v###, else
    the file saved last."""
    folder = work_dir(cfg, ctx)
    inside = lambda p: os.path.dirname(os.path.abspath(p)) == os.path.abspath(folder)
    if uses_shotgrid(cfg) or be is not None:
        try:
            be = be or backend(cfg)
            for w in be.workfiles(ctx):
                if os.path.isfile(w["path"]) and inside(w["path"]):
                    return dict(w, **{"from": "ShotGrid"})
        except Exception:
            pass                            # the folder still answers
    try:
        names = [f for f in os.listdir(folder) if f.lower().endswith(ext)]
    except Exception:
        return None
    vers = []
    for f in names:
        m = re.search(r"_v(\d+)" + re.escape(ext) + "$", f, re.I)
        if m:
            vers.append((int(m.group(1)),
                         os.path.getmtime(os.path.join(folder, f)), f))
    if vers:
        v, _t, f = max(vers)
        return {"path": os.path.join(folder, f), "version": v, "notes": "",
                "from": "the work folder"}
    if names:
        f = max(names, key=lambda n: os.path.getmtime(os.path.join(folder, n)))
        return {"path": os.path.join(folder, f), "version": None, "notes": "",
                "from": "the work folder"}
    return None


def diagnose(cfg, connection=None):
    """Check the shots setup one step at a time, the way an artist
    would ask the questions. Returns [(state, sentence)], state True
    (fine), False (this is what is wrong; the checks stop at the first
    one that makes the rest pointless) or None (a note)."""
    out = []

    def add(state, text):
        out.append((state, text))
        return state

    show = str(cfg.get("sg_project") or "").strip()
    storage = str(cfg.get("storage") or "").strip()
    task = str(cfg.get("task") or "").strip()
    # -- the folders
    if not storage:
        add(None, "Shows folder: not set.")
    elif not os.path.isdir(storage):
        add(False, f"Shows folder: {storage} is not there (is the storage "
                   "mounted?).")
    else:
        fb = FolderBackend(cfg)
        add(True, f"Shows folder: {storage} \u2014 {len(fb._dirs(storage))} "
                  "folder(s) in it.")
        if show:
            base = os.path.join(storage, show)
            if not os.path.isdir(base):
                add(False, f"Show folder: {base} is not there.")
            else:
                seqs = fb.sequences(show)
                add(bool(seqs) or None,
                    f"Show folder: {base} \u2014 {len(seqs)} sequence "
                    "folder(s)" + (": " + ", ".join(seqs[:6]) if seqs else
                                   " (an empty show)") + ".")
    if not show:
        add(False, "Show: not set. It is the project's name in ShotGrid and "
                   "its folder name.")
    # -- ShotGrid: is it filled in at all?
    url, script, key = (cfg.get("sg_url"), cfg.get("sg_script"),
                        cfg.get("sg_key"))
    login = cfg.get("sg_login") and cfg.get("sg_password")
    if not (url or script or key or login) and connection is None:
        add(None, "ShotGrid: nothing filled in \u2014 the app works from the "
                  "folders only.")
        return out
    if connection is None:
        missing = [n for n, v in (("Site address", url),) if not v]
        if not login:
            missing += [n for n, v in (("Script name", script),
                                       ("Script key (ten clicks on the logo "
                                        "to see it)", key)) if not v]
        if missing:
            add(False, "ShotGrid: still to fill in \u2014 " + "; ".join(missing)
                + ".")
            return out
        if not str(url).lower().startswith(("https://", "http://")):
            add(False, f"Site address: \u201c{url}\u201d should start with "
                       "https://")
            return out
        import importlib.util
        if importlib.util.find_spec("shotgun_api3") is not None:
            add(True, "ShotGrid add-on: installed.")
        else:
            add(False, "ShotGrid add-on: not installed in this Python \u2014 "
                       "press \u201cInstall Python add-on\u201d.")
            return out
    be = ShotgunBackend(cfg, connection)
    # -- can we log in?
    try:
        projects = be.projects()
        add(True, "Log in: OK as "
                  + (f"script \u201c{script}\u201d" if script and key
                     else f"user \u201c{cfg.get('sg_login')}\u201d")
                  + f" at {url} \u2014 {len(projects)} project(s) visible.")
    except Exception as ex:
        text = str(ex)
        hint = ""
        low = text.lower()
        if "authenticate" in low or "script" in low and "key" in low:
            hint = (" The script name and key do not match what ShotGrid has "
                    "(Admin \u2192 Scripts).")
        elif "resolve" in low or "connect" in low or "timed out" in low:
            hint = " The site address may be wrong, or this Mac is offline / needs the VPN."
        add(False, f"Log in: failed \u2014 {text}.{hint}")
        return out
    if not show:
        return out
    # -- the show
    names = [p["name"] for p in projects]
    if show not in names:
        near = [n for n in names if n and n.lower() == show.lower()]
        add(False, f"Show: no ShotGrid project is called \u201c{show}\u201d. "
            + (f"Did you mean \u201c{near[0]}\u201d? (capitals matter) "
               if near else "")
            + "The script can see: " + (", ".join(sorted(n for n in names if n)[:12])
                                        or "none") + ".")
        return out
    add(True, f"Show: project \u201c{show}\u201d found.")
    # -- its shots
    try:
        shots = be.shots(show)
    except Exception as ex:
        add(False, f"Shots: could not be listed \u2014 {ex}")
        return out
    seqs = sorted({s["sequence"] for s in shots if s["sequence"]})
    loose = [s["shot"] for s in shots if not s["sequence"]]
    if not shots:
        add(None, "Shots: the project has none yet \u2014 the drop-downs stay "
                  "empty until it does.")
        return out
    add(bool(seqs), f"Shots: {len(shots)} in {len(seqs)} sequence(s)"
        + (": " + ", ".join(seqs[:6]) if seqs else "") + "."
        + (f" {len(loose)} shot(s) have no sequence set in ShotGrid and "
           "cannot be listed under one." if loose else ""))
    # -- beats
    try:
        bf = be.beat_field()
    except Exception:
        bf = None
    if bf:
        beats = sorted({s["beat"] for s in shots if s.get("beat")})
        add(bool(beats) or None,
            f"Beats: read from the Shot field \u201c{bf}\u201d \u2014 "
            + (f"{len(beats)} beat(s): " + ", ".join(beats[:6]) + "."
               if beats else "but no shot has a value in it yet."))
    else:
        add(None, "Beats: ShotGrid has no field called Beat on Shots, so "
                  "beats are looked for as folders. If the field has "
                  "another name, give it under More settings \u2192 Beat field.")
    # -- one publish, and is its file on this Mac?
    first = next((s for s in shots if s["sequence"]), shots[0])
    ctx = dict(first, task=task)
    try:
        pub = be.latest_publish(ctx)
    except Exception as ex:
        add(None, f"Publish: looking one up for {first['shot']} "
                  f"(task \u201c{task}\u201d) failed \u2014 {ex}")
        return out
    if not pub:
        add(None, f"Publish: {first['shot']} has nothing published"
            + (f" on task \u201c{task}\u201d" if task else "")
            + " \u2014 the Input will have nothing to read for it.")
    elif os.path.exists(pub["path"]):
        add(True, f"Publish: {first['shot']} \u2192 {pub['path']} is on this Mac.")
    else:
        add(False, f"Publish: {first['shot']} \u2192 {pub.get('raw_path') or pub['path']} "
                   "is NOT on this Mac. Mount the storage, or fill in the "
                   "path mapping under More settings (ShotGrid path \u2192 "
                   "is on this Mac).")
    return out


def resolve_input(cfg, ctx, be=None):
    """(path to read, publish dict) for a shot + task: its latest
    published file, as a path on this machine. Raises TrackerError with
    a sentence the artist can act on."""
    be = be or backend(cfg)
    pub = be.latest_publish(ctx)
    if not pub or not pub.get("path"):
        raise TrackerError(
            f"Nothing is published for {shot_label(ctx)}.")
    if not os.path.exists(pub["path"]):
        raise TrackerError(
            f"The publish for {shot_label(ctx)} points at {pub['path']}, "
            "which is not on this machine. Check the shared storage is "
            "mounted, or set the path mapping in Setup.")
    return pub["path"], pub
