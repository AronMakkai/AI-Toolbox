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
    "map_from": "",               # a path prefix as ShotGrid records it ...
    "map_to": "",                 # ... and what it is on this machine
    "output_template":
        "{storage}/{project}/{sequence}/{shot}/{task}/studio_toolbox/v{version:03d}",
    "work_template":
        "{storage}/{project}/{sequence}/{shot}/studio_toolbox/work",
    "plate_template":             # FolderBackend: where a task's publishes are
        "{storage}/{project}/{sequence}/{shot}/{task}",
    # ShotGrid / Flow Production Tracking
    "sg_url": "",                 # https://yourstudio.shotgrid.autodesk.com
    "sg_script": "",              # script name ...
    "sg_key": "",                 # ... and its application key
    "sg_login": "",               # or a personal login
    "sg_password": "",
    "sg_project": "",             # default project name
    "sg_publish_type": "",        # only publishes of this type (blank = any)
    "sg_publish": False,          # register outputs in ShotGrid
}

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


def load_config(path=None, site=None):
    cfg = dict(DEFAULTS)
    site = load_site() if site is None else site
    cfg.update(site)
    try:
        with open(path or CONFIG_PATH, encoding="utf-8") as fh:
            d = json.load(fh)
        if isinstance(d, dict):
            cfg.update({k: v for k, v in d.items() if k in DEFAULTS
                        and not (k in site and v in ("", None))})
    except Exception:
        pass
    return cfg


def save_config(cfg, path=None, site=None):
    path = path or CONFIG_PATH
    site = load_site() if site is None else site
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    for k in SECRET_KEYS:
        if site.get(k) and out.get(k) == site[k]:
            out[k] = ""               # the studio's key stays in one place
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

def shot_context(project, sequence, shot, task="", **ids):
    """{"project", "sequence", "shot", "task"} names, plus whatever ids
    the backend needs to find them again (project_id, shot_id, task_id)."""
    d = {"project": str(project or ""), "sequence": str(sequence or ""),
         "shot": str(shot or ""), "task": str(task or "")}
    d.update({k: v for k, v in ids.items() if v is not None})
    return d


def shot_label(ctx):
    if not ctx:
        return ""
    parts = [ctx.get("project"), ctx.get("sequence"), ctx.get("shot")]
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
            "shot": _safe(ctx.get("shot")),
            "task": _safe(ctx.get("task")) or "main",
            "version": 1}
    vals.update(extra)
    out = str(template).format(**vals)
    lead = "/" if out.startswith("/") else ""
    return lead + "/".join(p for p in out.split("/") if p)


def output_dir(cfg, ctx):
    """The folder a script's result goes to for this shot: the output
    template at the next free version."""
    tpl = cfg.get("output_template") or DEFAULTS["output_template"]
    if "{version" not in tpl:
        return fill(tpl, cfg, ctx)
    v = 1
    while os.path.exists(fill(tpl, cfg, ctx, version=v)):
        v += 1
    return fill(tpl, cfg, ctx, version=v)


def output_version(path):
    """The version number in an output folder's name (…/v007 -> 7)."""
    m = re.search(r"v(\d+)$", os.path.basename(str(path).rstrip("/")))
    return int(m.group(1)) if m else 1


def work_dir(cfg, ctx, fallback=None):
    """Where a shot's hand work is kept. With no shared storage set, it
    sits beside the shot's input (`fallback`, a path) instead."""
    if cfg.get("storage") and ctx and ctx.get("shot"):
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

    def shots(self, project):
        out = []
        base = os.path.join(self.root, project)
        for seq in self._dirs(base):
            for sh in self._dirs(os.path.join(base, seq)):
                out.append(shot_context(project, seq, sh))
        return out

    def tasks(self, ctx):
        base = os.path.join(self.root, ctx["project"], ctx["sequence"], ctx["shot"])
        return [{"name": d, "id": None} for d in self._dirs(base)
                if d != "studio_toolbox"]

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
                    "Press “Install ShotGrid library” in Setup "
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

    def shots(self, project):
        proj = self._project(project)
        rows = self._find(
            "Shot", [["project", "is", {"type": "Project", "id": proj["id"]}]],
            ["code", "sg_sequence", "sg_status_list"],
            order=[{"field_name": "code", "direction": "asc"}])
        return [shot_context(project, (r.get("sg_sequence") or {}).get("name", ""),
                             r.get("code"), shot_id=r["id"],
                             project_id=proj["id"]) for r in rows]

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

    def _task_entity(self, ctx):
        if ctx.get("task_id"):
            return {"type": "Task", "id": ctx["task_id"]}
        if not ctx.get("task"):
            return None
        rows = self._find("Task", [["entity", "is", self._shot_entity(ctx)],
                                   ["content", "is", ctx["task"]]], ["content"])
        if not rows:
            raise TrackerError(f"No task {ctx['task']!r} on {ctx['shot']!r}")
        ctx["task_id"] = rows[0]["id"]
        return {"type": "Task", "id": rows[0]["id"]}

    def latest_publish(self, ctx):
        """The newest Published File on the shot's task (highest version,
        then most recent), or None."""
        filters = [["entity", "is", self._shot_entity(ctx)]]
        task = self._task_entity(ctx)
        if task:
            filters.append(["task", "is", task])
        want = str(self.cfg.get("sg_publish_type") or "").strip()
        if want:
            filters.append(["published_file_type.PublishedFileType.code",
                            "is", want])
        rows = self._find(
            "PublishedFile", filters,
            ["code", "name", "path", "version_number", "created_at",
             "published_file_type"],
            order=[{"field_name": "version_number", "direction": "desc"},
                   {"field_name": "created_at", "direction": "desc"}],
            limit=1)
        if not rows:
            return None
        r = rows[0]
        raw = publish_local_path(self.cfg, r.get("path"))
        return {"name": r.get("code") or r.get("name"),
                "path": readable_input(raw), "raw_path": raw,
                "version": r.get("version_number"), "id": r["id"]}

    def publish(self, ctx, folder, name, version, description=""):
        """Register a finished output: a Version for review and a
        Published File other tools can pick up. Returns their ids."""
        shot = self._shot_entity(ctx)
        task = self._task_entity(ctx)
        proj = {"type": "Project", "id": ctx["project_id"]}
        code = f"{ctx['shot']}_{name}_v{int(version):03d}"
        frames = sorted(f for f in os.listdir(folder)
                        if os.path.splitext(f)[1].lower() in FRAME_EXTS)
        ext = os.path.splitext(frames[0])[1] if frames else ".exr"
        pattern = os.path.join(folder, f"{name}.%04d{ext}")
        try:
            data = {"project": proj, "code": code, "entity": shot,
                    "sg_path_to_frames": pattern, "description": description}
            if task:
                data["sg_task"] = task
            ver = self.sg.create("Version", data)
            pdata = {"project": proj, "code": code, "name": name,
                     "entity": shot, "version_number": int(version),
                     "path": {"local_path": pattern},
                     "description": description,
                     "version": {"type": "Version", "id": ver["id"]}}
            if task:
                pdata["task"] = task
            pub = self.sg.create("PublishedFile", pdata)
        except Exception as ex:
            raise TrackerError(f"ShotGrid publish failed: {ex}")
        return {"version_id": ver["id"], "publish_id": pub["id"], "code": code}


def backend(cfg=None, connection=None):
    """The backend the configuration calls for."""
    cfg = cfg or load_config()
    if connection is not None or uses_shotgrid(cfg):
        return ShotgunBackend(cfg, connection)
    return FolderBackend(cfg)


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
