"""Tests for shot_tracker.py and the shot side of node_graph.py
(the "studio-toolbox-nodes" branch).

    python test_shot_tracker.py

No ShotGrid site is contacted: ShotgunBackend is handed a fake
connection that answers the way shotgun_api3 does, and FolderBackend
reads a temporary folder tree.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import node_graph as ng  # noqa: E402
import shot_tracker as stk  # noqa: E402


def storage(shots=("sh010", "sh020"), versions=(1,)):
    """A shared-storage tree: SHOWA/sq01/<shot>/plate/v###/plate.####.exr"""
    root = tempfile.mkdtemp()
    for sh in shots:
        for v in versions:
            d = os.path.join(root, "SHOWA", "sq01", sh, "plate", f"v{v:03d}")
            os.makedirs(d)
            for i in (1, 2, 3):
                with open(os.path.join(d, f"plate.{i:04d}.exr"), "w") as fh:
                    fh.write(f"{sh}:v{v}:{i}")
    return root


def first_frame(folder):
    return os.path.join(folder, ng.frame_files(folder)[0])


class FakeSG:
    """shotgun_api3.Shotgun, as far as ShotgunBackend uses it."""
    def __init__(self, root):
        self.root = root
        self.created = []
        self.queries = []

    def find(self, entity, filters, fields, order=None, limit=0):
        self.queries.append((entity, filters, limit))
        if entity == "Project":
            rows = [{"type": "Project", "id": 7, "name": "SHOWA"}]
            want = [f[2] for f in filters if f[0] == "name"]
            return [r for r in rows if not want or r["name"] in want]
        if entity == "Shot":
            rows = [{"type": "Shot", "id": 101, "code": "sh010",
                     "sg_sequence": {"type": "Sequence", "id": 1, "name": "sq01"}},
                    {"type": "Shot", "id": 102, "code": "sh020",
                     "sg_sequence": {"type": "Sequence", "id": 1, "name": "sq01"}}]
            want = [f[2] for f in filters if f[0] == "code"]
            return [r for r in rows if not want or r["code"] in want]
        if entity == "Task":
            rows = [{"type": "Task", "id": 501, "content": "comp"},
                    {"type": "Task", "id": 502, "content": "plate"}]
            want = [f[2] for f in filters if f[0] == "content"]
            return [r for r in rows if not want or r["content"] in want]
        if entity == "PublishedFile":
            shot = [f[2] for f in filters if f[0] == "entity"][0]["id"]
            code = {101: "sh010", 102: "sh020"}[shot]
            task = [f[2]["id"] for f in filters if f[0] == "task"]
            if task and task[0] != 502:
                return []
            return [{"type": "PublishedFile", "id": 900 + shot,
                     "code": f"{code}_plate_v002", "version_number": 2,
                     "path": {"local_path": f"/mnt/projects/SHOWA/sq01/{code}"
                                            "/plate/v002/plate.%04d.exr"}}]
        return []

    def create(self, entity, data):
        row = dict(data, type=entity, id=len(self.created) + 1)
        self.created.append(row)
        return row


class TestConfigAndTemplates(unittest.TestCase):
    def test_config_roundtrip_keeps_only_known_keys(self):
        tmp = os.path.join(tempfile.mkdtemp(), "t.json")
        cfg = stk.load_config(tmp)
        self.assertEqual(cfg["storage"], "")
        cfg.update(storage="/Volumes/projects", sg_url="https://x.shotgrid.autodesk.com",
                   sg_script="toolbox", sg_key="secret", junk="no")
        stk.save_config(cfg, tmp)
        self.assertNotIn("junk", json.load(open(tmp)))
        self.assertEqual(stk.load_config(tmp)["sg_key"], "secret")
        self.assertEqual(oct(os.stat(tmp).st_mode & 0o777), "0o600")   # holds a key
        self.assertTrue(stk.uses_shotgrid(stk.load_config(tmp)))
        self.assertFalse(stk.uses_shotgrid({"sg_url": "https://x", "sg_script": "a"}))
        self.assertTrue(stk.uses_shotgrid({"sg_url": "u", "sg_login": "a", "sg_password": "b"}))

    def test_output_and_work_paths_come_from_the_templates(self):
        root = storage()
        cfg = dict(stk.DEFAULTS, storage=root)
        ctx = stk.shot_context("SHOWA", "sq01", "sh010", "comp")
        out = stk.output_dir(cfg, ctx)
        # read from one task (comp), written under the output task
        self.assertEqual(out, os.path.join(root, "SHOWA/sq01/sh010/expansion/v001"))
        self.assertEqual(stk.output_dir(dict(cfg, out_task=""), ctx),
                         os.path.join(root, "SHOWA/sq01/sh010/comp/v001"))
        self.assertEqual(stk.out_context(cfg, dict(ctx, task_id=7)),
                         dict(ctx, task="Expansion"))
        os.makedirs(out)
        self.assertTrue(stk.output_dir(cfg, ctx).endswith("v002"))     # next free
        self.assertEqual(stk.output_version(out), 1)
        self.assertEqual(stk.work_file(cfg, ctx, "n3", "fixframes"),
                         os.path.join(root, "SHOWA/sq01/sh010/studio_toolbox/work/fixframes_n3"))
        # No shared storage: the work sits beside the input instead.
        self.assertEqual(stk.work_file(dict(stk.DEFAULTS), {}, "n3", "paint",
                                       fallback="/jobs/sh010/plate"),
                         "/jobs/sh010/studio_toolbox_work/paint_n3")
        self.assertIsNone(stk.work_file(dict(stk.DEFAULTS), {}, "n3", "paint"))
        # A project without sequences leaves no hole in the path.
        flat = stk.shot_context("SHOWA", "", "sh010", "comp")
        self.assertNotIn("//", stk.output_dir(cfg, flat))
        self.assertEqual(stk.shot_label(ctx), "SHOWA / sq01 / sh010  ·  comp")
        self.assertEqual(stk.parse_shot("SHOWA/sq01/sh010", "comp"), ctx)
        with self.assertRaises(ValueError):
            stk.parse_shot("sh010")

    def test_published_paths_are_mapped_and_made_readable(self):
        cfg = dict(stk.DEFAULTS, map_from="/mnt/projects", map_to="/Volumes/projects")
        self.assertEqual(stk.map_path(cfg, "/mnt/projects/a/b.exr"), "/Volumes/projects/a/b.exr")
        self.assertEqual(stk.map_path(cfg, "/other/a.exr"), "/other/a.exr")
        self.assertEqual(stk.publish_local_path(cfg, {"local_path": "/mnt/projects/a/p.%04d.exr"}),
                         "/Volumes/projects/a/p.%04d.exr")
        self.assertEqual(stk.publish_local_path(cfg, {"url": "file:///x/y%20z/p.mov"}), "/x/y z/p.mov")
        self.assertEqual(stk.readable_input("/a/plate.%04d.exr"), "/a")
        self.assertEqual(stk.readable_input("/a/plate.####.exr"), "/a")
        self.assertEqual(stk.readable_input("/a/plate.1001.exr"), "/a")
        self.assertEqual(stk.readable_input("/a/shot.mov"), "/a/shot.mov")
        root = storage(versions=(1, 2, 10))
        base = os.path.join(root, "SHOWA/sq01/sh010/plate")
        self.assertEqual(stk.readable_input(base), os.path.join(base, "v010"))


class TestFolderBackend(unittest.TestCase):
    def test_shots_tasks_and_latest_publish_off_the_folders(self):
        root = storage(versions=(1, 2))
        cfg = dict(stk.DEFAULTS, storage=root)
        be = stk.backend(cfg)
        self.assertIsInstance(be, stk.FolderBackend)
        self.assertIn("1 project", be.test())
        self.assertEqual([p["name"] for p in be.projects()], ["SHOWA"])
        shots = be.shots("SHOWA")
        self.assertEqual([(s["sequence"], s["shot"]) for s in shots],
                         [("sq01", "sh010"), ("sq01", "sh020")])
        ctx = dict(shots[1], task="plate")
        self.assertEqual([t["name"] for t in be.tasks(ctx)], ["plate"])
        path, pub = stk.resolve_input(cfg, ctx)
        self.assertEqual(path, os.path.join(root, "SHOWA/sq01/sh020/plate/v002"))
        self.assertEqual(pub["version"], 2)
        with self.assertRaises(stk.TrackerError) as cm:
            stk.resolve_input(cfg, dict(ctx, task="comp"))
        self.assertIn("Nothing is published", str(cm.exception))
        with self.assertRaises(stk.TrackerError):
            stk.FolderBackend(dict(stk.DEFAULTS)).test()


class TestShotgunBackend(unittest.TestCase):
    def _be(self, root, **cfg):
        c = dict(stk.DEFAULTS, storage=root, sg_url="https://x", sg_script="s",
                 sg_key="k", map_from="/mnt/projects", map_to=root, **cfg)
        sg = FakeSG(root)
        return stk.backend(c, connection=sg), sg, c

    def test_latest_publish_for_a_shot_and_task_is_what_gets_read(self):
        root = storage(versions=(1, 2))
        be, sg, cfg = self._be(root)
        self.assertIsInstance(be, stk.ShotgunBackend)
        self.assertEqual([p["name"] for p in be.projects()], ["SHOWA"])
        shots = be.shots("SHOWA")
        self.assertEqual([(s["sequence"], s["shot"], s["shot_id"]) for s in shots],
                         [("sq01", "sh010", 101), ("sq01", "sh020", 102)])
        ctx = dict(shots[0], task="plate")
        self.assertEqual([t["name"] for t in be.tasks(ctx)], ["comp", "plate"])
        path, pub = stk.resolve_input(cfg, ctx, be)
        # ShotGrid's /mnt/projects/... path, mapped onto this machine,
        # and the frame pattern turned into the folder to read.
        self.assertEqual(path, os.path.join(root, "SHOWA/sq01/sh010/plate/v002"))
        self.assertEqual((pub["version"], pub["name"]), (2, "sh010_plate_v002"))
        q = [x for x in sg.queries if x[0] == "PublishedFile"][0]
        self.assertIn(["task", "is", {"type": "Task", "id": 502}], q[1])
        self.assertEqual(q[2], 40)              # the newest of each kind (see TestTheShotNotItsSource)
        with self.assertRaises(stk.TrackerError):
            stk.resolve_input(cfg, dict(shots[0], task="comp"), be)  # nothing published

    def test_a_publish_that_is_not_on_this_machine_says_so(self):
        root = storage()
        be, _sg, cfg = self._be(root)
        cfg["map_to"] = "/nowhere"
        with self.assertRaises(stk.TrackerError) as cm:
            stk.resolve_input(cfg, stk.shot_context("SHOWA", "sq01", "sh010", "plate"), be)
        self.assertIn("path mapping in Setup", str(cm.exception))

    def test_publish_creates_a_version_and_a_published_file(self):
        root = storage()
        be, sg, _cfg = self._be(root)
        out = os.path.join(root, "out", "v003")
        os.makedirs(out)
        open(os.path.join(out, "StudioToolbox.0001.exr"), "w").close()
        ctx = stk.shot_context("SHOWA", "sq01", "sh010", "plate")
        r = be.publish(ctx, out, "StudioToolbox", 3, "a script")
        self.assertEqual(r["code"], "sh010_StudioToolbox_v003")
        # Published under the Expansion task -- made on the shot, as it
        # was not there -- whatever task the shot was read from.
        task, ver, kind, pub = sg.created
        self.assertEqual((kind["type"], kind["code"]),
                         ("PublishedFileType", "Expansion EXR"))
        self.assertEqual(pub["published_file_type"]["id"], kind["id"])
        self.assertEqual((task["type"], task["content"], task["entity"]),
                         ("Task", "Expansion", {"type": "Shot", "id": 101}))
        self.assertEqual((ver["type"], pub["type"]), ("Version", "PublishedFile"))
        self.assertEqual(ver["entity"], {"type": "Shot", "id": 101})
        self.assertEqual(ver["sg_task"]["id"], task["id"])
        self.assertEqual(pub["task"]["id"], task["id"])
        self.assertEqual(r["task"], "Expansion")
        self.assertTrue(ver["sg_path_to_frames"].endswith("v003/StudioToolbox.%04d.exr"))
        self.assertEqual(pub["version_number"], 3)
        self.assertEqual(pub["version"], {"type": "Version", "id": ver["id"]})

    def _out(self, root):
        out = os.path.join(root, "out", "v003")
        os.makedirs(out)
        open(os.path.join(out, "StudioToolbox.0001.exr"), "w").close()
        return out

    def test_a_path_outside_shotgrids_storages_is_published_as_a_link(self):
        """ShotGrid refuses a local path outside its Local File
        Storages; the publish is then made with the path as a link."""
        root = storage()
        be, sg, _cfg = self._be(root)
        plain = sg.create

        def picky(entity, data):
            if entity == "PublishedFile" and "local_path" in data["path"]:
                raise RuntimeError("path is not in any local storage")
            return plain(entity, data)
        sg.create = picky
        r = be.publish(stk.shot_context("SHOWA", "sq01", "sh010", "plate"),
                       self._out(root), "StudioToolbox", 3)
        pub = sg.created[-1]
        self.assertEqual(pub["type"], "PublishedFile")
        self.assertTrue(pub["path"]["url"].startswith("file://"))
        self.assertTrue(r["publish_id"])
        self.assertIn("Local File Storage", r["warning"])

    def test_a_refused_published_file_still_reports_the_version(self):
        root = storage()
        be, sg, _cfg = self._be(root)
        plain = sg.create

        def no_pub(entity, data):
            if entity == "PublishedFile":
                raise RuntimeError("no permission")
            return plain(entity, data)
        sg.create = no_pub
        r = be.publish(stk.shot_context("SHOWA", "sq01", "sh010", "plate"),
                       self._out(root), "StudioToolbox", 3)
        self.assertTrue(r["version_id"])
        self.assertIsNone(r["publish_id"])
        self.assertIn("refused", r["warning"])

    def test_the_review_movie_goes_beside_the_version_and_onto_it(self):
        self.assertEqual(
            stk.preview_movie_path("/p/sh010/Expansion/studio_toolbox/v003/",
                                   "sh010_StudioToolbox_v003"),
            "/p/sh010/Expansion/studio_toolbox/sh010_StudioToolbox_v003.mov")
        root = storage()
        be, sg, _cfg = self._be(root)
        calls = []
        sg.update = lambda e, i, d: calls.append(("update", e, i, d))
        sg.upload = lambda e, i, p, field_name=None: calls.append(
            ("upload", e, i, p, field_name))
        said = be.attach_movie(41, "/x/a.mov")
        self.assertIn("uploaded", said)
        self.assertEqual(calls[0], ("update", "Version", 41,
                                    {"sg_path_to_movie": "/x/a.mov"}))
        self.assertEqual(calls[1], ("upload", "Version", 41, "/x/a.mov",
                                    "sg_uploaded_movie"))

        def refuse(*a, **k):
            raise RuntimeError("too big")
        sg.upload = refuse
        with self.assertRaises(stk.TrackerError):
            be.attach_movie(41, "/x/a.mov")
        self.assertIsNone(stk.FolderBackend({"storage": root}).attach_movie(
            1, "/x/a.mov"))

    def test_the_cut_is_found_inside_a_clip_with_handles(self):
        info = {"sg_head_in": 993, "sg_cut_in": 1001, "sg_cut_out": 1048,
                "sg_tail_out": 1056, "sg_cut_duration": 48}
        self.assertEqual(stk.cut_span(info, 64), ((8, 56), 8, 8))
        # the clip is the cut already: nothing to leave out
        self.assertEqual(stk.cut_span(info, 48), ((0, 48), 0, 0))
        # a tail shorter than ShotGrid says: the head and the length decide
        self.assertEqual(stk.cut_span(info, 60), ((8, 56), 8, 4))
        # no duration field: cut out - cut in + 1
        short = {k: v for k, v in info.items() if k != "sg_cut_duration"}
        self.assertEqual(stk.cut_span(short, 64)[0], (8, 56))
        # only the tail is known
        self.assertEqual(stk.cut_span(
            {"sg_cut_in": 1001, "sg_cut_out": 1048, "sg_tail_out": 1056},
            64)[0], (8, 56))

    def test_no_cut_is_guessed(self):
        self.assertIsNone(stk.cut_span({}, 64))
        self.assertIsNone(stk.cut_span({"sg_cut_in": 1001}, 64))
        info = {"sg_head_in": 993, "sg_cut_in": 1001, "sg_cut_out": 1048,
                "sg_tail_out": 1056}
        self.assertIsNone(stk.cut_span(info, 40))     # shorter than the cut
        self.assertIsNone(stk.cut_span(info, 0))
        self.assertIsNone(stk.cut_span(                # the head is not known
            {"sg_cut_in": 1001, "sg_cut_out": 1048}, 64))

    # ── the publish, as the show asks for it ─────────────────────────
    def _frames(self, root, first=951, n=5, base="SH0120_expansion_v001"):
        out = os.path.join(root, "SHOWA", "sq01", "sh010", "expansion", "v001")
        os.makedirs(out)
        for i in range(n):
            open(os.path.join(out, f"{base}.{first + i:04d}.exr"), "w").close()
        return out

    def test_a_shots_result_is_named_and_placed_by_the_shows_pattern(self):
        cfg = dict(stk.DEFAULTS, storage="/st")
        ctx = stk.shot_context("MOMR", "Go-Kart", "SH0120", "Generation",
                               beat="Ending")
        self.assertEqual(stk.output_dir(cfg, ctx),
                         "/st/MOMR/Go-Kart/SH0120/expansion/v001")   # no beat
        self.assertEqual(stk.output_name(cfg, ctx, 1), "SH0120_expansion_v001")
        self.assertEqual(stk.output_name(cfg, ctx, 12), "SH0120_expansion_v012")
        # a beat or a sequence has no shot to be named after
        self.assertIsNone(stk.output_name(
            cfg, stk.shot_context("MOMR", "Go-Kart", None, "Generation"), 1))
        self.assertEqual(
            stk.output_dir(cfg, stk.shot_context("MOMR", "Go-Kart", None,
                                                 "Generation", beat="Ending")),
            "/st/MOMR/Go-Kart/Ending/expansion/v001")

    def test_the_frame_range_is_read_from_the_folder(self):
        root = storage()
        out = self._frames(root, 951, 177)
        pat, first, last, count = stk.frames_pattern(out)
        self.assertTrue(pat.endswith("v001/SH0120_expansion_v001.%04d.exr"))
        self.assertEqual((first, last, count), (951, 1127, 177))

    def test_the_version_carries_the_range_and_the_publish_its_type(self):
        root = storage()
        be, sg, _cfg = self._be(root)
        sg.updates = []
        sg.update = lambda e, i, d: sg.updates.append((e, i, d))
        out = self._frames(root, 951, 5)
        r = be.publish(stk.shot_context("SHOWA", "sq01", "sh010", "Generation"),
                       out, "ignored", 1, code="sh010_expansion_v001",
                       upstream=[{"id": 77, "entity": "PublishedFile"},
                                 {"id": 55, "entity": "PublishedFile"},
                                 {"id": 9, "entity": "Version"}, None])
        ver = [c for c in sg.created if c["type"] == "Version"][0]
        pub = [c for c in sg.created if c["type"] == "PublishedFile"][0]
        self.assertEqual(ver["code"], "sh010_expansion_v001")
        self.assertEqual((ver["sg_first_frame"], ver["sg_last_frame"],
                          ver["frame_count"], ver["frame_range"]),
                         (951, 955, 5, "951-955"))
        self.assertTrue(ver["sg_path_to_frames"].endswith(
            "sh010_expansion_v001.%04d.exr") or ver["sg_path_to_frames"].endswith(
            "SH0120_expansion_v001.%04d.exr"))
        self.assertEqual(pub["code"], "sh010_expansion_v001")
        self.assertEqual(pub["name"], "sh010_expansion")
        # linked to the work file and the Generation (a Version is not
        # a Published File: it cannot be an upstream publish)
        self.assertEqual(pub["upstream_published_files"],
                         [{"type": "PublishedFile", "id": 77},
                          {"type": "PublishedFile", "id": 55}])
        self.assertEqual((r["first"], r["last"]), (951, 955))
        # the shot's "latest" field points at it
        self.assertIn(("Shot", 101, {"sg_latest_expansion":
                                     {"type": "PublishedFile",
                                      "id": r["publish_id"]}}), sg.updates)
        self.assertTrue(any("sg_latest_expansion" in n for n in r["notes"]))

    def test_a_task_not_yet_started_goes_in_progress(self):
        root = storage()
        be, sg, _cfg = self._be(root)
        sg.updates = []
        sg.update = lambda e, i, d: sg.updates.append((e, i, d))
        find = sg.find
        status = {"v": "wtg"}

        def with_status(entity, filters, fields, order=None, limit=0):
            if entity == "Task" and "sg_status_list" in fields:
                return [{"type": "Task", "id": filters[0][2],
                         "sg_status_list": status["v"]}]
            return find(entity, filters, fields, order=order, limit=limit)
        sg.find = with_status
        ctx = stk.shot_context("SHOWA", "sq01", "sh010", "Generation")
        r = be.publish(ctx, self._frames(root), "x", 1)
        self.assertTrue(any(e == "Task" and d == {"sg_status_list": "ip"}
                            for e, _i, d in sg.updates))
        self.assertIn("the task is now In Progress", r["notes"])
        # one that is already under way (or approved) is left as it is
        sg.updates.clear()
        status["v"] = "apr"
        be.publish(dict(ctx), self._out(root), "x", 2)
        self.assertFalse(any(e == "Task" for e, _i, d in sg.updates))

    def test_what_the_site_refuses_is_noted_not_fatal(self):
        """No frame-range fields, no upstream field, no "latest" field,
        no update call: the Version and the Published File are still
        made, and the notes say what was left out."""
        root = storage()
        be, sg, _cfg = self._be(root)
        plain = sg.create

        def strict(entity, data):
            if entity == "Version" and "sg_first_frame" in data:
                raise RuntimeError("no field sg_first_frame")
            if entity == "PublishedFile" and "upstream_published_files" in data:
                raise RuntimeError("no field upstream_published_files")
            return plain(entity, data)
        sg.create = strict
        r = be.publish(stk.shot_context("SHOWA", "sq01", "sh010", "Generation"),
                       self._frames(root), "x", 1,
                       upstream=[{"id": 77, "entity": "PublishedFile"}])
        self.assertTrue(r["version_id"] and r["publish_id"])
        notes = " | ".join(r["notes"])
        self.assertIn("frame range was not taken", notes)
        self.assertIn("not linked", notes)
        self.assertIn("was not", notes)                # task / latest field

    def test_an_earlier_versions_templates_in_a_shared_file_do_not_stick(self):
        old = stk.OLD_DEFAULTS["output_template"]
        self.assertIsInstance(old, tuple)
        for tpl in old:
            self.assertTrue(stk.is_old_default("output_template", tpl))
            cfg = stk.load_config(os.path.join(tempfile.mkdtemp(), "none.json"),
                                  site={}, show={"output_template": tpl})
            self.assertEqual(cfg["output_template"],
                             stk.DEFAULTS["output_template"])
        mine = "{storage}/{project}/out/v{version:03d}"
        cfg = stk.load_config(os.path.join(tempfile.mkdtemp(), "none.json"),
                              site={}, show={"output_template": mine})
        self.assertEqual(cfg["output_template"], mine)

    def test_a_missing_library_is_explained(self):
        be = stk.ShotgunBackend(dict(stk.DEFAULTS, sg_url="https://x",
                                     sg_script="s", sg_key="k"))
        import unittest.mock as um
        with um.patch.dict(sys.modules, {"shotgun_api3": None}):
            with self.assertRaises(stk.TrackerError) as cm:
                be.projects()
        self.assertIn("pip install shotgun-api3", str(cm.exception))


class RunApp:
    """The App members run_script and the hand-work nodes touch; the
    modules write stand-in frames."""
    _PIPELINE_WAIT_MORE = object()

    def __init__(self, tmp):
        self.tmp, self._pipeline_state, self._pipeline_active = tmp, None, False
        self.pending, self.logs, self.launched = [], [], []
        self.ff_input, self.ff_faults, self.fixed = None, [], []
        self.sm_frames, self.sm_edits, self._sm_running = [], {}, False
        self.painted = []
        self.sam_frames, self.sam_objects, self.sam_active_obj = [], [], 0
        self.sam_ran, self._sam_busy = [], False
        self.sam_text_var = type("V", (), {"v": "", "get": lambda s: s.v,
                                           "set": lambda s, x: setattr(s, "v", x)})()

    def after(self, _ms, fn=None):
        self.pending.append(fn)

    def drain(self):
        import time
        for _ in range(400):
            while self.pending:
                self.pending.pop(0)()
            if self._pipeline_state is None:
                return
            time.sleep(0.01)

    def _pipeline_log(self, m):
        self.logs.append(m)

    def _project_restore_vars(self, v):
        pass

    def _pipeline_state_apply(self, k, d):
        pass

    def _adw_output_root(self, folder):
        return os.path.join(os.path.dirname(folder), "ADW")

    def _write(self, out, tag, src):
        os.makedirs(out, exist_ok=True)
        for f in sorted(os.listdir(src)):
            if f.endswith(".exr"):
                with open(os.path.join(out, f), "w") as fh:
                    fh.write(tag)
        return out

    def _pipeline_launch(self, key, cur, st):
        self.launched.append((key, cur))
        out = os.path.join(self._adw_output_root(cur), f"{key}_v01")
        st["busy"] = lambda: False
        st["result"] = lambda: self._write(out, key, cur)
        return None

    # Fix Missing Frames
    def _ff_accept(self, p):
        self.ff_input = p

    def _pipeline_ff_after_scan(self, folder):
        if not self.ff_faults:
            return folder
        self.fixed.append(list(self.ff_faults))
        out = os.path.join(os.path.dirname(folder), "FF_" + os.path.basename(folder))
        st = self._pipeline_state
        st["busy"] = lambda: False
        st["result"] = lambda: self._write(out, "fixed", folder)
        return self._PIPELINE_WAIT_MORE

    # Paint Studio
    def _smudge_load_folder(self, d):
        self.sm_folder, self.sm_frames, self.sm_edits = d, sorted(os.listdir(d)), {}

    def _smudge_run(self):
        self.painted.append(sorted(self.sm_edits))
        self._write(os.path.join(self._adw_output_root(self.sm_folder), "ADW-Paint_v01"),
                    "painted", self.sm_folder)
        self._sm_running = True
        self.pending.append(lambda: setattr(self, "_sm_running", False))

    # SAM 3
    def _sam_load_folder(self, d):
        self.sam_folder, self.sam_frames = d, sorted(os.listdir(d))

    def _sam_is_running(self):
        return self._sam_busy

    def _sam_run(self):
        self.sam_ran.append((self.sam_text_var.get(),
                             [(o.get("name"), list(o["points"]), o.get("bbox"))
                              for o in self.sam_objects]))
        self._write(os.path.join(self._adw_output_root(self.sam_folder), "SAM_EXR"),
                    "matte", self.sam_folder)
        self._sam_busy = True
        self.pending.append(lambda: setattr(self, "_sam_busy", False))

    def _pipeline_newest(self, root, prefix):
        d = os.path.join(root, prefix + "_v01")
        return d if os.path.isdir(d) else None

    def _ff_read_frame(self, p):
        return open(p).read()

    def _organic_write_layered(self, dst, src, rgb, half=True, layer=None):
        with open(dst, "w") as fh:
            fh.write(open(src).read() + f"+{layer}")
        return dst


class TestShotsThroughAScript(unittest.TestCase):
    def _script(self, *types):
        s = ng.new_script("t")
        prev, ids = "n1", []
        for t in types:
            prev = ng.insert_after(s, prev, t)["id"]
            ids.append(prev)
        return s, ids

    def _run(self, s, app, **kw):
        done = []
        ng.run_script(app, s, on_done=lambda ok, o: done.append((ok, o)), **kw)
        app.drain()
        return done[0]

    def test_a_shot_reads_its_latest_publish_and_writes_to_its_folder(self):
        root = storage(versions=(1, 2))
        cfg = dict(stk.DEFAULTS, storage=root)
        s, _ = self._script("upscale")
        self.assertNotIn("shot", json.dumps(s))                 # the script holds no shot
        for sh in ("sh010", "sh020"):
            ctx = stk.shot_context("SHOWA", "sq01", sh, "plate")
            app = RunApp(root)
            ok, out = self._run(s, app, shot=ctx, cfg=cfg)
            self.assertTrue(ok, app.logs)
            self.assertEqual(app.launched[0][1],
                             os.path.join(root, "SHOWA/sq01", sh, "plate/v002"))
            self.assertEqual(out["n2"], os.path.join(
                root, "SHOWA/sq01", sh, "expansion/v001"))
            self.assertEqual(len(ng.frame_files(out["n2"])), 3)
        # The plates are untouched and no working folder is left behind.
        self.assertEqual(sorted(os.listdir(os.path.join(root, "SHOWA/sq01/sh010/plate"))),
                         ["v001", "v002"])

    def test_a_shot_with_nothing_published_is_refused_with_the_reason(self):
        root = storage()
        cfg = dict(stk.DEFAULTS, storage=root)
        s, _ = self._script("upscale")
        with self.assertRaises(stk.TrackerError):
            ng.run_script(RunApp(root), s, cfg=cfg,
                          shot=stk.shot_context("SHOWA", "sq01", "sh010", "comp"))

    def test_a_file_chosen_by_hand_stands_but_the_shot_still_owns_the_output(self):
        root = storage(versions=(1, 2))
        cfg = dict(stk.DEFAULTS, storage=root)
        s, _ = self._script("upscale")
        ctx = stk.shot_context("SHOWA", "sq01", "sh010", "plate")
        v1 = os.path.join(root, "SHOWA/sq01/sh010/plate/v001")
        ng.the(s, "input").update(shot=ctx, path=v1, manual=True)
        app = RunApp(root)
        ok, out = self._run(s, app, cfg=cfg)
        self.assertEqual(app.launched[0][1], v1)                # not swapped for v002
        self.assertIn("/sh010/expansion/v001", out["n2"])
        # Not manual: the latest publish is looked up at run time.
        ng.the(s, "input").pop("manual")
        app = RunApp(root)
        self._run(s, app, cfg=cfg)
        self.assertTrue(app.launched[0][1].endswith("v002"))

    def test_fix_frames_uses_a_shots_saved_markers_and_scans_the_rest(self):
        root = storage()
        cfg = dict(stk.DEFAULTS, storage=root)
        s, (fix,) = self._script("fixframes")
        a = stk.shot_context("SHOWA", "sq01", "sh010", "plate")
        b = stk.shot_context("SHOWA", "sq01", "sh020", "plate")
        marks = [{"kind": "held", "first": 1, "last": 1}]
        folder = stk.work_file(cfg, a, fix, "fixframes")
        ng.save_ff_work(folder, marks, 3)
        self.assertTrue(ng.has_work(folder))
        self.assertEqual(ng.load_ff_work(folder), marks)
        app = RunApp(root)
        ok, _out = self._run(s, app, shot=a, cfg=cfg)
        self.assertTrue(ok, app.logs)
        self.assertEqual(app.fixed, [marks])                    # the saved ones, no scan
        self.assertEqual(app.launched, [])
        self.assertTrue(any("saved markers" in m for m in app.logs))
        app = RunApp(root)
        self._run(s, app, shot=b, cfg=cfg)                      # no work file
        self.assertEqual([k for k, _c in app.launched], ["fixframes"])   # the module's own scan
        self.assertEqual(app.fixed, [])
        # Markers all cleared by hand = "nothing here is a fault": pass through.
        ng.save_ff_work(folder, [], 3)
        app = RunApp(root)
        ok, out = self._run(s, app, shot=a, cfg=cfg)
        self.assertTrue(ok)
        self.assertEqual((app.fixed, app.launched), ([], []))

    def test_paint_renders_a_shots_saved_strokes_and_passes_others_through(self):
        import numpy as np
        root = storage()
        cfg = dict(stk.DEFAULTS, storage=root)
        s, (paint,) = self._script("smudge")
        a = stk.shot_context("SHOWA", "sq01", "sh010", "plate")
        b = stk.shot_context("SHOWA", "sq01", "sh020", "plate")
        img = np.random.default_rng(1).random((4, 6, 3)).astype(np.float32)
        mask = np.ones((4, 6), np.float32)
        edits = {1: (img, mask), 2: (None, mask)}
        folder = stk.work_file(cfg, a, paint, "paint")
        ng.save_paint_work(folder, edits, 3)
        back = ng.load_paint_work(folder)
        self.assertEqual(sorted(back), [1])                     # only painted frames
        np.testing.assert_array_equal(back[1][0], img)          # exactly, not 8-bit
        np.testing.assert_array_equal(back[1][1], mask)
        self.assertEqual(ng.paint_signature(back), ng.paint_signature(edits))
        img2 = img.copy(); img2[0, 0, 0] += 0.5                 # painted in place
        self.assertNotEqual(ng.paint_signature({1: (img2, mask)}),
                            ng.paint_signature(edits))
        app = RunApp(root)
        ok, out = self._run(s, app, shot=a, cfg=cfg)
        self.assertTrue(ok, app.logs)
        self.assertEqual(app.painted, [[1]])
        self.assertEqual(open(first_frame(out["n2"])).read(),
                         "painted")
        app = RunApp(root)
        ok, out = self._run(s, app, shot=b, cfg=cfg)            # nothing saved for sh020
        self.assertTrue(ok, app.logs)
        self.assertEqual(app.painted, [])
        self.assertTrue(any("pass through" in m for m in app.logs))
        self.assertEqual(open(first_frame(out["n2"])).read(),
                         "sh020:v1:1")                          # the plate, as it was
        self.assertEqual(ng.SHOT_SPECIFIC, {"smudge": "paint", "fixframes": "fixframes",
                                            "samshot": "sam"})

    def test_sam3_runs_a_shots_saved_prompts_and_passes_others_through(self):
        root = storage()
        cfg = dict(stk.DEFAULTS, storage=root)
        s, (sam,) = self._script("samshot")
        self.assertNotIn("points", json.dumps(s))               # never in the script
        a = stk.shot_context("SHOWA", "sq01", "sh010", "plate")
        b = stk.shot_context("SHOWA", "sq01", "sh020", "plate")
        objs = [{"name": "Car", "points": [(10.0, 20.0, 1), (5.0, 6.0, 0)],
                 "bbox": (1.0, 2.0, 30.0, 40.0), "text_prompt": "car",
                 "threshold": 0.4, "_preview_orig": object()},
                {"name": "Sky", "points": [], "bbox": None, "text_prompt": "sky"}]
        folder = stk.work_file(cfg, a, sam, "sam")
        ng.save_sam_work(folder, objs, active=0, frame=2, n_frames=3)
        self.assertTrue(ng.has_work(folder))
        back = ng.load_sam_work(folder)
        self.assertEqual((back["active"], back["frame"]), (0, 2))
        self.assertEqual(back["objects"][0]["points"], [(10.0, 20.0, 1), (5.0, 6.0, 0)])
        self.assertEqual(back["objects"][0]["bbox"], (1.0, 2.0, 30.0, 40.0))
        self.assertNotIn("_preview_orig", back["objects"][0])   # cached images stay out
        self.assertEqual(ng.sam_signature(back["objects"], 0, 2),
                         ng.sam_signature(objs, 0, 2))
        self.assertNotEqual(ng.sam_signature(back["objects"], 0, 1),
                            ng.sam_signature(objs, 0, 2))
        app = RunApp(root)
        ok, out = self._run(s, app, shot=a, cfg=cfg)
        self.assertTrue(ok, app.logs)
        self.assertEqual(len(app.sam_ran), 1)
        self.assertEqual(app.sam_ran[0][0], "car")              # the active object's text
        self.assertEqual(app.sam_ran[0][1][0],
                         ("Car", [(10.0, 20.0, 1), (5.0, 6.0, 0)], (1.0, 2.0, 30.0, 40.0)))
        self.assertEqual(open(first_frame(out["n2"])).read(),
                         "matte")
        app = RunApp(root)                                      # nothing saved for sh020
        ok, out = self._run(s, app, shot=b, cfg=cfg)
        self.assertTrue(ok, app.logs)
        self.assertEqual(app.sam_ran, [])
        self.assertTrue(any("pass through" in m for m in app.logs))
        self.assertEqual(open(first_frame(out["n2"])).read(),
                         "sh020:v1:1")
        # A text prompt is the node's own setting: it works on any shot.
        app = RunApp(root)
        app.sam_text_var.set("person")
        ok, out = self._run(s, app, shot=b, cfg=cfg)
        self.assertTrue(ok, app.logs)
        self.assertEqual([r[0] for r in app.sam_ran], ["person"])
        self.assertEqual(ng.SHOT_ONLY, ("smudge", "samshot"))

    def test_output_is_registered_in_shotgrid_only_when_asked(self):
        import unittest.mock as um
        root = storage(versions=(1, 2))
        sg = FakeSG(root)
        cfg = dict(stk.DEFAULTS, storage=root, sg_url="https://x", sg_script="s",
                   sg_key="k", map_from="/mnt/projects", map_to=root)
        s, _ = self._script("upscale")
        ctx = stk.shot_context("SHOWA", "sq01", "sh010", "plate")
        real = stk.backend
        with um.patch.object(stk, "backend", lambda c=None, connection=None: real(c, sg)):
            app = RunApp(root)
            ok, _o = self._run(s, app, shot=dict(ctx), cfg=dict(cfg, sg_publish=False))
            self.assertTrue(ok, app.logs)
            self.assertEqual(sg.created, [])                    # switched off in Setup
            app = RunApp(root)
            ok, out = self._run(s, app, shot=dict(ctx), cfg=cfg)   # on by default
            self.assertTrue(ok, app.logs)
        self.assertEqual([c["type"] for c in sg.created],
                         ["Task", "Version", "PublishedFileType",
                          "PublishedFile"])
        self.assertEqual(sg.created[1]["code"], "sh010_expansion_v002")
        self.assertEqual(sg.created[3]["code"], "sh010_expansion_v002")
        self.assertIn("/sh010/expansion/v002", out["n2"])
        self.assertTrue(any("published to ShotGrid" in m and "under task Expansion" in m
                            for m in app.logs))
        # A settings file from before publishing was the default: its
        # "no" was only the old default written out.
        tmp = tempfile.mkdtemp()
        user = os.path.join(tmp, "u.json")
        with open(user, "w") as fh:
            json.dump({"storage": root, "sg_publish": False, "settings_version": 2}, fh)
        self.assertTrue(stk.load_config(user, site={})["sg_publish"])
        stk.save_config(dict(stk.load_config(user, site={}), sg_publish=False),
                        user, site={})
        self.assertFalse(stk.load_config(user, site={})["sg_publish"])   # a choice now


class TestStudioKey(unittest.TestCase):
    """The ShotGrid key ships beside the app, not in git, and is not
    for the artist to see."""

    def test_site_file_supplies_the_key_and_it_stays_out_of_the_users_file(self):
        tmp = tempfile.mkdtemp()
        site_p, user_p = os.path.join(tmp, "tracker_site.json"), os.path.join(tmp, "u.json")
        with open(site_p, "w") as fh:
            json.dump({"sg_key": "STUDIO", "sg_script": "toolbox", "junk": 1}, fh)
        site = stk.load_site(site_p)
        self.assertEqual(site, {"sg_key": "STUDIO", "sg_script": "toolbox"})
        cfg = stk.load_config(user_p, site=site)                 # no user file yet
        self.assertEqual((cfg["sg_key"], cfg["sg_script"]), ("STUDIO", "toolbox"))
        cfg["storage"] = "/Volumes/projects"
        stk.save_config(cfg, user_p, site=site)
        saved = json.load(open(user_p))
        self.assertEqual(saved["sg_key"], "")                    # not copied about
        self.assertEqual(saved["storage"], "/Volumes/projects")
        self.assertEqual(stk.load_config(user_p, site=site)["sg_key"], "STUDIO")
        # A key typed in on purpose (unlocked) wins, and is kept.
        cfg["sg_key"] = "OWN"
        stk.save_config(cfg, user_p, site=site)
        self.assertEqual(stk.load_config(user_p, site=site)["sg_key"], "OWN")
        self.assertEqual(stk.load_site(os.path.join(tmp, "none.json")), {})

    def test_key_field_is_locked_behind_the_logo_and_never_in_git(self):
        self.assertEqual(ng.NodeGraphUI.LOCKED_FIELDS, ("sg_key",))
        self.assertEqual(ng.NodeGraphUI.UNLOCK_CLICKS, 10)
        self.assertFalse(ng.NodeGraphUI._sg_unlocked)
        here = os.path.dirname(os.path.abspath(stk.__file__))
        self.assertIn("tracker_site.json", open(os.path.join(here, ".gitignore")).read())

        class U:                                                 # ten clicks, no long pause
            UNLOCK_CLICKS, _sg_unlocked, _unlock_clicks, _setup_win = 10, False, [], None
            said = []
            def say(self, m, **k): self.said.append(m)
            opened = 0
            def open_shots_setup(self): type(self).opened += 1   # the pop-up
        u = U()
        for _ in range(9):
            ng.NodeGraphUI._logo_click(u)
        self.assertFalse(u._sg_unlocked)
        ng.NodeGraphUI._logo_click(u)
        self.assertTrue(u._sg_unlocked)
        self.assertEqual(U.opened, 1)                            # straight to the window
        u2 = U(); u2._unlock_clicks = []
        import time
        for i in range(12):                                      # slow clicks never add up
            if u2._unlock_clicks:
                u2._unlock_clicks[-1] = time.time() - 3
            ng.NodeGraphUI._logo_click(u2)
        self.assertFalse(u2._sg_unlocked)


class TestShowSettings(unittest.TestCase):
    """A show keeps the settings its artists share in <show>/Settings."""

    def _env(self):
        tmp = tempfile.mkdtemp()
        storage = os.path.join(tmp, "projects")
        os.makedirs(os.path.join(storage, "SHOWA"))
        user = os.path.join(tmp, "user.json")
        with open(user, "w") as fh:
            json.dump({"storage": storage, "sg_project": "SHOWA"}, fh)
        return tmp, storage, user

    def test_the_shows_file_is_the_default_and_the_users_own_wins(self):
        tmp, storage, user = self._env()
        cfg = stk.load_config(user, site={})
        show = stk.show_settings_file(cfg)
        self.assertEqual(show, os.path.join(storage, "SHOWA", "Settings",
                                            stk.SHOW_FILE))
        self.assertEqual(cfg["output_template"], stk.DEFAULTS["output_template"])
        # A supervisor sets the show up and exports it to the show's folder.
        sup = dict(cfg, sg_url="https://studio.example", sg_script="toolbox",
                   sg_key="K", sg_login="me", sg_password="pw",
                   output_template="{storage}/{project}/{shot}/out/v{version:03d}",
                   sg_publish=True)
        stk.export_settings(sup, show, secrets=False)
        d = json.load(open(show))
        self.assertEqual(d["kind"], stk.SETTINGS_KIND)
        for k in ("sg_key", "sg_login", "sg_password"):
            self.assertNotIn(k, d["settings"])                   # nobody's secrets
        # Every artist's app now reads it, with nothing set by hand.
        cfg = stk.load_config(user, site={})
        self.assertEqual(cfg["sg_url"], "https://studio.example")
        self.assertEqual(cfg["output_template"],
                         "{storage}/{project}/{shot}/out/v{version:03d}")
        self.assertTrue(cfg["sg_publish"])
        self.assertEqual(cfg["storage"], storage)                # this Mac's own
        # Saving on the artist's Mac does not freeze the show's values...
        stk.save_config(cfg, user, site={})
        self.assertEqual(json.load(open(user))["sg_url"], "")
        sup["sg_url"] = "https://new.example"
        stk.export_settings(sup, show)
        self.assertEqual(stk.load_config(user, site={})["sg_url"], "https://new.example")
        # ...but what the artist sets on purpose wins on that Mac.
        cfg = stk.load_config(user, site={})
        cfg["sg_publish_type"] = "Plate"
        cfg["sg_url"] = "https://mine.example"
        stk.save_config(cfg, user, site={})
        got = stk.load_config(user, site={})
        self.assertEqual((got["sg_url"], got["sg_publish_type"]),
                         ("https://mine.example", "Plate"))
        # Another show has its own (none here): back to the defaults.
        other = stk.load_config(user, site={}, project="SHOWB")
        self.assertEqual(other["output_template"], stk.DEFAULTS["output_template"])

    def test_export_with_the_key_only_when_unlocked_and_import_reads_both_shapes(self):
        tmp, storage, user = self._env()
        cfg = dict(stk.load_config(user, site={}), sg_key="K", sg_url="u")
        p = stk.export_settings(cfg, os.path.join(tmp, "x", "s.json"), secrets=True)
        self.assertEqual(stk.read_settings(p)["sg_key"], "K")
        self.assertEqual(stk.read_settings(p)["storage"], storage)
        flat = os.path.join(tmp, "flat.json")                    # a bare dict works too
        with open(flat, "w") as fh:
            json.dump({"sg_url": "v", "nonsense": 1}, fh)
        self.assertEqual(stk.read_settings(flat), {"sg_url": "v"})
        with open(flat, "w") as fh:
            json.dump({"nonsense": 1}, fh)
        with self.assertRaises(ValueError):
            stk.read_settings(flat)
        # A show file cannot move a machine's storage or carry a login.
        show = stk.show_settings_file(cfg)
        os.makedirs(os.path.dirname(show))
        with open(show, "w") as fh:
            json.dump({"storage": "/elsewhere", "sg_login": "x", "sg_url": "s"}, fh)
        got = stk.load_config(user, site={})
        self.assertEqual((got["storage"], got["sg_login"], got["sg_url"]),
                         (storage, "", "s"))


class TestShotMode(unittest.TestCase):
    """Without Shot Mode nothing that belongs to one shot is used."""

    def test_a_run_with_shot_mode_off_leaves_the_shots_hand_work_alone(self):
        root = storage()
        cfg = dict(stk.DEFAULTS, storage=root)
        a = stk.shot_context("SHOWA", "sq01", "sh010", "plate")
        s = ng.new_script("t")
        sam = ng.insert_after(s, "n1", "samshot")["id"]
        pnt = ng.insert_after(s, sam, "smudge")["id"]
        ng.save_sam_work(stk.work_file(cfg, a, sam, "sam"),
                         [{"name": "Car", "points": [(1.0, 2.0, 1)], "bbox": None}])
        import numpy as np
        ng.save_paint_work(stk.work_file(cfg, a, pnt, "paint"),
                           {0: np.ones((2, 2, 3), np.float32)})
        done = {}

        def run(app):
            ng.run_script(app, s, shot=a, cfg=cfg,
                          on_done=lambda ok, out: done.update(ok=ok, out=out))
            app.drain()
            return done["ok"]
        app = RunApp(root)
        app._ng_shot_mode = False                 # the window, Shot Mode off
        self.assertTrue(run(app), app.logs)
        self.assertEqual((app.sam_ran, app.painted), ([], []))
        app = RunApp(root)
        app._ng_shot_mode = True
        self.assertTrue(run(app), app.logs)
        self.assertEqual((len(app.sam_ran), len(app.painted)), (1, 1))
        app = RunApp(root)                        # pipeline.py --shot: no window
        self.assertTrue(run(app), app.logs)
        self.assertEqual(len(app.sam_ran), 1)

    def test_shot_mode_is_off_by_default_and_hides_paint(self):
        self.assertFalse(ng.NodeGraphUI.shot_mode)
        self.assertEqual(ng.NodeGraphUI.HIDDEN_WITHOUT_SHOT, ("smudge",))
        for name in ("_make_shot_tile", "toggle_shot_mode", "_shot_widgets",
                     "_shot_script_dir", "_shot_locked"):
            self.assertTrue(hasattr(ng.NodeGraphUI, name), name)


class TestContextLevels(unittest.TestCase):
    """Show / Sequence / Beat / Shot: work follows the deepest level set."""

    def _tree(self):
        root = tempfile.mkdtemp()
        def pub(*parts):
            d = os.path.join(root, *parts, "plate", "v001")
            os.makedirs(d)
            open(os.path.join(d, "p.0001.exr"), "w").write("/".join(parts))
        pub("SHOWA", "sq01", "b01", "sh010")
        pub("SHOWA", "sq01", "b01", "sh020")
        pub("SHOWA", "sq01", "b02", "sh030")
        pub("SHOWA", "sq01")                       # a sequence-level publish
        pub("SHOWA", "sq02", "sh100")              # a shot with no beat
        os.makedirs(os.path.join(root, "SHOWA", "Settings"))
        os.makedirs(os.path.join(root, "SHOWA", "sq01", "studio_toolbox", "work"))
        return root

    def test_the_folders_say_what_is_a_sequence_a_beat_and_a_shot(self):
        root = self._tree()
        be = stk.FolderBackend(dict(stk.DEFAULTS, storage=root))
        self.assertEqual(be.sequences("SHOWA"), ["sq01", "sq02"])  # not Settings
        self.assertEqual(be.beats("SHOWA", "sq01"), ["b01", "b02"])  # not plate
        self.assertEqual(be.shots_in("SHOWA", "sq01"), [])
        self.assertEqual(be.shots_in("SHOWA", "sq01", "b01"), ["sh010", "sh020"])
        self.assertEqual(be.beats("SHOWA", "sq02"), [])
        self.assertEqual(be.shots_in("SHOWA", "sq02"), ["sh100"])
        self.assertEqual([stk.context_text(c) for c in be.shots("SHOWA")],
                         ["SHOWA/sq01/b01/sh010", "SHOWA/sq01/b01/sh020",
                          "SHOWA/sq01/b02/sh030", "SHOWA/sq02/-/sh100"])

    def test_read_work_and_output_follow_the_deepest_level(self):
        root = self._tree()
        cfg = dict(stk.DEFAULTS, storage=root)
        for text, level, name, rel in (
                ("SHOWA", "project", "SHOWA", "SHOWA"),
                ("SHOWA/sq01", "sequence", "sq01", "SHOWA/sq01"),
                ("SHOWA/sq01/b01", "beat", "b01", "SHOWA/sq01/b01"),
                ("SHOWA/sq01/b01/sh020", "shot", "sh020", "SHOWA/sq01/b01/sh020"),
                ("SHOWA/sq02/-/sh100", "shot", "sh100", "SHOWA/sq02/sh100")):
            ctx = stk.parse_context(text, "plate")
            self.assertEqual((stk.context_level(ctx), stk.context_name(ctx)),
                             (level, name))
            self.assertEqual(stk.context_text(ctx), text)
            base = os.path.join(root, *rel.split("/"))
            # a shot's result sits under its sequence, not its beat
            out_base = os.path.join(root, *[p for p in rel.split("/")
                                            if not (level == "shot"
                                                    and p == "b01")])
            self.assertEqual(stk.output_dir(cfg, ctx),
                             os.path.join(out_base, "expansion", "v001"))
            self.assertEqual(stk.work_dir(cfg, ctx),
                             os.path.join(base, "studio_toolbox", "work"))
        path, pub = stk.resolve_input(cfg, stk.parse_context("SHOWA/sq01", "plate"))
        self.assertEqual(open(os.path.join(path, "p.0001.exr")).read(), "SHOWA/sq01")
        path, pub = stk.resolve_input(cfg, stk.parse_context("SHOWA/sq01/b02/sh030", "plate"))
        self.assertEqual(open(os.path.join(path, "p.0001.exr")).read(),
                         "SHOWA/sq01/b02/sh030")
        with self.assertRaises(stk.TrackerError):                # nothing at beat level
            stk.resolve_input(cfg, stk.parse_context("SHOWA/sq01/b01", "plate"))
        for bad in ("", "-", "A/B/C/D/E"):
            with self.assertRaises(ValueError):
                stk.parse_context(bad)

    def test_a_launcher_sets_the_context_and_old_templates_do_not_stick(self):
        old = os.environ.get(stk.ENV_CONTEXT)
        try:
            os.environ[stk.ENV_CONTEXT] = "SHOWA/sq01/b02/sh030"
            ctx = stk.env_context("plate")
            self.assertEqual((ctx["beat"], ctx["shot"], ctx["task"]),
                             ("b02", "sh030", "plate"))
            os.environ[stk.ENV_CONTEXT] = "///"
            self.assertIsNone(stk.env_context())
            os.environ.pop(stk.ENV_CONTEXT)
            self.assertIsNone(stk.env_context())
        finally:
            if old is not None:
                os.environ[stk.ENV_CONTEXT] = old
        tmp = tempfile.mkdtemp()
        user = os.path.join(tmp, "u.json")
        with open(user, "w") as fh:                               # saved before levels
            json.dump(dict({k: (v[0] if isinstance(v, tuple) else v)
                            for k, v in stk.OLD_DEFAULTS.items()},
                           storage="/x"), fh)
        cfg = stk.load_config(user, site={})
        self.assertEqual(cfg["output_template"], stk.DEFAULTS["output_template"])
        self.assertIn("{context}", cfg["work_template"])
        self.assertEqual(cfg["task"], "Generation")
        # "plate" in a file from before was only the old default written
        # out; chosen since (a file of this version), it stands.
        with open(user, "w") as fh:
            json.dump({"storage": "/x", "task": "plate"}, fh)
        self.assertEqual(stk.load_config(user, site={})["task"], "Generation")
        stk.save_config(dict(stk.load_config(user, site={}), task="plate"),
                        user, site={})
        self.assertEqual(stk.load_config(user, site={})["task"], "plate")
        old_show = os.path.join(tmp, "old_show.json")
        with open(old_show, "w") as fh:
            json.dump({"kind": stk.SETTINGS_KIND, "version": 1,
                       "settings": {"task": "plate", "sg_url": "u"}}, fh)
        self.assertEqual(stk.read_settings(old_show), {"sg_url": "u"})
        for name in ("_make_context_bar", "set_context", "context", "_ctx_changed"):
            self.assertTrue(hasattr(ng.NodeGraphUI, name), name)

    def test_a_script_runs_at_sequence_level(self):
        root = self._tree()
        cfg = dict(stk.DEFAULTS, storage=root)
        s = ng.new_script("t")
        ng.insert_after(s, "n1", "upscale")
        ctx = stk.parse_context("SHOWA/sq01", "plate")
        app = RunApp(root)
        done = []
        ng.run_script(app, s, shot=ctx, cfg=cfg,
                      on_done=lambda ok, o: done.append((ok, o)))
        app.drain()
        ok, out = done[0]
        self.assertTrue(ok, app.logs)
        self.assertEqual(out["n2"], os.path.join(root, "SHOWA", "sq01", "expansion", "v001"))


class TestDiagnose(unittest.TestCase):
    """The Test button says, step by step, what is fine and what is not."""

    def test_folders_only_and_what_is_missing(self):
        steps = stk.diagnose(dict(stk.DEFAULTS))
        self.assertIn((False, "Show: not set. It is the project's name in ShotGrid "
                              "and its folder name."), steps)
        self.assertTrue(any("works from the folders only" in t for _s, t in steps))
        root = storage()
        steps = stk.diagnose(dict(stk.DEFAULTS, storage=root, sg_project="SHOWA"))
        self.assertTrue(all(s is not False for s, _t in steps), steps)
        self.assertTrue(any("1 sequence folder(s): sq01" in t for _s, t in steps))
        steps = stk.diagnose(dict(stk.DEFAULTS, storage=root, sg_project="NOPE"))
        self.assertTrue(any(s is False and "is not there" in t for s, t in steps))
        steps = stk.diagnose(dict(stk.DEFAULTS, sg_project="SHOWA",
                                  sg_url="https://x.example", sg_script="tb"))
        self.assertTrue(any(s is False and "Script key" in t for s, t in steps))
        steps = stk.diagnose(dict(stk.DEFAULTS, sg_project="SHOWA",
                                  sg_url="x.example", sg_script="tb", sg_key="k"))
        self.assertTrue(any(s is False and "https://" in t for s, t in steps))

    def test_through_shotgrid_down_to_a_publish_on_this_machine(self):
        root = storage()
        base = dict(stk.DEFAULTS, storage=root, sg_url="https://x.example",
                    sg_script="tb", sg_key="k", sg_project="SHOWA",
                    task="plate", map_from="/mnt/projects", map_to=root)
        d = os.path.join(root, "SHOWA", "sq01", "sh010", "plate", "v002")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "plate.0001.exr"), "w").write("x")
        steps = stk.diagnose(base, connection=FakeSG(root))
        self.assertTrue(all(s is not False for s, _t in steps), steps)
        text = " | ".join(t for _s, t in steps)
        for part in ("Log in: OK as script", "project \u201cSHOWA\u201d found",
                     "2 in 1 sequence(s): sq01", "is on this Mac"):
            self.assertIn(part, text)
        # The wrong capitals in the show's name: said, with the right one.
        steps = stk.diagnose(dict(base, sg_project="showa"), connection=FakeSG(root))
        bad = [t for s, t in steps if s is False]
        self.assertTrue(any("Did you mean \u201cSHOWA\u201d" in t for t in bad), steps)
        # A publish whose path is not on this machine: the mapping hint.
        steps = stk.diagnose(dict(base, map_from="", map_to=""),
                             connection=FakeSG(root))
        bad = [t for s, t in steps if s is False]
        self.assertTrue(bad and "NOT on this Mac" in bad[-1] and "path mapping" in bad[-1])

        class Refuses(FakeSG):
            def find(self, *a, **k):
                raise RuntimeError("Can't authenticate script 'tb'")
        steps = stk.diagnose(base, connection=Refuses(root))
        self.assertEqual(steps[-1][0], False)
        self.assertIn("do not match", steps[-1][1])


class TestSettingsAreChecked(unittest.TestCase):
    """A wrong path cannot be saved; an obvious slip is put right."""

    def test_shows_folder_picked_too_deep_is_corrected(self):
        root = storage()                                   # holds SHOWA
        os.makedirs(os.path.join(root, "SHOWA", "Settings"), exist_ok=True)
        for picked in (os.path.join(root, "SHOWA", "Settings"),   # the settings folder
                       os.path.join(root, "SHOWA"),               # the show itself
                       root + "/"):
            cfg, errors, notes = stk.validate_settings(
                dict(stk.DEFAULTS, storage=picked, sg_project="SHOWA"))
            self.assertEqual(errors, {}, picked)
            self.assertEqual(cfg["storage"], root)
            self.assertEqual(bool(notes), picked.rstrip("/") != root)

    def test_what_is_wrong_is_refused_with_the_reason(self):
        root = storage()
        ok = dict(stk.DEFAULTS, storage=root, sg_project="SHOWA")
        self.assertEqual(stk.validate_settings(ok)[1], {})
        self.assertEqual(stk.validate_settings(dict(stk.DEFAULTS))[1], {})   # nothing set
        _c, errors, _n = stk.validate_settings(dict(ok, storage="/no/such/place"))
        self.assertIn("not found", errors["storage"])
        _c, errors, _n = stk.validate_settings(dict(ok, sg_project="NOPE"))
        self.assertIn("In it: SHOWA", errors["sg_project"])
        cfg, errors, notes = stk.validate_settings(dict(ok, sg_project="showa"))
        self.assertEqual((cfg["sg_project"], errors), ("SHOWA", {}))         # capitals
        _c, errors, _n = stk.validate_settings(dict(ok, sg_project="a/b"))
        self.assertIn("a name, not a path", errors["sg_project"])
        cfg, errors, notes = stk.validate_settings(
            dict(ok, sg_url="studio.shotgrid.autodesk.com/"))
        self.assertEqual(cfg["sg_url"], "https://studio.shotgrid.autodesk.com")
        _c, errors, _n = stk.validate_settings(dict(ok, sg_url="my studio"))
        self.assertIn("sg_url", errors)
        _c, errors, _n = stk.validate_settings(
            dict(ok, output_template="{storage}/{shoot}/out"))
        self.assertIn("output_template", errors)
        _c, errors, _n = stk.validate_settings(dict(ok, work_template="{context}/work"))
        self.assertIn("{storage}", errors["work_template"])
        _c, errors, _n = stk.validate_settings(dict(ok, show_settings="{storage}/{shot}"))
        self.assertIn("show_settings", errors)


class TestBeatsFromShotGrid(unittest.TestCase):
    """A beat is a field on the Shot in ShotGrid; it is found by name."""

    class SG(FakeSG):
        field, kind = "sg_beat", "text"

        def schema_field_read(self, entity):
            return {"code": {"name": {"value": "Shot Code"}},
                    "sg_sequence": {"name": {"value": "Sequence"}},
                    self.field: {"name": {"value": "Beat"}}}

        def find(self, entity, filters, fields, order=None, limit=0):
            rows = super().find(entity, filters, fields, order, limit)
            if entity == "Shot":
                self.asked = fields
                beats = {"sh010": "b01", "sh020": "b02"}
                for r in rows:
                    b = beats[r["code"]]
                    r[self.field] = ({"type": "CustomEntity01", "id": 1, "name": b}
                                     if self.kind == "entity" else b)
            return rows

    def _be(self, sg, **cfg):
        return stk.ShotgunBackend(dict(stk.DEFAULTS, sg_url="https://x", sg_script="s",
                                       sg_key="k", **cfg), sg)

    def test_the_beat_field_is_found_and_fills_the_three_lists(self):
        for kind, field in (("text", "sg_beat"), ("entity", "sg_story_beat")):
            sg = self.SG(storage())
            sg.kind, sg.field = kind, field
            be = self._be(sg)
            self.assertEqual(be.beat_field(), field)
            self.assertIn(field, (be.shots("SHOWA"), sg.asked)[1])
            self.assertEqual(be.sequences("SHOWA"), ["sq01"])
            self.assertEqual(be.beats("SHOWA", "sq01"), ["b01", "b02"])
            self.assertEqual(be.shots_in("SHOWA", "sq01"), ["sh010", "sh020"])
            self.assertEqual(be.shots_in("SHOWA", "sq01", "b02"), ["sh020"])
            self.assertEqual(be.beat_of("SHOWA", "sq01", "sh010"), "b01")
            self.assertEqual(len([q for q in sg.queries if q[0] == "Shot"]), 1)  # one fetch
        # Setup can name the field outright.
        sg = self.SG(storage())
        sg.field = "sg_part"
        self.assertEqual(self._be(sg, sg_beat_field="sg_part").beats("SHOWA", "sq01"),
                         ["b01", "b02"])

    def test_no_beat_field_falls_back_to_folders_and_the_test_says_so(self):
        root = storage()
        be = self._be(FakeSG(root), storage=root)       # no schema, no beat field
        self.assertIsNone(be.beat_field())
        self.assertEqual(be.beats("SHOWA", "sq01"), [])
        self.assertEqual(be.shots_in("SHOWA", "sq01"), ["sh010", "sh020"])
        steps = stk.diagnose(dict(stk.DEFAULTS, storage=root, sg_url="https://x",
                                  sg_script="s", sg_key="k", sg_project="SHOWA"),
                             connection=FakeSG(root))
        self.assertTrue(any("no field called Beat" in t for _s, t in steps))
        steps = stk.diagnose(dict(stk.DEFAULTS, storage=root, sg_url="https://x",
                                  sg_script="s", sg_key="k", sg_project="SHOWA"),
                             connection=self.SG(root))
        self.assertTrue(any("2 beat(s): b01, b02" in t for _s, t in steps), steps)


class TestWhatIsPublished(unittest.TestCase):
    def test_every_publish_of_a_shot_is_listed_with_its_task_and_type(self):
        root = storage()

        class SG(FakeSG):
            def find(self, entity, filters, fields, order=None, limit=0):
                if entity == "PublishedFile" and not any(f[0] == "task" for f in filters):
                    return [{"type": "PublishedFile", "id": 1, "code": "source_long",
                             "version_number": 3,
                             "published_file_type": {"name": "Source Clip"},
                             "task": {"name": "Generation"},
                             "path": {"local_path": "/mnt/projects/SHOWA/src.mov"}},
                            {"type": "PublishedFile", "id": 2, "code": "sh010_gen",
                             "version_number": 2,
                             "published_file_type": {"name": "Rendered Image"},
                             "task": {"name": "Generation"},
                             "path": {"local_path": "/mnt/projects/SHOWA/sq01/sh010"
                                                    "/plate/v001/p.%04d.exr"}}]
                if entity == "Shot" and "sg_cut_in" in fields:
                    return [{"type": "Shot", "id": 101, "sg_cut_in": 1001,
                             "sg_cut_out": 1048, "sg_head_in": None}]
                return super().find(entity, filters, fields, order, limit)
        cfg = dict(stk.DEFAULTS, storage=root, sg_url="https://x", sg_script="s",
                   sg_key="k", map_from="/mnt/projects", map_to=root)
        be = stk.ShotgunBackend(cfg, SG(root))
        ctx = stk.shot_context("SHOWA", "sq01", "sh010", "Generation")
        pubs = be.publishes(ctx)
        self.assertEqual([(p["task"], p["type"], p["version"]) for p in pubs],
                         [("Generation", "Source Clip", 3),
                          ("Generation", "Rendered Image", 2)])
        self.assertTrue(pubs[1]["path"].endswith("SHOWA/sq01/sh010/plate/v001"))
        self.assertEqual(be.shot_info(ctx), {"sg_cut_in": 1001, "sg_cut_out": 1048})
        # From the folders: each task folder's versions, newest first.
        fb = stk.FolderBackend(cfg)
        for v in ("v001", "v002"):
            d = os.path.join(root, "SHOWA", "sq01", "sh020", "plate", v)
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "p.0001.exr"), "w").write(v)
        got = fb.publishes(stk.shot_context("SHOWA", "sq01", "sh020", "plate"))
        self.assertEqual([(p["task"], p["version"]) for p in got],
                         [("plate", 2), ("plate", 1)])
        self.assertEqual(fb.shot_info(ctx), {})
        self.assertTrue(hasattr(ng.NodeGraphUI, "show_publishes"))


class TestTheShotNotItsSource(unittest.TestCase):
    """Several things published for a shot: the shot is the short one."""

    def test_pick_the_shot(self):
        long_ = {"path": "/a", "type": "Source Clip", "version": 3, "frames": 2400}
        cut = {"path": "/b", "type": "Rendered Image", "version": 2, "frames": 48}
        mid = {"path": "/c", "type": "Proxy", "version": 1, "frames": 60}
        best, why = stk.pick_the_shot([dict(long_), dict(cut)])
        self.assertEqual(best["type"], "Rendered Image")
        self.assertIn("48-frame Rendered Image v002, not the 2400-frame Source Clip v003", why)
        best, why = stk.pick_the_shot([dict(long_), dict(cut), dict(mid)], cut_frames=58)
        self.assertEqual(best["type"], "Proxy")              # closest to the cut
        self.assertIn("the cut is 58 frames", why)
        self.assertEqual(stk.pick_the_shot([dict(long_)]), (long_, ""))
        self.assertEqual(stk.pick_the_shot([]), (None, ""))
        same = [dict(long_, frames=48), dict(cut)]
        self.assertEqual(stk.pick_the_shot(same)[1], "")     # nothing to choose
        best, why = stk.pick_the_shot([{"path": "/a"}, {"path": "/b"}],
                                      measure=lambda p: None)
        self.assertEqual((best["path"], why), ("/a", ""))    # cannot tell: the newest

    def test_shotgrid_read_takes_the_cut_over_the_source_and_versions_too(self):
        root = storage()
        src = os.path.join(root, "SHOWA", "source")
        os.makedirs(src)
        for i in range(40):
            open(os.path.join(src, f"s.{i:04d}.exr"), "w").write("s")
        cutd = os.path.join(root, "SHOWA", "sq01", "sh010", "cut")
        os.makedirs(cutd)
        for i in range(6):
            open(os.path.join(cutd, f"c.{i:04d}.exr"), "w").write("c")

        class SG(FakeSG):
            cut_fields = {"sg_cut_in": 1001, "sg_cut_out": 1006}
            versions = []

            def find(self, entity, filters, fields, order=None, limit=0):
                if entity == "PublishedFile":
                    rows = [{"type": "PublishedFile", "id": 1, "code": "source",
                             "version_number": 5,
                             "published_file_type": {"name": "Source Clip"},
                             "path": {"local_path": src + "/s.%04d.exr"}},
                            {"type": "PublishedFile", "id": 2, "code": "cut",
                             "version_number": 1,
                             "published_file_type": {"name": "Shot Cut"},
                             "path": {"local_path": cutd + "/c.%04d.exr"}}]
                    want = [f[2] for f in filters if "PublishedFileType" in f[0]]
                    return [r for r in rows if not want
                            or r["published_file_type"]["name"] in want]
                if entity == "Shot" and "sg_cut_in" in fields:
                    return [dict(self.cut_fields, type="Shot", id=101)]
                if entity == "Version":
                    return list(self.versions)
                return super().find(entity, filters, fields, order, limit)
        cfg = dict(stk.DEFAULTS, storage=root, sg_url="https://x", sg_script="s",
                   sg_key="k")
        ctx = stk.shot_context("SHOWA", "sq01", "sh010", "plate")
        pub = stk.ShotgunBackend(cfg, SG(root)).latest_publish(dict(ctx))
        self.assertEqual(pub["path"], cutd)                  # v1 cut, not the v5 source
        self.assertIn("the cut is 6 frames", pub["why"])
        path, pub = stk.resolve_input(cfg, dict(ctx), stk.ShotgunBackend(cfg, SG(root)))
        self.assertEqual(path, cutd)
        # Setup naming a type still wins outright.
        pub = stk.ShotgunBackend(dict(cfg, sg_publish_type="Source Clip"),
                                 SG(root)).latest_publish(dict(ctx))
        self.assertEqual(pub["path"], src)
        # The cut may live on a Version instead of a publish.
        vdir = os.path.join(root, "SHOWA", "sq01", "sh010", "ver")
        os.makedirs(vdir)
        for i in range(6):
            open(os.path.join(vdir, f"v.{i:04d}.exr"), "w").write("v")
        sg = SG(root)
        sg.versions = [{"type": "Version", "id": 9, "code": "sh010_v003",
                        "sg_path_to_frames": vdir + "/v.%04d.exr",
                        "sg_task": {"name": "plate"}}]
        be = stk.ShotgunBackend(dict(cfg, sg_publish_type="Version"), sg)
        self.assertEqual(be.latest_publish(dict(ctx))["path"], vdir)
        self.assertIn("Version", [p["type"] for p in be.publishes(dict(ctx))])
        self.assertEqual(stk.media_length(src), 40)
        self.assertIsNone(stk.media_length(os.path.join(root, "nope")))


class TestWorkfilePublish(unittest.TestCase):
    """A saved script is registered in ShotGrid as an Expansion Workfile."""

    class SG(FakeSG):
        types = []                     # the site's publish types
        old = 0                        # versions already published

        def find(self, entity, filters, fields, order=None, limit=0):
            self.queries.append((entity, filters, limit))
            if entity == "PublishedFileType":
                return [{"type": entity, "id": 70, "code": c} for c in self.types
                        if c == filters[0][2]]
            if entity == "Sequence":
                return [{"type": "Sequence", "id": 55, "code": "sq01"}] \
                    if filters[1][2] == "sq01" else []
            if entity == "PublishedFile" and any(f[0] == "name" for f in filters):
                return [{"type": entity, "id": 9, "version_number": self.old}] \
                    if self.old else []
            return super().find(entity, filters, fields, order, limit)

    def _file(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "sh010.stscript")
        open(p, "w").write("{}")
        return p

    def test_shot_sequence_and_show_level(self):
        cfg = dict(stk.DEFAULTS, sg_url="https://x", sg_script="s", sg_key="k")
        self.assertEqual(cfg["sg_workfile_type"], "Expansion Workfile")
        sg = self.SG(storage())
        sg.types = ["Expansion Workfile"]
        be = stk.ShotgunBackend(cfg, sg)
        p = self._file()
        res = be.publish_workfile(stk.shot_context("SHOWA", "sq01", "sh010", "plate"),
                                  p, "sh010")
        self.assertEqual((res["version"], res["type"]), (1, "Expansion Workfile"))
        self.assertTrue(res["path"].endswith("sh010_v001.stscript"))
        self.assertTrue(os.path.isfile(res["path"]) and os.path.isfile(p))
        row = sg.created[-1]
        self.assertEqual((row["type"], row["entity"], row["version_number"]),
                         ("PublishedFile", {"type": "Shot", "id": 101}, 1))
        self.assertEqual(row["published_file_type"], {"type": "PublishedFileType", "id": 70})
        self.assertEqual(row["path"], {"local_path": res["path"]})
        self.assertEqual(row["task"]["type"], "Task")
        self.assertEqual(row["description"], "Studio Toolbox script")
        be.publish_workfile(stk.shot_context("SHOWA", "sq01", "sh010", "plate"),
                            self._file(), "note", "  Fixed the held frames.  ")
        self.assertEqual(sg.created[-1]["description"],
                         "Fixed the held frames.\n\nStudio Toolbox script")
        # Saved again: the next version, the first copy untouched.
        sg.old = 1
        res2 = be.publish_workfile(stk.shot_context("SHOWA", "sq01", "sh010", "plate"),
                                   p, "sh010")
        self.assertEqual(res2["version"], 2)
        self.assertTrue(os.path.isfile(res["path"]) and os.path.isfile(res2["path"]))
        # A beat-level script hangs on its sequence; a show-level one on the project.
        sg.old = 0
        be.publish_workfile(stk.parse_context("SHOWA/sq01/b01"), self._file(), "b01")
        self.assertEqual(sg.created[-1]["entity"], {"type": "Sequence", "id": 55})
        self.assertIn("beat b01", sg.created[-1]["description"])
        self.assertNotIn("task", sg.created[-1])
        be.publish_workfile(stk.parse_context("SHOWA"), self._file(), "SHOWA")
        self.assertEqual(sg.created[-1]["entity"]["type"], "Project")

    def test_the_type_is_made_when_missing_and_setup_can_name_another(self):
        cfg = dict(stk.DEFAULTS, sg_url="https://x", sg_script="s", sg_key="k",
                   sg_workfile_type="Toolbox Script")
        sg = self.SG(storage())
        be = stk.ShotgunBackend(cfg, sg)
        res = be.publish_workfile(stk.shot_context("SHOWA", "sq01", "sh010"),
                                  self._file(), "sh010")
        self.assertEqual(res["type"], "Toolbox Script")
        self.assertEqual([(r["type"], r.get("code")) for r in sg.created][0],
                         ("PublishedFileType", "Toolbox Script"))

        class NoCreate(self.SG):
            def create(self, entity, data):
                if entity == "PublishedFileType":
                    raise RuntimeError("permission denied")
                return super().create(entity, data)
        with self.assertRaises(stk.TrackerError) as cm:
            stk.ShotgunBackend(cfg, NoCreate(storage())).publish_workfile(
                stk.shot_context("SHOWA", "sq01", "sh010"), self._file(), "sh010")
        self.assertIn("Ask a ShotGrid admin", str(cm.exception))
        self.assertIsNone(stk.FolderBackend(cfg).publish_workfile({}, "/x", "x"))
        for name in ("publish_workfile", "_do_publish_workfile", "_publish_workfile"):
            self.assertTrue(hasattr(ng.NodeGraphUI, name), name)
        import inspect
        self.assertNotIn("_publish_workfile", inspect.getsource(ng.NodeGraphUI.save))


class TestLoadLatestWorkfile(unittest.TestCase):
    def _work(self, root, *level):
        d = os.path.join(root, *level, "studio_toolbox", "work")
        os.makedirs(d, exist_ok=True)
        return d

    def test_from_the_folder_highest_version_else_the_last_saved(self):
        root = tempfile.mkdtemp()
        cfg = dict(stk.DEFAULTS, storage=root)
        ctx = stk.parse_context("SHOWA/sq01/b01")
        self.assertIsNone(stk.latest_workfile(cfg, ctx))            # no folder yet
        d = self._work(root, "SHOWA", "sq01", "b01")
        self.assertIsNone(stk.latest_workfile(cfg, ctx))            # empty
        for i, f in enumerate(("b01.stscript", "other.stscript")):
            p = os.path.join(d, f)
            open(p, "w").write("{}")
            os.utime(p, (1000 + i, 1000 + i))
        got = stk.latest_workfile(cfg, ctx)
        self.assertEqual((os.path.basename(got["path"]), got["version"]),
                         ("other.stscript", None))                  # saved last
        for f in ("b01_v002.stscript", "b01_v010.stscript", "notes.txt"):
            open(os.path.join(d, f), "w").write("{}")
        got = stk.latest_workfile(cfg, ctx)
        self.assertEqual((os.path.basename(got["path"]), got["version"], got["from"]),
                         ("b01_v010.stscript", 10, "the work folder"))
        # another beat's folder is another beat's
        self.assertIsNone(stk.latest_workfile(cfg, stk.parse_context("SHOWA/sq01/b02")))

    def test_shotgrid_first_but_only_what_is_here_and_of_this_level(self):
        root = tempfile.mkdtemp()
        cfg = dict(stk.DEFAULTS, storage=root, sg_url="https://x", sg_script="s",
                   sg_key="k")
        d1 = self._work(root, "SHOWA", "sq01", "b01")
        d2 = self._work(root, "SHOWA", "sq01", "b02")
        for d, f in ((d1, "b01_v001.stscript"), (d2, "b02_v003.stscript"),
                     (d2, "b02_v004.stscript")):
            open(os.path.join(d, f), "w").write("{}")

        class BE:
            asked = []
            def workfiles(self, ctx, limit=20):          # the SEQUENCE's, newest first
                self.asked.append(stk.context_text(ctx))
                return [{"path": "/not/here/x_v009.stscript", "version": 9, "notes": ""},
                        {"path": os.path.join(d1, "b01_v001.stscript"),
                         "version": 1, "notes": "first pass"},
                        {"path": os.path.join(d2, "b02_v003.stscript"),
                         "version": 3, "notes": "approved"}]
        got = stk.latest_workfile(cfg, stk.parse_context("SHOWA/sq01/b02"), be=BE())
        self.assertEqual((os.path.basename(got["path"]), got["notes"], got["from"]),
                         ("b02_v003.stscript", "approved", "ShotGrid"))  # not b01's, not v004

        class Down:
            def workfiles(self, ctx, limit=20):
                raise RuntimeError("offline")
        got = stk.latest_workfile(cfg, stk.parse_context("SHOWA/sq01/b02"), be=Down())
        self.assertEqual(os.path.basename(got["path"]), "b02_v004.stscript")
        # the real backend's query: this level's entity, the work-file type
        sg = TestWorkfilePublish.SG(storage())
        sg.types = ["Expansion Workfile"]
        stk.ShotgunBackend(cfg, sg).workfiles(stk.shot_context("SHOWA", "sq01", "sh010"))
        q = [q for q in sg.queries if q[0] == "PublishedFile"][-1]
        self.assertIn(["entity", "is", {"type": "Shot", "id": 101}], q[1])
        self.assertIn(["published_file_type.PublishedFileType.code", "is",
                       "Expansion Workfile"], q[1])
        self.assertTrue(hasattr(ng.NodeGraphUI, "load_latest"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
