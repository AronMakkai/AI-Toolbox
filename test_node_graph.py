"""Tests for node_graph.py (the "studio-toolbox-nodes" branch).

    PYTHONPATH=_stub python test_node_graph.py

The script layer is plain dicts, and run_script only needs the few App
hooks it calls, so everything here runs without a window.
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import node_graph as ng  # noqa: E402


def chain(*types, path=None):
    """A script with the given node types wired left to right."""
    s = ng.new_script("t")
    prev = None
    for i, t in enumerate(types):
        extra = {"path": path} if (t == "input" and path) else {}
        n = ng.add_node(s, t, 30 + i * ng.NODE_STEP, 50, **extra)
        if prev:
            s["edges"].append([prev["id"], n["id"]])
        prev = n
    return s


class TestScript(unittest.TestCase):
    def test_wire_colour_follows_what_flows(self):
        s = chain("input", "exr", "upscale")
        self.assertIsNone(ng.kind_of(s, "n1"))               # nothing chosen
        ng.node(s, "n1")["path"] = "/jobs/sh010/plate.mov"
        self.assertEqual(ng.kind_of(s, "n1"), "mov")         # red
        self.assertEqual(ng.kind_of(s, "n2"), "exr")         # yellow after MOV -> EXR
        self.assertEqual(ng.kind_of(s, "n3"), "exr")
        ng.node(s, "n1")["path"] = "/jobs/sh010/plate"
        self.assertEqual(ng.kind_of(s, "n1"), "exr")
        self.assertEqual(ng.path_kind("/x/a.MP4"), "mov")
        self.assertNotEqual(ng.COL_MOV, ng.COL_EXR)

    def test_a_movie_wired_into_a_module_gets_a_converter(self):
        s = ng.new_script()
        a = ng.add_node(s, "input", 30, 50, path="/jobs/sh010/plate.mov")
        b = ng.add_node(s, "upscale", 220, 50)
        c = ng.add_node(s, "organic", 410, 50)
        ng.connect(s, b["id"], c["id"])
        added = ng.connect(s, a["id"], b["id"])
        self.assertEqual(len(added), 1)
        conv = ng.node(s, added[0])
        self.assertEqual(conv["type"], "exr")
        self.assertEqual(ng.order(s), ["n1", conv["id"], "n2", "n3"])
        self.assertEqual((conv["x"], conv["y"]), (220, 50))  # took b's place
        self.assertEqual(ng.node(s, "n2")["x"], 220 + ng.NODE_STEP)
        self.assertEqual(ng.node(s, "n3")["x"], 410 + ng.NODE_STEP)
        # Wiring a movie straight into MOV -> EXR adds nothing, and a
        # frame folder needs no converter at all.
        self.assertEqual(ng.enforce_converters(s), [])
        s2 = ng.new_script()
        a = ng.add_node(s2, "input", path="/jobs/sh010/plate")
        b = ng.add_node(s2, "detail")
        self.assertEqual(ng.connect(s2, a["id"], b["id"]), [])

    def test_choosing_a_movie_later_inserts_the_converter(self):
        s = chain("input", "fixframes")
        self.assertEqual(ng.enforce_converters(s), [])       # unknown yet
        ng.node(s, "n1")["path"] = "/a/b.mov"
        self.assertEqual(len(ng.enforce_converters(s)), 1)

    def test_one_input_per_node_no_loops_no_wire_into_an_input(self):
        s = chain("input", "upscale", "organic")
        d = ng.add_node(s, "detail")
        ng.connect(s, d["id"], "n3")                         # replaces n2 -> n3
        self.assertEqual(ng.source_of(s, "n3"), d["id"])
        with self.assertRaises(ValueError):
            ng.connect(s, "n3", d["id"])                     # loop
        with self.assertRaises(ValueError):
            ng.connect(s, "n2", "n1")                        # into an Input
        with self.assertRaises(ValueError):
            ng.connect(s, "n2", "n2")

    def test_order_follows_the_wires_and_skips_islands(self):
        s = chain("input", "fixframes", "upscale")
        lens = ng.add_node(s, "organic", 600, 100)
        ng.connect(s, "n2", lens["id"])                      # a branch
        ng.add_node(s, "detail", 900, 20)                    # an island
        self.assertEqual(ng.order(s), ["n1", "n2", "n3", lens["id"]])
        ng.remove_node(s, "n2")
        self.assertEqual(ng.order(s), ["n1"])
        self.assertEqual(s["edges"], [])

    def test_check_names_what_stops_a_run(self):
        self.assertIn("Add an Input node.", ng.check(ng.new_script()))
        s = chain("input", "upscale")
        self.assertTrue(any("no movie or folder" in p for p in ng.check(s)))
        self.assertTrue(any("not found" in p for p in ng.check(s, "/nope/x.mov")))
        tmp = tempfile.mkdtemp()
        self.assertEqual(ng.check(s, tmp), [])
        self.assertTrue(any("Nothing is connected" in p
                            for p in ng.check(chain("input"), tmp)))
        two = chain("input", "upscale")
        ng.add_node(two, "input")
        self.assertTrue(any("one Input" in p for p in ng.check(two, tmp)))

    def test_script_file_roundtrip(self):
        tmp = tempfile.mkdtemp()
        s = chain("input", "organic", path="/jobs/sh010/plate")
        ng.node(s, "n2")["settings"] = {"vars": {"og_bl_int": 0.4},
                                        "state": {"mute": {"veil": True}}}
        p = ng.write_script(s, os.path.join(tmp, "sub", "look" + ng.SCRIPT_EXT))
        self.assertEqual(ng.read_script(p), s)
        self.assertEqual(ng.SCRIPT_EXT, ".stscript")
        bad = os.path.join(tmp, "bad.json")
        with open(bad, "w") as fh:
            fh.write('{"kind": "pipeline-preset"}')
        with self.assertRaises(ValueError):
            ng.read_script(bad)


class FakeApp:
    """The handful of App members run_script touches."""
    _PIPELINE_WAIT_MORE = object()

    def __init__(self, tmp):
        self.tmp = tmp
        self._pipeline_state = None
        self._pipeline_active = False
        self.pending = []
        self.applied = []
        self.launched = []
        self.logs = []
        self.fail_on = None
        self.n = 0

    def after(self, _ms, fn=None):
        self.pending.append(fn)

    def drain(self):
        i = 0
        while self.pending and i < 500:
            self.pending.pop(0)()
            i += 1

    def _pipeline_log(self, msg):
        self.logs.append(msg)
        st = self._pipeline_state
        if st and st.get("on_log"):
            st["on_log"](msg)

    def _project_restore_vars(self, v):
        self.applied.append(dict(v))

    def _pipeline_state_apply(self, key, d):
        pass

    def _pipeline_launch(self, key, cur, st):
        self.launched.append((key, cur, st.get("input")))
        if key == self.fail_on:
            raise RuntimeError("did not start")
        if key == "exr" and os.path.isdir(cur):
            return cur
        self.n += 1
        out = os.path.join(self.tmp, f"{key}_v{self.n:02d}")
        ticks = [2]

        def busy():
            ticks[0] -= 1
            return ticks[0] > 0
        st["busy"] = busy
        st["result"] = lambda: (os.makedirs(out, exist_ok=True), out)[1]
        return None


class TestRun(unittest.TestCase):
    def _run(self, s, app, **kw):
        done, marks = [], []
        ng.run_script(app, s, on_done=lambda ok, o: done.append((ok, o)),
                      on_node=lambda n, st: marks.append((n, st)), **kw)
        self.assertTrue(app._pipeline_active)
        app.drain()
        return done, marks

    def test_each_node_runs_on_the_output_of_the_one_before(self):
        tmp = tempfile.mkdtemp()
        plate = os.path.join(tmp, "plate")
        os.makedirs(plate)
        s = chain("input", "fixframes", "upscale", "organic", path=plate)
        ng.node(s, "n3")["settings"] = {"vars": {"usc_x": 1}}
        ng.node(s, "n4")["settings"] = {"vars": {"og_bl_int": 0.4}}
        app = FakeApp(tmp)
        done, marks = self._run(s, app)
        ok, out = done[0]
        self.assertTrue(ok)
        self.assertEqual([k for k, _c, _i in app.launched],
                         ["fixframes", "upscale", "organic"])
        self.assertEqual(app.launched[1][1], out["n2"])
        self.assertEqual(app.launched[2][1], out["n3"])
        self.assertTrue(all(i == plate for _k, _c, i in app.launched))  # shot key
        self.assertEqual(app.applied, [{"usc_x": 1}, {"og_bl_int": 0.4}])
        self.assertEqual([m for m in marks if m[0] == "n4"],
                         [("n4", "running"), ("n4", "done")])
        self.assertIsNone(app._pipeline_state)
        self.assertFalse(app._pipeline_active)

    def test_the_same_module_twice_keeps_two_sets_of_settings(self):
        tmp = tempfile.mkdtemp()
        s = chain("input", "organic", "organic", path=tmp)
        ng.node(s, "n2")["settings"] = {"vars": {"og_bl_int": 0.2}}
        ng.node(s, "n3")["settings"] = {"vars": {"og_bl_int": 0.9}}
        app = FakeApp(tmp)
        self._run(s, app)
        self.assertEqual(app.applied, [{"og_bl_int": 0.2}, {"og_bl_int": 0.9}])
        self.assertEqual(app.launched[1][1], os.path.join(tmp, "organic_v01"))

    def test_a_branch_runs_both_arms_from_the_same_output(self):
        tmp = tempfile.mkdtemp()
        s = chain("input", "fixframes", "upscale", path=tmp)
        lens = ng.add_node(s, "organic", 600, 100)
        ng.connect(s, "n2", lens["id"])
        app = FakeApp(tmp)
        done, _ = self._run(s, app)
        self.assertEqual(app.launched[1][1], app.launched[2][1])
        self.assertEqual(sorted(done[0][1]), ["n1", "n2", "n3", lens["id"]])

    def test_input_override_replaces_the_scripts_input(self):
        tmp = tempfile.mkdtemp()
        other = os.path.join(tmp, "other")
        os.makedirs(other)
        s = chain("input", "upscale", path=os.path.join(tmp, "gone"))
        app = FakeApp(tmp)
        done, _ = self._run(s, app, input_override=other)
        self.assertEqual(done[0][1]["n1"], other)
        self.assertEqual(app.launched[0][1], other)

    def test_a_movie_reaching_a_frame_module_is_converted_first(self):
        tmp = tempfile.mkdtemp()
        mov = os.path.join(tmp, "sh.mov")
        open(mov, "w").close()
        s = chain("input", "upscale")            # no converter on the wire
        app = FakeApp(tmp)
        done, _ = self._run(s, app, input_override=mov)
        self.assertEqual([k for k, _c, _i in app.launched], ["exr", "upscale"])
        self.assertEqual(app.launched[1][1], os.path.join(tmp, "exr_v01"))
        self.assertTrue(done[0][0])

    def test_a_failure_stops_the_run_and_marks_the_node(self):
        tmp = tempfile.mkdtemp()
        s = chain("input", "upscale", "organic", path=tmp)
        app = FakeApp(tmp)
        app.fail_on = "upscale"
        done, marks = self._run(s, app)
        self.assertEqual(done[0][0], False)
        self.assertIn(("n2", "failed"), marks)
        self.assertEqual([k for k, _c, _i in app.launched], ["upscale"])
        self.assertTrue(any("did not start" in m for m in app.logs))
        self.assertIsNone(app._pipeline_state)

    def test_problems_and_a_second_run_are_refused(self):
        tmp = tempfile.mkdtemp()
        app = FakeApp(tmp)
        with self.assertRaises(ValueError):
            ng.run_script(app, chain("input", "upscale"))
        app._pipeline_state = {"x": 1}
        with self.assertRaises(RuntimeError):
            ng.run_script(app, chain("input", "upscale", path=tmp))


class OutApp(FakeApp):
    """FakeApp whose modules write real (stand-in) frame files, plus the
    two App helpers collect_output uses."""
    def __init__(self, tmp, frames=3):
        super().__init__(tmp)
        self.frames = frames
        self.layered = []

    def _pipeline_launch(self, key, cur, st):
        self.launched.append((key, cur, st.get("input")))
        self.n += 1
        out = os.path.join(self.tmp, "ADW", f"{key}_v{self.n:02d}")

        def result():
            os.makedirs(out, exist_ok=True)
            for i in range(1, self.frames + 1):
                with open(os.path.join(out, f"{key}.{i:04d}.exr"), "w") as fh:
                    fh.write(f"{key}:{i}")
            with open(os.path.join(out, "_adw_colorspace.json"), "w") as fh:
                fh.write("{}")
            return out
        st["busy"] = lambda: False
        st["result"] = result
        return None

    def _ff_read_frame(self, path):
        return open(path).read()

    def _organic_write_layered(self, dst, src, rgb, half=True, layer=None):
        self.layered.append((os.path.basename(src), layer, rgb))
        with open(dst, "w") as fh:
            fh.write(open(src).read() + f"+{layer}[{rgb}]")
        return dst

    def drain(self):
        import time
        for _ in range(200):
            while self.pending:
                self.pending.pop(0)()
            if self._pipeline_state is None:
                return
            time.sleep(0.01)           # the Output's collecting thread


class TestOutputNode(unittest.TestCase):
    def _plate(self, tmp, n=3):
        plate = os.path.join(tmp, "sh010", "plate")
        os.makedirs(plate)
        for i in range(1, n + 1):
            with open(os.path.join(plate, f"plate.{i:04d}.exr"), "w") as fh:
                fh.write(f"plate:{i}")
        return plate

    def _run(self, s, app, **kw):
        done = []
        ng.run_script(app, s, on_done=lambda ok, o: done.append((ok, o)), **kw)
        app.drain()
        return done[0]

    def test_one_output_folder_and_the_modules_folders_are_gone(self):
        tmp = tempfile.mkdtemp()
        plate = self._plate(tmp)
        s = chain("input", "upscale", "organic", "output", path=plate)
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app)
        self.assertTrue(ok, app.logs)
        final = os.path.join(tmp, "sh010", "StudioToolbox_v01")
        self.assertEqual(out["n4"], final)
        self.assertEqual(sorted(os.listdir(final)),
                         ["StudioToolbox.0001.exr", "StudioToolbox.0002.exr",
                          "StudioToolbox.0003.exr", "_adw_colorspace.json"])
        # Nothing else is left beside the plate: no ADW, no per-module folder.
        self.assertEqual(sorted(os.listdir(os.path.join(tmp, "sh010"))),
                         ["StudioToolbox_v01", "plate"])
        self.assertEqual(len(os.listdir(plate)), 3)          # the input is untouched

    def test_lens_hands_its_input_down_as_a_layer(self):
        tmp = tempfile.mkdtemp()
        plate = self._plate(tmp)
        s = chain("input", "upscale", "organic", "output", path=plate)
        self.assertTrue(ng.node(s, "n3").get("keep_input"))  # Lens: on by default
        self.assertFalse(ng.node(s, "n2").get("keep_input"))
        self.assertEqual(ng.input_layers(s, "n4"), [("lens_in", "n3")])
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app)
        self.assertTrue(ok, app.logs)
        # The layer is what went INTO Lens: the Expansion node's frame.
        self.assertEqual(app.layered[0], ("organic.0001.exr", "lens_in", "upscale:1"))
        f = open(os.path.join(out["n4"], "StudioToolbox.0002.exr")).read()
        self.assertEqual(f, "organic:2+lens_in[upscale:2]")
        # Switched off, the frames are just moved.
        s2 = chain("input", "organic", "output", path=plate)
        ng.node(s2, "n2").pop("keep_input")
        app2 = OutApp(os.path.join(tmp, "sh010"))
        ok, out2 = self._run(s2, app2)
        self.assertEqual(app2.layered, [])
        self.assertTrue(out2["n3"].endswith("StudioToolbox_v02"))  # next version

    def test_two_lens_nodes_get_numbered_layers(self):
        s = chain("input", "organic", "detail", "organic", "output")
        ng.node(s, "n3")["keep_input"] = True
        self.assertEqual(ng.input_layers(s, "n5"),
                         [("lens_in", "n2"), ("detail_in", "n3"), ("lens2_in", "n4")])

    def test_a_layer_that_does_not_line_up_is_left_out(self):
        tmp = tempfile.mkdtemp()
        a, b, out = (os.path.join(tmp, x) for x in ("a", "b", "out"))
        for d, n in ((a, 3), (b, 2)):
            os.makedirs(d)
            for i in range(1, n + 1):
                open(os.path.join(d, f"f.{i:04d}.exr"), "w").close()
        logs = []
        app = OutApp(tmp)
        ng.collect_output(app, a, out, layers=[("lens_in", b)], move=False,
                          log=logs.append)
        self.assertEqual(app.layered, [])
        self.assertTrue(any("left out" in m for m in logs))
        self.assertEqual(len(ng.frame_files(a)), 3)          # move=False: copied
        self.assertEqual(len(ng.frame_files(out)), 3)

    def test_output_options_folder_name_keep_and_override(self):
        tmp = tempfile.mkdtemp()
        plate = self._plate(tmp)
        chosen = os.path.join(tmp, "deliver")
        s = chain("input", "upscale", "output", path=plate)
        ng.node(s, "n3").update(path=chosen, name="sh010_final",
                                keep_intermediates=True)
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app)
        self.assertEqual(out["n3"], chosen)
        self.assertIn("sh010_final.0001.exr", os.listdir(chosen))
        self.assertTrue(os.path.isdir(os.path.join(tmp, "sh010", "ADW", "upscale_v01")))
        other = os.path.join(tmp, "cli")
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app, output_override=other)
        self.assertEqual(out["n3"], other)

    def test_an_input_wired_straight_to_output_is_copied_never_moved(self):
        tmp = tempfile.mkdtemp()
        plate = self._plate(tmp)
        s = chain("input", "output", path=plate)
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app)
        self.assertTrue(ok, app.logs)
        self.assertEqual(len(os.listdir(plate)), 3)
        self.assertEqual(len(ng.frame_files(out["n2"])), 3)

    def test_only_folders_born_in_the_run_are_removed(self):
        import time
        tmp = tempfile.mkdtemp()
        old = os.path.join(tmp, "EXR"); os.makedirs(old)
        keep = os.path.join(tmp, "plate"); os.makedirs(keep)
        t0 = time.time() + 30                               # "run started" after them
        self.assertEqual(ng.remove_made_folders([old, keep], since=t0), [])
        new = os.path.join(tmp, "ADW", "EXPAND_v01"); os.makedirs(new)
        gone = ng.remove_made_folders([new, keep], keep=[keep], since=time.time() - 5)
        self.assertEqual(gone, [new])
        self.assertFalse(os.path.exists(os.path.join(tmp, "ADW")))   # emptied
        self.assertTrue(os.path.isdir(keep))

    def test_output_is_the_end_of_a_chain(self):
        s = chain("input", "upscale", "output")
        with self.assertRaises(ValueError):
            ng.connect(s, "n3", "n2")
        self.assertEqual(ng.frame_number("Lens_Studio.0042.exr", 0), 42)
        self.assertEqual(ng.frame_number("noframe.exr", 4), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
