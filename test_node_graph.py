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


if __name__ == "__main__":
    unittest.main(verbosity=2)
