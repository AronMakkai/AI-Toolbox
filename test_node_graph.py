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
    """A script whose stream is Input -> the given node types ->
    Output. Returns (script, [ids of those nodes, in order])."""
    s = ng.new_script("t")
    if path:
        ng.the(s, "input")["path"] = path
    prev, ids = ng.the(s, "input")["id"], []
    for t in types:
        n = ng.insert_after(s, prev, t)
        prev = n["id"]
        ids.append(prev)
    return s, ids


IN, OUT = "n1", "n2"          # new_script() always makes them first


class TestScript(unittest.TestCase):
    def test_a_script_always_has_one_input_and_one_output(self):
        s = ng.new_script()
        self.assertEqual([n["type"] for n in s["nodes"]], ["input", "output"])
        self.assertEqual(s["edges"], [[IN, OUT]])
        self.assertFalse(ng.remove_node(s, IN))              # they stay
        self.assertFalse(ng.remove_node(s, OUT))
        self.assertNotIn("input", ng.ADDABLE)
        self.assertNotIn("output", ng.ADDABLE)
        self.assertIn("merge", ng.ADDABLE)
        # An older, free-form script is brought to this shape on load.
        old = {"kind": ng.SCRIPT_KIND, "nodes": [
            {"id": "a", "type": "input", "x": 3, "y": 9, "path": "/p"},
            {"id": "b", "type": "upscale", "x": 200, "y": 9},
            {"id": "c", "type": "input", "x": 3, "y": 90}],
            "edges": [("a", "b")]}
        ng.normalise(old)
        self.assertEqual(sorted(n["type"] for n in old["nodes"]),
                         ["input", "output", "upscale"])
        self.assertTrue(all("x" not in n for n in old["nodes"]))
        out = ng.the(old, "output")["id"]
        self.assertEqual(ng.source_of(old, out), "b")        # joined to the end

    def test_nodes_are_laid_out_by_the_wires_evenly(self):
        s, ids = chain("fixframes", "upscale", "detail", "organic", "upstudio")
        lay = ng.layout(s)
        self.assertEqual([lay["col"][i] for i in [IN] + ids + [OUT]],
                         [0, 1, 2, 3, 4, 5, 6])              # one column each
        self.assertEqual(set(lay["row"].values()), {0})      # one row
        self.assertEqual(lay["rows"], 1)
        self.assertTrue(all("x" not in n for n in s["nodes"]))

    def test_insert_goes_after_a_node_and_delete_closes_the_gap(self):
        s, (a, b) = chain("fixframes", "organic")
        m = ng.insert_after(s, a, "upscale")
        self.assertEqual(ng.order(s), [IN, a, m["id"], b, OUT])
        ng.remove_node(s, m["id"])
        self.assertEqual(ng.order(s), [IN, a, b, OUT])
        ng.remove_node(s, a)
        ng.remove_node(s, b)
        self.assertEqual(s["edges"], [[IN, OUT]])

    def test_a_branch_stacks_on_the_row_below(self):
        s, (a, b) = chain("fixframes", "upscale")
        l1 = ng.branch_from(s, b, "organic")
        l2 = ng.branch_from(s, b, "organic")
        l1b = ng.insert_after(s, l1["id"], "detail")
        lay = ng.layout(s)
        self.assertEqual(lay["row"][b], 0)
        self.assertEqual(lay["row"][l1["id"]], 1)
        self.assertEqual(lay["row"][l1b["id"]], 1)           # carries on its row
        self.assertEqual(lay["row"][l2["id"]], 2)
        self.assertEqual(lay["rows"], 3)
        self.assertEqual(lay["row"][OUT], 0)
        # Adding to the stream after the branch point keeps the rows.
        ng.insert_after(s, b, "detail")
        lay = ng.layout(s)
        self.assertEqual((lay["row"][l1["id"]], lay["row"][l2["id"]]), (1, 2))

    def test_exr_merge_brings_branches_back_as_named_layers(self):
        s, (a, b) = chain("fixframes", "upscale")
        l1 = ng.branch_from(s, b, "organic")
        l2 = ng.branch_from(s, b, "organic")
        m1 = ng.merge_back(s, l1["id"], "lens smudge")
        m2 = ng.merge_back(s, l2["id"], "Aberration!")
        self.assertEqual((m1["layer"], m2["layer"]), ("lens_smudge", "Aberration"))
        self.assertEqual(ng.source_of(s, m1["id"]), b)       # on the stream
        self.assertEqual(ng.layer_source_of(s, m1["id"]), l1["id"])
        self.assertEqual(ng.source_of(s, m2["id"]), m1["id"])
        self.assertEqual(ng.source_of(s, OUT), m2["id"])
        lay = ng.layout(s)
        self.assertEqual((lay["row"][m1["id"]], lay["row"][m2["id"]]), (0, 0))
        self.assertGreater(lay["col"][m1["id"]], lay["col"][l1["id"]])
        # Both arms run before the merge that needs them.
        o = ng.order(s)
        self.assertLess(o.index(l1["id"]), o.index(m1["id"]))
        self.assertLess(o.index(l2["id"]), o.index(m2["id"]))
        self.assertEqual(o[-1], OUT)
        tmp = tempfile.mkdtemp()
        self.assertEqual(ng.check(s, tmp), [])
        with self.assertRaises(ValueError):
            ng.merge_back(s, a)                              # not on a branch
        with self.assertRaises(ValueError):
            ng.connect(s, l1["id"], a, "layer")              # only a merge has one

    def test_check_names_what_stops_a_run(self):
        tmp = tempfile.mkdtemp()
        s, (a,) = chain("upscale")
        self.assertTrue(any("Choose a shot" in p for p in ng.check(s)))
        self.assertTrue(any("not found" in p for p in ng.check(s, "/nope/x.mov")))
        self.assertEqual(ng.check(s, tmp), [])
        m = ng.insert_after(s, a, "merge")
        self.assertTrue(any("nothing wired to its layer input" in p
                            for p in ng.check(s, tmp)))
        b = ng.branch_from(s, a, "organic")
        ng.connect(s, b["id"], m["id"], "layer")
        self.assertEqual(ng.check(s, tmp), [])
        b2 = ng.branch_from(s, a, "organic")
        ng.merge_back(s, b2["id"], m["layer"])
        self.assertTrue(any("both write the layer" in p for p in ng.check(s, tmp)))

    def test_wire_colour_and_the_automatic_converter(self):
        s, (a, b) = chain("fixframes", "upscale")
        self.assertIsNone(ng.kind_of(s, IN))                 # nothing chosen: grey
        ng.the(s, "input")["path"] = "/jobs/sh010/plate"
        self.assertEqual(ng.kind_of(s, IN), "exr")           # yellow
        self.assertEqual(ng.enforce_converters(s), [])
        ng.the(s, "input")["path"] = "/jobs/sh010/plate.mov"
        self.assertEqual(ng.kind_of(s, IN), "mov")           # red
        added = ng.enforce_converters(s)
        self.assertEqual(len(added), 1)
        self.assertEqual(ng.node(s, added[0])["type"], "exr")
        self.assertEqual(ng.order(s), [IN, added[0], a, b, OUT])
        self.assertEqual(ng.kind_of(s, added[0]), "exr")
        self.assertEqual(ng.enforce_converters(s), [])       # once
        self.assertNotEqual(ng.COL_MOV, ng.COL_EXR)
        # A branch straight off a movie Input gets its own converter.
        s2 = ng.new_script()
        ng.the(s2, "input")["path"] = "/a/b.mov"
        br = ng.branch_from(s2, IN, "organic")
        self.assertEqual(ng.node(s2, ng.source_of(s2, br["id"]))["type"], "exr")

    def test_no_loops_and_one_wire_per_input(self):
        s, (a, b) = chain("upscale", "organic")
        with self.assertRaises(ValueError):
            ng.connect(s, b, a)                              # loop
        with self.assertRaises(ValueError):
            ng.connect(s, a, IN)
        with self.assertRaises(ValueError):
            ng.connect(s, OUT, a)
        ng.connect(s, a, OUT)                                # replaces b -> Output
        self.assertEqual(ng.source_of(s, OUT), a)

    def test_a_merge_added_as_a_branch_can_be_wired_into_the_output(self):
        """What a user built by hand: Fix -> Expansion -> Output, a Lens
        branch off Fix, and an EXR Merge added as a BRANCH of Expansion
        (so it dead-ends) with the Lens on its layer. Dragging the
        Merge onto the Output must put it in the stream."""
        s, (fix, exp) = chain("fixframes", "upscale")
        lens = ng.branch_from(s, fix, "organic")
        m = ng.branch_from(s, exp, "merge")
        ng.connect(s, lens["id"], m["id"], "layer")
        self.assertEqual(ng.layout(s)["row"][m["id"]], 1)    # the dead end
        self.assertEqual(ng.source_of(s, OUT), exp)
        ng.connect(s, m["id"], OUT)                          # the drag
        self.assertEqual(ng.source_of(s, OUT), m["id"])
        lay = ng.layout(s)
        self.assertEqual(lay["row"][m["id"]], 0)             # on the stream now
        self.assertEqual(lay["row"][lens["id"]], 1)
        self.assertEqual(ng.order(s)[-2:], [m["id"], OUT])
        self.assertEqual(ng.check(s, tempfile.mkdtemp()), [])
        # ...and the wire into the Output can be taken away again.
        ng.disconnect(s, m["id"], OUT, "in")
        self.assertIsNone(ng.source_of(s, OUT))
        self.assertTrue(any("Nothing reaches the Output" in p
                            for p in ng.check(s, tempfile.mkdtemp())))
        ng.layout(s)                                         # still lays out

    def test_script_file_roundtrip(self):
        tmp = tempfile.mkdtemp()
        s, (a,) = chain("organic", path="/jobs/sh010/plate")
        ng.node(s, a)["settings"] = {"vars": {"og_bl_int": 0.4},
                                     "state": {"mute": {"veil": True}}}
        br = ng.branch_from(s, a, "organic")
        ng.merge_back(s, br["id"], "glow")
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

    def _adw_output_root(self, folder):
        return os.path.join(self.tmp, "ADW")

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
        """These tests are about the modules: the Output's file work
        (TestOutputNode) is stood in for by a pass-through."""
        import unittest.mock as um
        done, marks = [], []

        def passthrough(app_, st, n, cur):
            st["busy"] = lambda: False
            st["result"] = lambda: cur
        with um.patch.object(ng, "_start_output", passthrough):
            ng.run_script(app, s, on_done=lambda ok, o: done.append((ok, o)),
                          on_node=lambda n, st: marks.append((n, st)), **kw)
            self.assertTrue(app._pipeline_active)
            app.drain()
        return done, marks

    def _noout(self, s):
        return s

    def test_each_node_runs_on_the_output_of_the_one_before(self):
        tmp = tempfile.mkdtemp()
        plate = os.path.join(tmp, "plate")
        os.makedirs(plate)
        s, (a, b, c) = chain("fixframes", "upscale", "organic", path=plate)
        self._noout(s)
        ng.node(s, b)["settings"] = {"vars": {"usc_x": 1}}
        ng.node(s, c)["settings"] = {"vars": {"og_bl_int": 0.4}}
        app = FakeApp(tmp)
        done, marks = self._run(s, app)
        ok, out = done[0]
        self.assertTrue(ok)
        self.assertEqual([k for k, _c, _i in app.launched],
                         ["fixframes", "upscale", "organic"])
        self.assertEqual(app.launched[1][1], out[a])
        self.assertEqual(app.launched[2][1], out[b])
        self.assertTrue(all(i == plate for _k, _c, i in app.launched))  # shot key
        self.assertEqual(app.applied, [{"usc_x": 1}, {"og_bl_int": 0.4}])
        self.assertEqual([m for m in marks if m[0] == c],
                         [(c, "running"), (c, "done")])
        self.assertIsNone(app._pipeline_state)
        self.assertFalse(app._pipeline_active)

    def test_the_same_module_twice_keeps_two_sets_of_settings(self):
        tmp = tempfile.mkdtemp()
        s, (a, b) = chain("organic", "organic", path=tmp)
        self._noout(s)
        ng.node(s, a)["settings"] = {"vars": {"og_bl_int": 0.2}}
        ng.node(s, b)["settings"] = {"vars": {"og_bl_int": 0.9}}
        app = FakeApp(tmp)
        self._run(s, app)
        self.assertEqual(app.applied, [{"og_bl_int": 0.2}, {"og_bl_int": 0.9}])
        self.assertEqual(app.launched[1][1], os.path.join(tmp, "organic_v01"))

    def test_a_branch_runs_both_arms_from_the_same_output(self):
        tmp = tempfile.mkdtemp()
        s, (a, b) = chain("fixframes", "upscale", path=tmp)
        self._noout(s)
        lens = ng.branch_from(s, a, "organic")
        app = FakeApp(tmp)
        done, _ = self._run(s, app)
        srcs = {k: c for k, c, _i in app.launched}
        self.assertEqual(srcs["upscale"], srcs["organic"])
        self.assertEqual(sorted(done[0][1]), sorted([IN, a, b, lens["id"], OUT]))

    def test_input_override_replaces_the_scripts_input(self):
        tmp = tempfile.mkdtemp()
        other = os.path.join(tmp, "other")
        os.makedirs(other)
        s, _ = chain("upscale", path=os.path.join(tmp, "gone"))
        self._noout(s)
        app = FakeApp(tmp)
        done, _ = self._run(s, app, input_override=other)
        self.assertEqual(done[0][1][IN], other)
        self.assertEqual(app.launched[0][1], other)

    def test_a_movie_reaching_a_frame_module_is_converted_first(self):
        tmp = tempfile.mkdtemp()
        mov = os.path.join(tmp, "sh.mov")
        open(mov, "w").close()
        s, _ = chain("upscale")                  # no converter on the wire
        self._noout(s)
        app = FakeApp(tmp)
        done, _ = self._run(s, app, input_override=mov)
        self.assertEqual([k for k, _c, _i in app.launched], ["exr", "upscale"])
        self.assertEqual(app.launched[1][1], os.path.join(tmp, "exr_v01"))
        self.assertTrue(done[0][0])

    def test_a_failure_stops_the_run_and_marks_the_node(self):
        tmp = tempfile.mkdtemp()
        s, (a, b) = chain("upscale", "organic", path=tmp)
        app = FakeApp(tmp)
        app.fail_on = "upscale"
        done, marks = self._run(s, app)
        self.assertEqual(done[0][0], False)
        self.assertIn((a, "failed"), marks)
        self.assertEqual([k for k, _c, _i in app.launched], ["upscale"])
        self.assertTrue(any("did not start" in m for m in app.logs))
        self.assertIsNone(app._pipeline_state)

    def test_problems_and_a_second_run_are_refused(self):
        tmp = tempfile.mkdtemp()
        app = FakeApp(tmp)
        with self.assertRaises(ValueError):
            ng.run_script(app, chain("upscale")[0])
        app._pipeline_state = {"x": 1}
        with self.assertRaises(RuntimeError):
            ng.run_script(app, chain("upscale", path=tmp)[0])


class OutApp(FakeApp):
    """FakeApp whose modules write real (stand-in) frame files, plus the
    two App helpers the Output and the EXR Merge use."""
    def __init__(self, tmp, frames=3):
        super().__init__(tmp)
        self.frames = frames
        self.layered = []

    def _pipeline_launch(self, key, cur, st):
        self.launched.append((key, cur, st.get("input")))
        self.n += 1
        out = os.path.join(self.tmp, "ADW", f"{key}_v{self.n:02d}")
        tag = f"{key}{self.n}"

        def result():
            os.makedirs(out, exist_ok=True)
            for i in range(1, self.frames + 1):
                with open(os.path.join(out, f"{key}.{i:04d}.exr"), "w") as fh:
                    fh.write(f"{tag}:{i}")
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
        body = open(src).read()
        with open(dst, "w") as fh:
            fh.write(body + f"+{layer}[{rgb}]")
        return dst

    def drain(self):
        import time
        for _ in range(400):
            while self.pending:
                self.pending.pop(0)()
            if self._pipeline_state is None:
                return
            time.sleep(0.01)           # a collecting / merging thread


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
        s, _ = chain("upscale", "organic", path=plate)
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app)
        self.assertTrue(ok, app.logs)
        final = os.path.join(tmp, "sh010", "StudioToolbox_v01")
        self.assertEqual(out[OUT], final)
        self.assertEqual(sorted(os.listdir(final)),
                         ["StudioToolbox.0001.exr", "StudioToolbox.0002.exr",
                          "StudioToolbox.0003.exr", "_adw_colorspace.json"])
        self.assertEqual(sorted(os.listdir(os.path.join(tmp, "sh010"))),
                         ["StudioToolbox_v01", "plate"])
        self.assertEqual(len(os.listdir(plate)), 3)          # the input is untouched

    def test_executing_a_node_caches_it_and_a_run_does_not_redo_it(self):
        tmp = tempfile.mkdtemp()
        plate = self._plate(tmp)
        s, (a, b) = chain("upscale", "organic", path=plate)
        app = OutApp(os.path.join(tmp, "sh010"))
        cache = {}
        ok, out = self._run(s, app, upto=a, cache=cache)       # execute Expansion only
        self.assertTrue(ok, app.logs)
        self.assertEqual([k for k, _c, _i in app.launched], ["upscale"])
        self.assertNotIn(OUT, out)                              # no Output written
        self.assertEqual(list(cache), [a])
        self.assertTrue(os.path.isdir(cache[a]["path"]))        # and nothing tidied
        marks = []
        ok, out = self._run(s, app, cache=cache,
                            on_node=lambda i, st: marks.append((i, st)))
        self.assertTrue(ok, app.logs)
        self.assertEqual([k for k, _c, _i in app.launched], ["upscale", "organic"])
        self.assertIn((a, "cached"), marks)
        self.assertEqual(app.launched[1][1], cache[a]["path"])  # Lens read the cache
        self.assertTrue(os.path.isdir(cache[a]["path"]))        # a run leaves it be
        self.assertEqual(open(os.path.join(out[OUT], "StudioToolbox.0001.exr")).read()[:8],
                         "organic2")
        # A change to the node, or to anything before it, makes it stale.
        sig = cache[a]["sig"]
        self.assertEqual(ng.node_signature(s, a, plate), sig)
        ng.node(s, a)["settings"] = {"vars": {"usc_scale": 4}}
        self.assertNotEqual(ng.node_signature(s, a, plate), sig)
        self.assertIsNone(ng.cache_hit(cache, a, ng.node_signature(s, a, plate)))
        self.assertNotEqual(ng.node_signature(s, a, plate + "2"), sig)
        ok, out = self._run(s, app, cache=cache)
        self.assertEqual([k for k, _c, _i in app.launched][-2:], ["upscale", "organic"])
        # Only what is wired to the Input can be executed.
        lone = ng.add_node(s, "detail")
        with self.assertRaises(ValueError):
            ng.run_script(app, s, upto=lone["id"], cache=cache)

    def test_two_lens_branches_become_two_layers_of_the_stream(self):
        """The case the Merge exists for: Expansion, then one Lens
        branch merged as "lens_smudge" and another as "aberration"."""
        tmp = tempfile.mkdtemp()
        plate = self._plate(tmp)
        s, (exp,) = chain("upscale", path=plate)
        l1 = ng.branch_from(s, exp, "organic")
        l2 = ng.branch_from(s, exp, "organic")
        ng.node(s, l1["id"])["settings"] = {"vars": {"og_sm_int": 1.0}}
        ng.node(s, l2["id"])["settings"] = {"vars": {"og_ca_int": 1.0}}
        ng.merge_back(s, l1["id"], "lens smudge")
        ng.merge_back(s, l2["id"], "aberration")
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app)
        self.assertTrue(ok, app.logs)
        self.assertEqual(app.applied, [{"og_sm_int": 1.0}, {"og_ca_int": 1.0}])
        f = open(os.path.join(out[OUT], "StudioToolbox.0002.exr")).read()
        # Main image = the Expansion frame; each branch rides as its layer.
        self.assertEqual(f, "upscale1:2+lens_smudge[organic2:2]+aberration[organic3:2]")
        # ...and the run left one folder behind, not five.
        self.assertEqual(sorted(os.listdir(os.path.join(tmp, "sh010"))),
                         ["StudioToolbox_v01", "plate"])

    def test_a_branch_that_does_not_fit_stops_the_merge(self):
        tmp = tempfile.mkdtemp()
        a, b, out = (os.path.join(tmp, x) for x in ("a", "b", "out"))
        for d, n in ((a, 3), (b, 2)):
            os.makedirs(d)
            for i in range(1, n + 1):
                open(os.path.join(d, f"f.{i:04d}.exr"), "w").close()
        with self.assertRaises(RuntimeError) as cm:
            ng.merge_layer(OutApp(tmp), a, b, out, "glow")
        self.assertIn("2 frame(s), the stream 3", str(cm.exception))
        self.assertEqual(ng.clean_layer(" lens smudge "), "lens_smudge")
        self.assertEqual(ng.clean_layer(""), "layer")

    def test_lens_on_the_stream_hands_its_input_down_as_a_layer(self):
        tmp = tempfile.mkdtemp()
        plate = self._plate(tmp)
        s, (exp, lens) = chain("upscale", "organic", path=plate)
        self.assertTrue(ng.node(s, lens).get("keep_input"))  # Lens: on by default
        self.assertFalse(ng.node(s, exp).get("keep_input"))
        self.assertEqual(ng.input_layers(s, OUT), [("lens_in", lens)])
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app)
        self.assertTrue(ok, app.logs)
        f = open(os.path.join(out[OUT], "StudioToolbox.0002.exr")).read()
        self.assertEqual(f, "organic2:2+lens_in[upscale1:2]")
        # A Lens on a BRANCH is not on the stream: no lens_in from it.
        s2, (e2,) = chain("upscale", path=plate)
        br = ng.branch_from(s2, e2, "organic")
        ng.merge_back(s2, br["id"], "glow")
        self.assertEqual(ng.input_layers(s2, OUT), [])

    def test_output_options_folder_name_keep_and_override(self):
        tmp = tempfile.mkdtemp()
        plate = self._plate(tmp)
        chosen = os.path.join(tmp, "deliver")
        s, _ = chain("upscale", path=plate)
        ng.the(s, "output").update(path=chosen, name="sh010_final",
                                   keep_intermediates=True)
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app)
        self.assertEqual(out[OUT], chosen)
        self.assertIn("sh010_final.0001.exr", os.listdir(chosen))
        self.assertTrue(os.path.isdir(os.path.join(tmp, "sh010", "ADW", "upscale_v01")))
        other = os.path.join(tmp, "cli")
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app, output_override=other)
        self.assertEqual(out[OUT], other)

    def test_input_straight_to_output_is_copied_never_moved(self):
        tmp = tempfile.mkdtemp()
        plate = self._plate(tmp)
        s = ng.new_script()
        ng.the(s, "input")["path"] = plate
        app = OutApp(os.path.join(tmp, "sh010"))
        ok, out = self._run(s, app)
        self.assertTrue(ok, app.logs)
        self.assertEqual(len(os.listdir(plate)), 3)
        self.assertEqual(len(ng.frame_files(out[OUT])), 3)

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
        self.assertEqual(ng.frame_number("Lens_Studio.0042.exr", 0), 42)
        self.assertEqual(ng.frame_number("noframe.exr", 4), 5)


class TestModelHoldsUnderAnyEdit(unittest.TestCase):
    """What a random-edit fuzz of the script model turned up."""

    def test_a_deleted_output_wire_stays_deleted_after_save_and_load(self):
        import tempfile
        s = ng.new_script("t")
        a = ng.insert_after(s, "n1", "upscale")
        out = ng.the(s, "output")["id"]
        ng.disconnect(s, a["id"], out)
        p = os.path.join(tempfile.mkdtemp(), "t.stscript")
        ng.write_script(s, p)
        back = ng.read_script(p)
        self.assertIsNone(ng.source_of(back, out))
        self.assertTrue(ng.check(back, tempfile.gettempdir()))  # and Run says so
        # A script from before there was an Output still gets one, wired.
        old = {"kind": s["kind"], "version": 1, "name": "old",
               "nodes": [{"id": "n1", "type": "input"},
                         {"id": "n2", "type": "upscale"}], "edges": [["n1", "n2"]]}
        ng.normalise(old)
        self.assertEqual(ng.source_of(old, ng.the(old, "output")["id"]), "n2")

    def test_nothing_goes_after_the_output_or_duplicates_the_blocks(self):
        s = ng.new_script("t")
        out = ng.the(s, "output")["id"]
        for fn, args in ((ng.insert_after, (s, out, "upscale")),
                         (ng.branch_from, (s, out, "upscale")),
                         (ng.insert_after, (s, "n1", "output")),
                         (ng.branch_from, (s, "n1", "input")),
                         (ng.merge_back, (s, out, "x")),
                         (ng.merge_back, (s, "n1", "x"))):
            with self.assertRaises(ValueError):
                fn(*args)
        self.assertEqual(len(s["nodes"]), 2)

    def test_merge_on_a_cut_off_stream_cannot_make_a_loop(self):
        s = ng.new_script("t")
        a = ng.insert_after(s, "n1", "upscale")
        b = ng.insert_after(s, a["id"], "detail")
        c = ng.insert_after(s, b["id"], "organic")
        ng.disconnect(s, "n1", a["id"])            # a -> b -> c is an island now
        lay = ng.layout(s)["row"]
        self.assertEqual(len({lay[a["id"]], lay[b["id"]], lay[c["id"]]}), 1)
        with self.assertRaises(ValueError):
            ng.merge_back(s, c["id"], "x")
        for e in s["edges"]:
            self.assertFalse(ng.is_upstream(s, e[1], e[0]), e)

    def test_an_island_is_laid_out_from_its_first_node(self):
        # The island's head comes AFTER its tail in the node list.
        s = ng.new_script("t")
        tail = ng.add_node(s, "detail")
        head = ng.add_node(s, "upscale")
        s["edges"].append([head["id"], tail["id"]])
        lay = ng.layout(s)
        self.assertEqual(lay["row"][head["id"]], lay["row"][tail["id"]])
        self.assertLess(lay["col"][head["id"]], lay["col"][tail["id"]])

    def test_sam3_and_paint_are_nodes_marked_as_one_shots_work(self):
        self.assertIn("sam", ng.ADDABLE)
        self.assertEqual(ng._MODULE["sam"], "sam")
        self.assertEqual(ng.SHOT_ONLY, ("smudge", "samshot"))
        # two SAM 3 nodes on the one module: words only, and per shot
        self.assertIn("samshot", ng.ADDABLE)
        self.assertEqual(ng._MODULE["samshot"], "sam")
        self.assertNotIn("sam", ng.SHOT_SPECIFIC)
        self.assertTrue(set(ng.SHOT_ONLY) <= set(ng.SHOT_SPECIFIC))
        src = open(ng.__file__, encoding="utf-8").read()
        self.assertNotIn('("SAM 3", "sam"), ("Paint", "smudge")', src)  # no toolbar links
        # The Input, Output and EXR Merge show a panel on the left as well.
        for name in ("_make_block_tab", "_block_panel", "_block_refresh"):
            self.assertTrue(hasattr(ng.NodeGraphUI, name), name)
        self.assertIn("self.app.show(self.BLOCK_TAB)", src)
        s = ng.new_script("t")
        ng.the(s, "input")["path"] = "/a/shot.mov"
        n = ng.insert_after(s, "n1", "sam")        # a movie is converted first
        self.assertEqual(ng.node(s, ng.source_of(s, n["id"]))["type"], "exr")


class TestColourAtTheEnds(unittest.TestCase):
    """Colour is the Input's and the Output's business; between them
    everything is ACEScg."""

    @classmethod
    def setUpClass(cls):
        try:
            import numpy, OpenEXR, Imath   # noqa: F401
            import ai_toolbox
            cls.App = ai_toolbox.App
        except Exception as ex:             # no OpenEXR / no Tk here
            raise unittest.SkipTest(str(ex))

    def _exr(self, path, planes, half=False):
        self.App._exr_write_planes(path, planes, half=half)

    def test_into_the_working_space_and_back_out(self):
        import numpy as np
        App = self.App
        tmp = tempfile.mkdtemp()
        plate = os.path.join(tmp, "plate")
        os.makedirs(plate)
        rng = np.random.default_rng(3)
        rgb = (rng.random((6, 8, 3)) * 2.0).astype(np.float32)     # above white too
        matte = rng.random((6, 8)).astype(np.float32)
        side = rng.random((6, 8, 3)).astype(np.float32)
        planes = {"R": rgb[:, :, 0], "G": rgb[:, :, 1], "B": rgb[:, :, 2],
                  "A": matte, "BlowMask": matte * 0.5,
                  "lens.R": side[:, :, 0], "lens.G": side[:, :, 1],
                  "lens.B": side[:, :, 2]}
        for i in (1, 2):
            self._exr(os.path.join(plate, f"p.{i:04d}.exr"), planes)
        work = ng.to_working(App, plate, "linear", os.path.join(tmp, "work"))
        self.assertEqual(App._cs_tagged_key(work), "acescg")       # every node's Auto
        self.assertEqual(ng.frame_files(work), ["p.0001.exr", "p.0002.exr"])
        import OpenEXR, Imath
        f = OpenEXR.InputFile(os.path.join(work, "p.0001.exr"))
        chans = f.header()["channels"]
        self.assertEqual(sorted(chans), sorted(planes))             # nothing lost
        self.assertIn("FLOAT", str(chans["R"].type).upper())        # 32-bit stays 32-bit
        fl = Imath.PixelType(Imath.PixelType.FLOAT)
        get = lambda c: np.frombuffer(f.channel(c, fl), np.float32).reshape(6, 8)
        got = np.dstack([get(c) for c in "RGB"])
        np.testing.assert_allclose(got, App._cs_convert(rgb, "linear", "acescg"),
                                   atol=1e-5)
        np.testing.assert_allclose(get("A"), matte, atol=1e-6)      # data, untouched
        np.testing.assert_allclose(get("BlowMask"), matte * 0.5, atol=1e-6)
        np.testing.assert_allclose(
            np.dstack([get("lens." + c) for c in "RGB"]),
            App._cs_convert(side, "linear", "acescg"), atol=1e-5)   # a layer is colour
        f.close()
        self.assertFalse(App._exr_is_aces(os.path.join(work, "p.0001.exr")))
        # ...and out again: ACES2065-1, tagged in the file and beside it.
        out = ng.collect_output(App, work, os.path.join(tmp, "out"), "Final",
                                move=False, convert=("acescg", "aces"))
        f1 = os.path.join(out, "Final.0001.exr")
        self.assertTrue(App._exr_is_aces(f1))
        self.assertEqual(App._cs_tagged_key(out), "aces")
        f = OpenEXR.InputFile(f1)
        back = np.dstack([np.frombuffer(f.channel(c, fl), np.float32).reshape(6, 8)
                          for c in "RGB"])
        f.close()
        np.testing.assert_allclose(back, App._cs_convert(rgb, "linear", "aces"),
                                   atol=1e-4)
        # Same space in and out: the frames are the plate's own again.
        out2 = ng.collect_output(App, work, os.path.join(tmp, "out2"), "Final",
                                 move=False, convert=("acescg", "linear"))
        f = OpenEXR.InputFile(os.path.join(out2, "Final.0002.exr"))
        back = np.dstack([np.frombuffer(f.channel(c, fl), np.float32).reshape(6, 8)
                          for c in "RGB"])
        f.close()
        np.testing.assert_allclose(back, rgb, atol=1e-4)

    def test_the_modules_own_colour_controls_are_held(self):
        class V:
            def __init__(self, v): self.v, self.sets = v, 0
            def get(self): return self.v
            def set(self, v): self.v, self.sets = v, self.sets + 1

        class A:
            CS_AUTO, CS_SAME = "Auto", "Same as input"
            CS_NAMES = {"acescg": "Working ACEScg (AP1)"}
        a = A()
        a.usc_in_var, a.usc_cs_out_var = V("Display sRGB"), V("Same as input")
        a.exr_csp_var, a.exr_out_var = V("Auto"), V("Scene-linear Rec.709")
        ng.force_working_colour(a, "upscale")
        self.assertEqual((a.usc_in_var.get(), a.usc_cs_out_var.get()),
                         ("Auto", "Same as input"))
        self.assertEqual(a.usc_cs_out_var.sets, 0)       # untouched when already right
        a._ng_in_colour = "Display PQ / Rec.2020"        # what the Input node says
        ng.force_working_colour(a, "exr")
        self.assertEqual((a.exr_csp_var.get(), a.exr_out_var.get()),
                         ("Display PQ / Rec.2020", "Working ACEScg (AP1)"))
        self.assertEqual(set(ng.CS_VARS), set(m for m in ng._MODULE.values() if m))
        # A node opened on the Input's own files reads them as the Input
        # says (what the Input shows is what the node shows); on a
        # node's result or the working copy it reads the tag (Auto).
        a.ff_cs_var, a.ff_cs_out_var = V("Auto"), V("Same as input")
        a._ng_in_colour = "Scene-linear Rec.709"
        ng.force_working_colour(a, "fixframes", raw=True)
        self.assertEqual(a.ff_cs_var.get(), "Scene-linear Rec.709")
        ng.force_working_colour(a, "fixframes")
        self.assertEqual(a.ff_cs_var.get(), "Auto")
        a._ng_in_colour = None
        ng.force_working_colour(a, "fixframes", raw=True)
        self.assertEqual(a.ff_cs_var.get(), "Auto")
        # ...and those controls are not part of what a node stores.
        class C:
            def _pipeline_prefixes(self, m): return ("ff",)
            def _project_collect_vars(self, pre):
                return {"ff_cs_var": "x", "ff_cs_out_var": "y", "ff_sens": 1.0}
            def _pipeline_state_collect(self, m): return None
        self.assertEqual(ng.collect_settings(C(), "fixframes"), {"vars": {"ff_sens": 1.0}})
        # The Input's colour is part of what a cached result depends on.
        s, (n,) = chain("upscale", path="/a/plate")
        sig = ng.node_signature(s, n, "/a/plate")
        ng.the(s, "input")["colour"] = "Display sRGB"
        self.assertNotEqual(ng.node_signature(s, n, "/a/plate"), sig)


class TestRunOnAFewFrames(unittest.TestCase):
    """Run to Selected renders the frames around the playhead; a model
    with a floor widens the span; hand work on the clip takes all."""

    def test_only_the_frame_the_playhead_is_on(self):
        sc, (a,) = chain("organic")
        self.assertEqual(ng.run_window(sc, a, 20, 100), ((20, 21), ""))

    def test_held_inside_the_shot_at_its_ends(self):
        sc, (a,) = chain("organic")
        self.assertEqual(ng.run_window(sc, a, 0, 100)[0], (0, 1))
        self.assertEqual(ng.run_window(sc, a, 99, 100)[0], (99, 100))
        sc2, (m,) = chain("motionblur")
        self.assertEqual(ng.run_window(sc2, m, 0, 100)[0], (0, 3))
        self.assertEqual(ng.run_window(sc2, m, 99, 100)[0], (97, 100))

    def test_a_node_that_needs_neighbours_gets_as_few_as_it_can(self):
        sc, (m,) = chain("motionblur")
        w, why = ng.run_window(sc, m, 50, 100)
        self.assertEqual(w, (49, 52))
        self.assertIn("AdjustMotionBlur needs at least 3", why)
        ng.node(sc, m)["settings"] = {"motionblur": {"shutter": "720"}}
        self.assertEqual(ng.run_window(sc, m, 50, 100)[0], (49, 52))
        self.assertEqual(ng.min_frames({"type": "motionblur", "settings": {
            "motionblur": {"shutter": "1440"}}}), 5)
        sc2, (s3,) = chain("sam")
        w, why = ng.run_window(sc2, s3, 50, 100)
        self.assertEqual(w[1] - w[0], ng.SAM_MIN)
        self.assertIn("SAM 3", why)

    def test_a_short_shot_is_simply_run_whole(self):
        sc, (a,) = chain("organic")
        self.assertIsNone(ng.run_window(sc, a, 0, 1)[0])
        self.assertIsNone(ng.run_window(sc, a, 3, 0)[0])
        self.assertIsNone(ng.run_window(sc, a, 3, None)[0])

    def test_a_model_with_a_floor_widens_it_and_wan_takes_the_shot(self):
        sc, (a, b) = chain("organic", "upscale")
        ng.node(sc, b)["settings"] = {"state": {"models": {
            "tonemap": True, "wan_vace": True}}}
        # Wan inpaint is given the whole shot, heads and tails too
        w, why = ng.run_window(sc, b, 200, 400)
        self.assertIsNone(w)
        self.assertIn("Wan inpaint", why)
        self.assertIn("whole shot", why)
        # ... and so is anything run through that node
        sc3, (a3, b3, c3) = chain("organic", "upscale", "upstudio")
        ng.node(sc3, b3)["settings"] = {"state": {"models": {"wan_vace": True}}}
        self.assertIsNone(ng.run_window(sc3, c3, 200, 400)[0])
        # only as far as the node that is run to
        self.assertEqual(ng.run_window(sc, a, 200, 400)[0], (200, 201))
        # tone map alone works on any frame
        ng.node(sc, b)["settings"]["state"]["models"]["wan_vace"] = False
        self.assertEqual(ng.run_window(sc, b, 200, 400)[0], (200, 201))
        # a video upscaler has a floor of its own
        sc4, (u,) = chain("upstudio")
        ng.node(sc4, u)["settings"] = {"state": {"models": {"seedvr": True}}}
        w4, why4 = ng.run_window(sc4, u, 200, 400)
        self.assertEqual(w4[1] - w4[0], 17)
        self.assertIn("17", why4)

    def test_fix_missing_frames_gets_its_neighbours(self):
        sc, (a,) = chain("fixframes")
        w, _why = ng.run_window(sc, a, 50, 100)
        self.assertEqual(w[1] - w[0], ng.FIXFRAMES_MIN)

    def test_hand_work_on_the_clip_takes_every_frame(self):
        sc, (a, b) = chain("samshot", "organic")
        w, why = ng.run_window(sc, b, 50, 100)
        self.assertIsNone(w)
        self.assertIn("SAM", why)
        # ... unless it is out of the chain
        ng.node(sc, a)["bypass"] = True
        self.assertEqual(ng.run_window(sc, b, 50, 100)[0], (50, 51))
        sc2, (c,) = chain("fixframes")
        self.assertIsNone(ng.run_window(sc2, c, 50, 100,
                                        whole=lambda n: True)[0])
        sc3, (d, e) = chain("samshot", "organic")
        self.assertIsNone(ng.run_window(sc3, e, 50, 100)[0])
        # ... and Shot Mode off bypasses it
        self.assertEqual(ng.run_window(sc3, e, 50, 100,
                                       shot_mode=False)[0], (50, 51))

    def test_a_few_frames_are_not_the_whole_shots_result(self):
        sc, (a,) = chain("organic", path="/x/plate")
        full = ng.node_signature(sc, a, "/x/plate")
        self.assertNotEqual(full, ng.node_signature(sc, a, "/x/plate",
                                                    window=(15, 26)))
        self.assertNotEqual(
            ng.node_signature(sc, a, "/x/plate", window=(15, 26)),
            ng.node_signature(sc, a, "/x/plate", window=(16, 27)))
        self.assertEqual(full, ng.node_signature(sc, a, "/x/plate",
                                                 window=None))

    def test_a_movie_is_converted_whole_whatever_the_frames(self):
        tmp = tempfile.mkdtemp()
        mov = os.path.join(tmp, "a.mov")
        with open(mov, "wb") as fh:
            fh.write(b"x")
        sc, (e, a) = chain("exr", "organic", path=mov)
        inp = ng.the(sc, "input")["id"]
        for nid in (inp, e):
            self.assertEqual(ng.node_signature(sc, nid, mov),
                             ng.node_signature(sc, nid, mov, window=(15, 26)))
        self.assertNotEqual(ng.node_signature(sc, a, mov),
                            ng.node_signature(sc, a, mov, window=(15, 26)))

    def test_the_span_is_read_back_from_a_cache_path(self):
        self.assertEqual(ng.window_tag((15, 26)), ".f15-26")
        self.assertEqual(ng.window_tag(None), "")
        self.assertEqual(ng.window_of_path(
            "/c/0a1b2c3d4e5f.f15-26/StudioToolbox/Lens_v01"), (15, 26))
        self.assertEqual(ng.window_of_path("/c/0a1b2c3d4e5f.f15-26"), (15, 26))
        self.assertIsNone(ng.window_of_path("/c/0a1b2c3d4e5f/input"))
        self.assertIsNone(ng.window_of_path("/shots/a.f1-2x/plate"))

    def test_the_spans_an_input_has_are_found_on_disk(self):
        root = tempfile.mkdtemp()
        base = ng.session_dir(root, "/x/plate")
        for d in (base, base + ".f15-26", base + ".f40-65",
                  ng.session_dir(root, "/y/plate") + ".f1-12"):
            os.makedirs(d)
        self.assertEqual(sorted(ng.windows_on_disk(root, "/x/plate")),
                         [(15, 26), (40, 65)])

    def test_the_few_frames_are_linked_with_their_colour_note(self):
        class A:
            ADW_CS_SIDECAR = "_adw_colorspace.json"
        tmp = tempfile.mkdtemp()
        src, dst = os.path.join(tmp, "src"), os.path.join(tmp, "dst")
        os.makedirs(src)
        for i in range(10):
            with open(os.path.join(src, f"p.{1001 + i}.exr"), "wb") as fh:
                fh.write(b"x")
        with open(os.path.join(src, A.ADW_CS_SIDECAR), "w") as fh:
            fh.write("{}")
        ng.link_frames(A(), src, dst, (3, 6))
        self.assertEqual(ng.frame_files(dst),
                         ["p.1004.exr", "p.1005.exr", "p.1006.exr"])
        self.assertTrue(os.path.isfile(os.path.join(dst, A.ADW_CS_SIDECAR)))
        self.assertEqual(len(ng.frame_files(src)), 10)        # untouched


class TestBypass(unittest.TestCase):
    def test_by_hand(self):
        sc, (a,) = chain("organic")
        n = ng.node(sc, a)
        self.assertFalse(ng.is_bypassed(n))
        n["bypass"] = True
        self.assertTrue(ng.is_bypassed(n))
        self.assertTrue(ng.is_bypassed(n, shot_mode=False))

    def test_the_ends_and_merges_cannot_be(self):
        sc, _ = chain("organic")
        for t in ("input", "output"):
            n = dict(ng.the(sc, t), bypass=True)
            self.assertFalse(ng.is_bypassed(n))
        self.assertFalse(ng.is_bypassed({"type": "merge", "bypass": True}))

    def test_shot_work_is_bypassed_outside_shot_mode(self):
        paint = {"type": "smudge"}
        self.assertFalse(ng.is_bypassed(paint, shot_mode=True))
        self.assertTrue(ng.is_bypassed(paint, shot_mode=False))
        # SAM 3 (text prompts) runs everywhere, never off by default
        self.assertFalse(ng.is_bypassed({"type": "sam"}, shot_mode=False))
        # SAM 3 - Shot (placed prompts) is one shot's work
        shot = {"type": "samshot",
                "settings": {"vars": {"sam_text_var": "person"}}}
        self.assertTrue(ng.is_bypassed(shot, shot_mode=False))
        self.assertFalse(ng.is_bypassed(shot, shot_mode=True))
        self.assertFalse(ng.is_bypassed({"type": "organic"}, shot_mode=False))

    def test_a_bypass_changes_the_fingerprint_downstream(self):
        sc, (a, b) = chain("organic", "upstudio", path="/x/plate")
        before = ng.node_signature(sc, b, "/x/plate")
        ng.node(sc, a)["bypass"] = True
        after = ng.node_signature(sc, b, "/x/plate")
        self.assertNotEqual(before, after)
        ng.node(sc, a).pop("bypass")
        self.assertEqual(before, ng.node_signature(sc, b, "/x/plate"))

    def test_a_bypassed_node_hands_its_input_on(self):
        import inspect
        src = inspect.getsource(ng._next)
        i = src.index("is_bypassed(n")
        self.assertLess(i, src.index("cache_hit(st[\"cache\"]"))
        self.assertIn('st["outputs"][nid] = cur', src[i:i + 500])


class TestOpeningANodeIsCheap(unittest.TestCase):
    """Opening a node sets only the settings that differ, and the
    modules' repaints asked for meanwhile run once, at the end."""

    class _Var:
        def __init__(self, v):
            self.v, self.sets = v, 0

        def get(self):
            return self.v

        def set(self, v):
            self.v, self.sets = v, self.sets + 1

    def _app(self):
        V = self._Var

        class A:
            def _project_var_types(self):
                return (V,)
        a = A()
        a.x_amount_var, a.x_name_var = V(1.0), V("a")
        return a

    def test_only_what_differs_is_set(self):
        app = self._app()
        ng.restore_changed(app, {"x_amount_var": 1.0, "x_name_var": "b",
                                 "x_gone_var": 3})
        self.assertEqual(app.x_amount_var.sets, 0)     # already 1.0
        self.assertEqual((app.x_name_var.v, app.x_name_var.sets), ("b", 1))

    def test_repaints_are_held_and_run_once(self):
        calls = []

        class A:
            def _ups_draw(self):
                calls.append("draw")

            def _ups_freq_refresh(self):
                calls.append("freq")

            def update_idletasks(self):
                pass
        ui = ng.NodeGraphUI.__new__(ng.NodeGraphUI)
        ui.app = A()
        for name in ("_ups_draw", "_ups_freq_refresh"):
            fn = getattr(ui.app, name)

            def held(*a, _fn=fn, _name=name, **k):
                if ui._batch is not None and not a and not k:
                    ui._batch[_name] = _fn
                    return None
                return _fn(*a, **k)
            setattr(ui.app, name, held)

        def opening():
            for _ in range(5):
                ui.app._ups_draw()
                ui.app._ups_freq_refresh()
            self.assertEqual(calls, [])                 # held
            return "done"
        self.assertEqual(ui._batched(opening), "done")
        self.assertEqual(calls, ["draw", "freq"])       # once each
        ui.app._ups_draw()                              # outside: at once
        self.assertEqual(calls[-1], "draw")

    def test_the_real_class_holds_the_repaints_it_names(self):
        self.assertIn("_ups_freq_refresh", ng.NodeGraphUI.PAINTERS)
        self.assertIn("_det_draw", ng.NodeGraphUI.PAINTERS)


class TestTheCache(unittest.TestCase):
    """The nodes' in-between results live in a cache folder away from
    the footage, found again by fingerprint."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "cache")

    def frames(self, *parts, n=2):
        d = os.path.join(self.root, *parts)
        os.makedirs(d, exist_ok=True)
        for i in range(n):
            with open(os.path.join(d, f"f.{i:04d}.exr"), "wb") as fh:
                fh.write(b"x")
        return d

    def test_one_folder_per_input_and_a_runs_own(self):
        a = ng.session_dir(self.root, "/shots/a/plate")
        self.assertEqual(a, ng.session_dir(self.root, "/shots/a/plate"))
        self.assertNotEqual(a, ng.session_dir(self.root, "/shots/b/plate"))
        self.assertTrue(a.startswith(self.root))
        t = ng.session_dir(self.root, "/shots/a/plate", tmp=True)
        self.assertTrue(t.startswith(a + ".run"))

    def test_setup_can_move_the_cache(self):
        self.assertEqual(ng.cache_root({}), ng.CACHE_DIR)
        self.assertEqual(ng.cache_root({"cache_dir": self.root}), self.root)

    def test_a_changed_input_is_a_different_fingerprint(self):
        src = os.path.join(self.tmp, "plate")
        os.makedirs(src)
        open(os.path.join(src, "f.0001.exr"), "wb").write(b"x")
        one = ng.input_stamp(src)
        open(os.path.join(src, "f.0002.exr"), "wb").write(b"xy")
        two = ng.input_stamp(src)
        self.assertNotEqual(one, two)
        sc, (nid,) = chain("organic", path=src)
        self.assertNotEqual(ng.node_signature(sc, nid, src, None, one),
                            ng.node_signature(sc, nid, src, None, two))
        self.assertIsNone(ng.input_stamp(os.path.join(self.tmp, "nope")))

    def test_a_result_is_found_again_after_a_restart(self):
        c = ng.NodeCache(self.root)
        d = self.frames("s", "Lens_v01")
        c.put("n3", "sigA", d)
        self.assertEqual(ng.cache_hit(c, "n3", "sigA"), d)
        again = ng.NodeCache(self.root)          # the app, opened again
        self.assertEqual(len(again), 0)
        self.assertEqual(ng.cache_hit(again, "n9", "sigA"), d)
        self.assertIsNone(ng.cache_hit(again, "n9", "sigB"))

    def test_running_a_node_again_drops_its_old_result(self):
        c = ng.NodeCache(self.root)
        v1, v2 = self.frames("s", "Lens_v01"), self.frames("s", "Lens_v02")
        c.put("n3", "sigA", v1)
        c.put("n3", "sigB", v2)
        self.assertFalse(os.path.exists(v1))
        self.assertIsNone(ng.cache_hit(c, "n3", "sigA"))
        self.assertEqual(ng.cache_hit(c, "n3", "sigB"), v2)

    def test_a_folder_two_nodes_stand_on_is_kept(self):
        c = ng.NodeCache(self.root)
        v1, v2 = self.frames("s", "Lens_v01"), self.frames("s", "FF_v01")
        c.put("n3", "sigA", v1)
        c.put("n4", "sigF", v1)                  # a node that passed it on
        c.put("n4", "sigG", v2)
        self.assertTrue(os.path.exists(v1))

    def test_nothing_outside_the_cache_is_ever_deleted(self):
        c = ng.NodeCache(self.root)
        mine = os.path.join(self.tmp, "footage")
        os.makedirs(mine)
        open(os.path.join(mine, "f.0001.exr"), "wb").write(b"x")
        c.put("n1", "sigA", mine)
        c.put("n1", "sigB", self.frames("s", "input"))
        self.assertTrue(os.path.exists(mine))
        c.wipe()
        self.assertTrue(os.path.exists(mine))

    def test_another_inputs_result_is_not_dropped(self):
        c = ng.NodeCache(self.root)
        a, b = self.frames("shotA", "Lens_v01"), self.frames("shotB", "Lens_v01")
        c.put("n3", "sigA", a)
        c.put("n3", "sigB", b)                   # the same node, another shot
        self.assertTrue(os.path.exists(a))
        self.assertEqual(ng.cache_hit(c, "n3", "sigA"), a)

    def test_the_input_says_what_format_it_is(self):
        d = os.path.join(self.tmp, "plate")
        os.makedirs(d)
        for i in range(3):
            with open(os.path.join(d, f"f.{i:04d}.exr"), "wb") as fh:
                fh.write(b"x")
        self.assertEqual(ng.input_format(d)[0], "EXR")
        self.assertIn("3 frame", ng.input_format(d)[1])
        with open(os.path.join(d, "f.0003.png"), "wb") as fh:
            fh.write(b"x")
        self.assertEqual(ng.input_format(d)[0], "EXR + PNG")
        m = os.path.join(self.tmp, "clip.mov")
        with open(m, "wb") as fh:
            fh.write(b"x")
        self.assertEqual(ng.input_format(m), ("MOV", "Movie file."))
        self.assertEqual(ng.input_format(os.path.join(self.tmp, "no")), ("", ""))

    def test_a_window_run_records_the_windows_own_fingerprint(self):
        """What the run records is what the graph looks up: a node that
        ran is never left "not cached" because the two worked the
        fingerprint out differently."""
        sc, (nid,) = chain("fixframes", path="/shots/a/plate")
        c = ng.NodeCache(self.root)
        c.sig_of, c.script = (lambda i: "window:" + i), sc
        st = {"script": sc, "cache": c, "root_input": "/shots/a/plate"}
        self.assertEqual(ng._sig(st, nid), "window:" + nid)
        other, (oid,) = chain("fixframes", path="/shots/a/plate")
        st2 = {"script": other, "cache": c, "root_input": "/shots/a/plate"}
        self.assertNotEqual(ng._sig(st2, oid), "window:" + oid)  # not its script

    def test_clearing_empties_it(self):
        c = ng.NodeCache(self.root)
        d = self.frames("s", "Lens_v01")
        c.put("n3", "sigA", d)
        self.assertEqual(c.wipe(), 1)
        self.assertFalse(os.path.exists(d))
        self.assertIsNone(ng.cache_hit(c, "n3", "sigA"))

    def test_old_inputs_are_pruned(self):
        c = ng.NodeCache(self.root)
        old, new = self.frames("old", "x"), self.frames("new", "x")
        c.put("a", "s1", old)
        c.put("b", "s2", new)
        past = 1_000_000
        os.utime(os.path.join(self.root, "old"), (past, past))
        c.prune(days=7)
        self.assertFalse(os.path.exists(old))
        self.assertTrue(os.path.exists(new))
        self.assertNotIn("s1", c.index)


class TestZDepth(unittest.TestCase):
    """Z Depth: Video Depth Anything Small as a node of its own."""

    def test_it_is_a_node_with_its_own_settings(self):
        import depth_node as dn
        self.assertIn("depth", ng.ADDABLE)
        self.assertEqual(ng._LABEL["depth"], "Z Depth")
        self.assertIsNone(ng._MODULE["depth"])     # engine-native, no tab
        s, (d,) = chain("depth")
        n = ng.node(s, d)
        self.assertEqual(dn.options(n), dn.DEFAULTS)
        self.assertEqual(dn.DEFAULTS["output"], "add_z")
        self.assertEqual(dn.DEFAULTS["convention"], "norm")
        # the first version's setting is read as a convention
        n["settings"] = {"depth": {"look": "near_black"}}
        self.assertEqual(dn.options(n)["convention"], "norm_inv")
        self.assertEqual(dn.options(n)["output"], "depth_only")
        self.assertEqual(dn.options(n)["size"], "518")
        n["settings"] = {"depth": {"near": "x", "far": 0, "size": "999"}}
        o = dn.options(n)
        self.assertEqual(o["near"], 1.0)
        self.assertGreater(o["far"], o["near"])
        self.assertEqual(o["size"], "518")
        # Its settings are part of what the cache keys it by.
        a = ng.node_signature(s, d, "/in", None, "x", True, None)
        n["settings"] = {"depth": {"look": "near_white"}}
        b = ng.node_signature(s, d, "/in", None, "x", True, None)
        self.assertNotEqual(a, b)
        self.assertFalse(ng.is_bypassed(n, True))
        n["bypass"] = True
        self.assertTrue(ng.is_bypassed(n, True))

    def test_a_run_to_selected_gives_it_a_full_window(self):
        s, (d,) = chain("depth")
        win, why = ng.run_window(s, d, 50, 200)
        self.assertEqual(win[1] - win[0], ng.DEPTH_MIN)
        self.assertIn("Z Depth", why)

    def test_depth_is_normalised_over_the_whole_clip(self):
        import numpy as np
        import depth_node as dn
        d = np.stack([np.full((4, 4), v, np.float32) for v in (1, 2, 3)])
        w = dn.normalise(d, "near_white")
        self.assertAlmostEqual(float(w[0].max()), 0.0, places=3)
        self.assertAlmostEqual(float(w[2].min()), 1.0, places=3)
        self.assertGreater(float(w[1].mean()), 0.4)      # not per frame
        b = dn.normalise(d, "near_black")
        self.assertTrue(np.allclose(b, 1.0 - w))
        self.assertTrue(np.allclose(dn.normalise(d, "raw"), d))
        flat = dn.normalise(np.ones((2, 3, 3), np.float32), "near_white")
        self.assertEqual(float(flat.max()), 0.0)

    def test_a_depth_frame_has_rgb_and_z(self):
        try:
            import OpenEXR
        except ImportError:
            self.skipTest("OpenEXR")
        import numpy as np
        import depth_node as dn
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "a.0001.exr")
            dn.write_frame(p, np.linspace(0, 1, 12, dtype=np.float32)
                           .reshape(3, 4), aspect=2.0)
            h = OpenEXR.InputFile(p).header()
            self.assertEqual(set(h["channels"]), {"R", "G", "B", "Z"})
            self.assertEqual(h["dataWindow"].max.x, 3)
            self.assertAlmostEqual(h["pixelAspectRatio"], 2.0)

    def test_status_says_what_the_first_run_fetches(self):
        import depth_node as dn
        with tempfile.TemporaryDirectory() as tmp:
            ready, said = dn.status(tmp)
            self.assertFalse(ready)
            self.assertIn("weights", said)
            self.assertIn(str(dn.WEIGHTS_MB), said)

    def test_a_movie_is_refused(self):
        class App:
            def _adw_output_root(self, cur):
                return tempfile.gettempdir()
        s, (d,) = chain("depth")
        with tempfile.NamedTemporaryFile(suffix=".mov") as f:
            with self.assertRaises(RuntimeError) as cm:
                ng._start_estimator(App(), {"log_q": []}, ng.node(s, d), f.name)
        self.assertIn("MOV", str(cm.exception))


class TestZDepthPlan(unittest.TestCase):
    """The Z Depth node as planned: Z added to the frame, conventions,
    Near / Far, sky, edge refine, temporal, worker process, viewer,
    Stop."""

    def test_conventions_and_their_way_back(self):
        import numpy as np
        import depth_node as dn
        u = np.array([[-0.2, 0.0, 0.5, 1.0]], np.float32)
        o = dict(dn.DEFAULTS, near=2.0, far=50.0)
        self.assertTrue(np.allclose(dn.convert(u, dict(o, convention="norm")),
                                    [[0, 0, .5, 1]]))
        self.assertTrue(np.allclose(
            dn.convert(u, dict(o, convention="norm_inv")), [[1, 1, .5, 0]]))
        z = dn.convert(u, dict(o, convention="distance"))
        self.assertAlmostEqual(float(z[0, 3]), 2.0, places=4)     # near
        self.assertAlmostEqual(float(z[0, 1]), 50.0, places=3)    # far
        self.assertAlmostEqual(float(z[0, 0]), 50.0, places=3)    # sky = far
        sky = dn.convert(u, dict(o, convention="distance", sky_far=False))
        self.assertGreater(float(sky[0, 0]), 50.0)                # beyond
        inv = dn.convert(u, dict(o, convention="inv_z"))
        self.assertAlmostEqual(float(inv[0, 3]), 0.5, places=5)
        for c in ("norm", "norm_inv", "inv_z", "distance"):
            m = dict(o, convention=c)
            back = dn.to_display(dn.convert(u, m), m)
            self.assertTrue(np.allclose(back, np.clip(u, 0, 1), atol=1e-4), c)

    def test_add_z_keeps_every_channel_bit_for_bit(self):
        try:
            import OpenEXR
            import Imath
        except ImportError:
            self.skipTest("OpenEXR")
        import numpy as np
        import depth_node as dn
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = os.path.join(tmp, "a.exr"), os.path.join(tmp, "b.exr")
            hdr = OpenEXR.Header(4, 3)
            half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
            hdr["channels"] = {c: half for c in ("R", "G", "B", "A", "mask.R")}
            hdr["compression"] = Imath.Compression(
                Imath.Compression.PIZ_COMPRESSION)
            rnd = np.random.RandomState(1)
            data = {c: rnd.rand(3, 4).astype(np.float16).tobytes()
                    for c in hdr["channels"]}
            f = OpenEXR.OutputFile(src, hdr)
            f.writePixels(data)
            f.close()
            z = np.arange(12, dtype=np.float32).reshape(3, 4)
            dn.add_z(src, dst, z)
            h2, ch2 = dn.read_exr(dst)
            for c in data:
                self.assertEqual(ch2[c], data[c], c)
            self.assertEqual(str(h2["compression"]), str(hdr["compression"]))
            self.assertTrue(np.array_equal(dn.read_z(dst), z))
            with self.assertRaises(ValueError):
                dn.add_z(src, dst, np.zeros((2, 2), np.float32))

    def test_edge_refine_follows_the_plate(self):
        import numpy as np
        import depth_node as dn
        g = np.zeros((40, 40), np.float32)
        g[:, 20:] = 1.0                       # a hard edge in the plate
        soft = np.tile(np.linspace(0, 1, 40, dtype=np.float32), (40, 1))
        out = dn.guided(g, soft, 4, eps=1e-4)
        # either side of the edge the depth is flatter than before
        self.assertLess(np.ptp(out[:, 4:16]), np.ptp(soft[:, 4:16]))
        jump = out[20, 20] - out[20, 19]
        self.assertGreater(jump, soft[20, 20] - soft[20, 19])
        self.assertEqual(dn.edge_radius(1920, 518), 7)

    def test_temporal_off_needs_no_window(self):
        s, (d,) = chain("depth")
        ng.node(s, d)["settings"] = {"depth": {"temporal": "off"}}
        self.assertEqual(ng.min_frames(ng.node(s, d)), 1)

    def test_stop_ends_the_run_before_the_next_node(self):
        class App:
            _pipeline_active = True

            def _pipeline_log(self, m):
                self.said = m
        app = App()
        done = []
        app._pipeline_state = {"queue": ["x"], "cancel": True,
                               "outputs": {}, "on_done": lambda ok, o:
                               done.append(ok)}
        ng._next(app)
        self.assertEqual(done, [False])
        self.assertIsNone(app._pipeline_state)

    def test_the_model_runs_in_a_worker_process(self):
        root = "/home/claude/vda_root"
        import depth_node as dn
        if not os.path.isdir(dn.code_dir(root)):
            self.skipTest("no local copy of the model's code")
        import numpy as np
        frames = (np.random.RandomState(0).rand(2, 56, 84, 3) * 255
                  ).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            seen = []
            d = dn.estimate_in_worker(frames, "518", "off", tmp, seen.append,
                                      progress=lambda i, n: seen.append(i),
                                      root=root, weights=False)
            self.assertEqual(d.shape, (2, 56, 84))
            self.assertIn(2, seen)
            with self.assertRaises(RuntimeError):
                dn.estimate_in_worker(frames, "518", "off", tmp, seen.append,
                                      cancel=lambda: True, root=root,
                                      weights=False)


class TestNormals(unittest.TestCase):
    """Normals: MoGe-2 small (MIT) as a node of its own."""

    def test_it_is_a_node_with_its_own_settings(self):
        import normals_node as mn
        self.assertIn("normals", ng.ADDABLE)
        self.assertIsNone(ng._MODULE["normals"])
        self.assertIs(ng.estimator("normals"), mn)
        s, (d,) = chain("normals")
        n = ng.node(s, d)
        self.assertEqual(mn.options(n), mn.DEFAULTS)
        a = ng.node_signature(s, d, "/in", None, "x", True, None)
        n["settings"] = {"normals": {"steady": "2"}}
        self.assertEqual(mn.options(n)["steady"], "2")
        self.assertNotEqual(
            a, ng.node_signature(s, d, "/in", None, "x", True, None))

    def test_only_cleanly_licensed_models(self):
        import depth_node as dn
        import normals_node as mn
        self.assertIn("Video-Depth-Anything-Small", dn.WEIGHTS_URL)
        self.assertIn("moge-2-vits-normal", mn.WEIGHTS_URL)
        self.assertIn(mn.CODE_SHA, mn.CODE_URL)

    def test_axes_and_steadying(self):
        import numpy as np
        import normals_node as mn
        cv = np.zeros((1, 2, 2, 3), np.float32)
        cv[..., 2] = -1.0                       # facing the camera (OpenCV)
        self.assertTrue(np.allclose(mn.convert(cv, "camera_gl")[..., 2], 1))
        self.assertTrue(np.allclose(mn.convert(cv, "picture")[..., 2], 1))
        self.assertTrue(np.allclose(mn.convert(cv, "picture")[..., 0], .5))
        self.assertTrue(np.allclose(mn.convert(cv, "camera_cv"), cv))
        seq = np.zeros((3, 1, 1, 3), np.float32)
        seq[:, 0, 0, 2] = -1
        seq[1, 0, 0] = [1, 0, 0]                 # one frame flicks sideways
        out = mn.steady(seq, 1)
        self.assertTrue(np.allclose(np.linalg.norm(out, axis=-1), 1))
        self.assertLess(out[1, 0, 0, 0], 0.9)    # calmed
        self.assertIs(mn.steady(seq, 0), seq)

    def test_utils3d_stand_in_says_what_is_missing(self):
        import normals_node as mn
        m = mn._utils3d_stand_in()
        with self.assertRaises(RuntimeError):
            m.pt.depth_map_to_point_map(None)

    def test_status_and_write(self):
        import numpy as np
        import normals_node as mn
        with tempfile.TemporaryDirectory() as tmp:
            ready, said = mn.status(tmp)
            self.assertFalse(ready)
            self.assertIn(str(mn.WEIGHTS_MB), said)
            try:
                import OpenEXR
            except ImportError:
                return
            p = os.path.join(tmp, "a.exr")
            mn.write_frame(p, np.zeros((2, 3, 3), np.float32))
            self.assertEqual(set(OpenEXR.InputFile(p).header()["channels"]),
                             {"R", "G", "B"})


class TestAddAsExrLayer(unittest.TestCase):
    """"Add as EXR layer": one tick, one name, on by default."""

    def test_defaults_and_older_nodes(self):
        import depth_node as dn
        import normals_node as mn
        self.assertEqual(ng.NodeGraphUI.ADD_LAYER, "Add as EXR layer")
        self.assertTrue(dn.options({})["layer"])
        self.assertTrue(mn.options({})["layer"])
        self.assertEqual(dn.options({})["output"], "add_z")
        off = {"settings": {"depth": {"layer": False}}}
        self.assertEqual(dn.options(off)["output"], "depth_only")
        old = {"settings": {"depth": {"output": "depth_only"}}}
        self.assertFalse(dn.options(old)["layer"])
        src = open(ng.__file__.replace("node_graph", "ai_toolbox"),
                   encoding="utf-8").read()
        self.assertEqual(src.count('text="Add as EXR layer"'), 4)   # Lens, the studios (not SAM 3)

    def test_normals_go_in_beside_the_picture(self):
        try:
            import OpenEXR
            import Imath
        except ImportError:
            self.skipTest("OpenEXR")
        import numpy as np
        import depth_node as dn
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = os.path.join(tmp, "a.exr"), os.path.join(tmp, "b.exr")
            hdr = OpenEXR.Header(4, 3)
            half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
            hdr["channels"] = {c: half for c in "RGB"}
            data = {c: np.random.rand(3, 4).astype(np.float16).tobytes()
                    for c in "RGB"}
            f = OpenEXR.OutputFile(src, hdr)
            f.writePixels(data)
            f.close()
            h, ch = dn.read_exr(src)
            n = np.full((3, 4), 0.5, np.float32)
            dn.add_channels(dst, h, ch, {"N.R": (n, "half"),
                                         "N.G": (n, "half"),
                                         "N.B": (n, "half")})
            h2, ch2 = dn.read_exr(dst)
            self.assertEqual(set(ch2), {"R", "G", "B", "N.R", "N.G", "N.B"})
            for c in "RGB":
                self.assertEqual(ch2[c], data[c])

    def test_every_node_has_a_render_button(self):
        self.assertTrue(hasattr(ng.NodeGraphUI, "_add_render_buttons"))
        calls = []
        ui = ng.NodeGraphUI.__new__(ng.NodeGraphUI)
        ui.run = lambda: calls.append("run")
        ui.execute = lambda: calls.append("execute")
        s, (d,) = chain("depth")
        ui.script, ui.sel = s, d
        ui.render()
        ui.sel = ng.the(s, "output")["id"]
        ui.render()
        self.assertEqual(calls, ["execute", "run"])


class TestAdjustMotionBlur(unittest.TestCase):
    """AdjustMotionBlur: ADW-Blur's idea as a node (RIFE in-betweens
    averaged over a shutter), one worker, float, linear."""

    def test_it_is_a_node(self):
        import motionblur_node as mb
        self.assertIn("motionblur", ng.ADDABLE)
        self.assertEqual(ng._LABEL["motionblur"], "AdjustMotionBlur")
        self.assertIs(ng.estimator("motionblur"), mb)
        self.assertFalse(mb.SETUP_ROW)             # RIFE's row installs it
        s, (d,) = chain("motionblur")
        n = ng.node(s, d)
        self.assertEqual(mb.options(n), mb.DEFAULTS)
        a = ng.node_signature(s, d, "/in", None, "x", True, None)
        n["settings"] = {"motionblur": {"shutter": "360", "samples": "99"}}
        self.assertEqual(mb.options(n)["shutter"], "360")
        self.assertEqual(mb.options(n)["samples"], "5")     # not offered
        self.assertNotEqual(
            a, ng.node_signature(s, d, "/in", None, "x", True, None))

    def test_the_shutter_is_centred_and_sums_to_one(self):
        import motionblur_node as mb
        plan = mb.sample_plan(180, 5)
        self.assertEqual([o for o, _w in plan],
                         [-0.25, -0.125, 0.0, 0.125, 0.25])
        self.assertAlmostEqual(sum(w for _o, w in plan), 1.0)
        soft = mb.sample_plan(360, 5, "soft")
        self.assertGreater(soft[2][1], soft[0][1])
        self.assertEqual(mb.sample_plan(0, 5), [(0.0, 1.0)])
        # the ends of the clip hold; a moment on a frame is the frame
        self.assertEqual(mb.moment(0, -0.25, 6), (0, 0.0))
        self.assertEqual(mb.moment(5, 0.25, 6), (5, 0.0))
        self.assertEqual(mb.moment(2, 0.5, 6), (2, 0.5))
        self.assertEqual(mb.moment(2, 1.0, 6), (3, 0.0))
        self.assertEqual(mb.moment(2, 0.3, 6, steps=8), (2, 0.25))

    def test_highlights_survive_the_trip_to_the_model(self):
        import numpy as np
        import motionblur_node as mb
        x = np.array([0.0, 0.18, 1.0, 8.0, 60.0], np.float32)
        e = mb.encode(x)
        self.assertTrue(((e >= 0) & (e < 1)).all())
        self.assertTrue(np.allclose(mb.decode(e), x, rtol=2e-3, atol=1e-5))

    def test_a_run_blurs_the_picture_and_keeps_the_rest(self):
        try:
            import OpenEXR
            import Imath
        except ImportError:
            self.skipTest("OpenEXR")
        import numpy as np
        import depth_node as dn
        import motionblur_node as mb

        class App:
            def _ups_raw_float(self, p):
                return dn.exr_rgb(*dn.read_exr(p))
        with tempfile.TemporaryDirectory() as src, \
                tempfile.TemporaryDirectory() as out:
            half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
            for i in range(4):
                a = np.zeros((16, 32, 3), np.float32)
                a[4:12, 2 + i * 6:10 + i * 6] = 4.0      # a bright box, moving
                hdr = OpenEXR.Header(32, 16)
                hdr["channels"] = {c: half for c in "RGBA"}
                f = OpenEXR.OutputFile(os.path.join(src, f"p.{i:04d}.exr"), hdr)
                f.writePixels(dict(
                    {c: a[:, :, k].astype(np.float16).tobytes()
                     for k, c in enumerate("RGB")},
                    A=np.ones((16, 32), np.float16).tobytes()))
                f.close()
            names = sorted(os.listdir(src))
            mb.run(App(), src, out, {"shutter": "360", "samples": "5"},
                   log=lambda m: None, frame_files=lambda d: sorted(
                       f for f in os.listdir(d) if f.endswith(".exr")),
                   weights=False)                 # a cross-fade for RIFE
            self.assertEqual(sorted(f for f in os.listdir(out)
                                    if f.endswith(".exr")), names)
            h0, c0 = dn.read_exr(os.path.join(src, names[1]))
            h1, c1 = dn.read_exr(os.path.join(out, names[1]))
            self.assertEqual(c1["A"], c0["A"])              # untouched
            before, after = dn.exr_rgb(h0, c0), dn.exr_rgb(h1, c1)
            self.assertLess(float(after.max()), float(before.max()))  # smeared
            self.assertAlmostEqual(float(after.sum() / before.sum()), 1.0,
                                   places=2)     # the light is all there
            self.assertFalse(os.path.exists(os.path.join(out, ".work")))


class TestRetime(unittest.TestCase):
    """Retime: speed a clip up (or down) on AdjustMotionBlur's engine."""

    def test_it_is_a_node_that_takes_the_whole_clip(self):
        import retime_node as rt
        self.assertIn("retime", ng.ADDABLE)
        self.assertIs(ng.estimator("retime"), rt)
        s, (a, b) = chain("retime", "organic")
        self.assertIsNone(ng.run_window(s, b, 50, 100)[0])
        self.assertEqual(rt.options(ng.node(s, a))["speed"], "2")

    def test_the_plan(self):
        import retime_node as rt
        self.assertEqual(rt.out_count(120, 2), 60)
        self.assertEqual(rt.out_count(121, 2), 61)
        self.assertEqual(rt.out_count(100, 2.5), 40)
        self.assertEqual(rt.out_count(10, 0.5), 19)
        o = dict(rt.DEFAULTS, speed="2", shutter="180", samples="5")
        p = rt.plan(10, o)
        self.assertEqual(len(p), 5)
        # frame j sits on source frame 2j; 180 deg at 2x spans one
        # source frame, centred
        self.assertAlmostEqual(min(t for t, _w in p[2]), 3.5)
        self.assertAlmostEqual(max(t for t, _w in p[2]), 4.5)
        self.assertAlmostEqual(sum(w for _t, w in p[2]), 1.0)
        big = rt.plan(40, dict(o, speed="8"))     # long smear: more samples
        self.assertGreater(len(big[0]), 5)
        self.assertEqual(rt.numbered(["sh010.1001.exr", "sh010.1002.exr"], 3),
                         ["sh010.1001.exr", "sh010.1002.exr",
                          "sh010.1003.exr"])

    def test_a_run_makes_the_shorter_clip(self):
        try:
            import OpenEXR
            import Imath
        except ImportError:
            self.skipTest("OpenEXR")
        import numpy as np
        import depth_node as dn
        import retime_node as rt

        class App:
            def _ups_raw_float(self, p):
                return dn.exr_rgb(*dn.read_exr(p))
        with tempfile.TemporaryDirectory() as src, \
                tempfile.TemporaryDirectory() as out:
            half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
            for i in range(8):
                a = np.full((8, 8, 3), float(i), np.float32)
                hdr = OpenEXR.Header(8, 8)
                hdr["channels"] = {c: half for c in "RGB"}
                f = OpenEXR.OutputFile(
                    os.path.join(src, f"p.{1001 + i}.exr"), hdr)
                f.writePixels({c: a[:, :, 0].astype(np.float16).tobytes()
                               for c in "RGB"})
                f.close()
            rt.run(App(), src, out, {"speed": "2", "shutter": "0"},
                   log=lambda m: None, frame_files=lambda d: sorted(
                       f for f in os.listdir(d) if f.endswith(".exr")),
                   weights=False)
            got = sorted(f for f in os.listdir(out) if f.endswith(".exr"))
            self.assertEqual(got, [f"p.{n}.exr" for n in range(1001, 1005)])
            v = dn.exr_rgb(*dn.read_exr(os.path.join(out, "p.1003.exr")))
            self.assertAlmostEqual(float(v.mean()), 4.0, places=2)  # source 4


class TestShutterGraphic(unittest.TestCase):
    def test_the_disk_and_the_ball(self):
        import shutter_graphic as sg
        self.assertEqual(sg.angle_at(56, 0, 56, 56), 0.0)
        self.assertEqual(sg.angle_at(112, 56, 56, 56), 90.0)
        self.assertEqual(sg.snap(97), 90)
        self.assertEqual(sg.snap(2), 360)        # all the way round
        self.assertEqual(sg.draw_disk(180).size, (sg.DISK, sg.DISK))
        self.assertEqual(sg.draw_ball(180, 5, "box", 2).size,
                         (sg.BALL_W, sg.BALL_H))


class TestPatienceNotice(unittest.TestCase):
    """Blip Blop from the graph: only when a node that will run has a
    fal.ai video model switched on."""

    def test_only_fal_video_models_raise_it(self):
        ui = ng.NodeGraphUI.__new__(ng.NodeGraphUI)
        ui.app = type("A", (), {"FAL_VIDEO_MODELS":
                                frozenset({"topaz", "wan_vace", "seedvr",
                                           "flashvsr"})})()
        ui.shot_mode = False
        s, (u,) = chain("upstudio")
        ui.script = s
        self.assertFalse(ui._has_fal_video_node())     # nothing selected
        n = ng.node(s, u)
        n["settings"] = {"state": {"models": {"esrgan": True,
                                              "seedvr": False}}}
        self.assertFalse(ui._has_fal_video_node())     # local model only
        n["settings"] = {"state": {"models": {"seedvr": True}}}
        self.assertTrue(ui._has_fal_video_node())
        n["bypass"] = True
        self.assertFalse(ui._has_fal_video_node())     # it will not run



class TestFalCancelInTheGraph(unittest.TestCase):
    def test_cancelling_fal_stops_the_run_and_the_shots_left(self):
        ui = ng.NodeGraphUI.__new__(ng.NodeGraphUI)
        said = []
        ui.say = lambda m, err=False: said.append(m)
        ui.app = type("A", (), {})()
        ui.app._pipeline_state = {"queue": ["x"]}
        ui._shots_queue = ["sh020", "sh030"]
        ui._fal_cancelled()
        self.assertTrue(ui.app._pipeline_state["cancel"])
        self.assertEqual(ui._shots_queue, [])
        self.assertIn("2 shot(s)", said[0])


class TestCompare(unittest.TestCase):
    """Compare in the viewport: wipe / difference / dissolve against
    the previous node or any node upstream."""

    def test_the_three_modes(self):
        import numpy as np
        import compare_view as cv
        a = np.full((4, 8, 3), 200, np.uint8)
        b = np.full((4, 8, 3), 100, np.uint8)
        w = cv.compose(a, b, "Wipe", 0.5, 0.5, 0.0)
        self.assertEqual((int(w[0, 0, 0]), int(w[0, 7, 0])), (200, 100))
        up = cv.compose(a, b, "Wipe", 0.5, 0.5, 90.0)      # turned: top / bottom
        self.assertEqual((int(up[0, 3, 0]), int(up[3, 3, 0])), (200, 100))
        self.assertEqual(int(cv.compose(a, b, "Difference", gain=2)[0, 0, 0]),
                         200)
        self.assertEqual(int(cv.compose(a, b, "Dissolve", mix=0.25)[0, 0, 0]),
                         125)
        self.assertEqual(int(cv.compose(a, a, "Difference")[0, 0, 0]), 0)

    def test_sam3_compares_its_masked_element_over_the_colour(self):
        import numpy as np
        import compare_view as cv
        pic = np.full((4, 4, 3), 200, np.uint8)
        alpha = np.zeros((4, 4), np.float32)
        alpha[:, :2] = 1.0
        out = cv.over_colour(pic, alpha, "Green")
        self.assertEqual(tuple(out[0, 0]), (200, 200, 200))    # the element
        self.assertEqual(tuple(out[0, 3]), cv.SWATCHES["Green"])
        bw = cv.over_colour(pic, alpha, "B&W")
        self.assertEqual((int(bw[0, 0, 0]), int(bw[0, 3, 0])), (255, 0))
        ch = cv.over_colour(pic, alpha, "Checker")
        self.assertIn(int(ch[0, 3, 0]), (150, 90))
        src = open(cv.__file__, encoding="utf-8").read()
        self.assertIn('labels = [MASKED, INVERTED]', src)
        inv = cv.over_colour(pic, 1 - alpha, "Green")
        self.assertEqual(tuple(inv[0, 0]), cv.SWATCHES["Green"])
        self.assertEqual(tuple(inv[0, 3]), (200, 200, 200))

    def test_a_node_keeps_what_came_in_on_the_stream(self):
        """Every node adds: channels the module's own writer left out
        are put back (at the result's size)."""
        try:
            import OpenEXR
            import Imath
        except ImportError:
            self.skipTest("OpenEXR")
        import numpy as np

        def write(path, w, h, chans):
            hdr = OpenEXR.Header(w, h)
            half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
            hdr["channels"] = {c: half for c in chans}
            f = OpenEXR.OutputFile(path, hdr)
            f.writePixels({c: np.full((h, w), v, np.float16).tobytes()
                           for c, v in chans.items()})
            f.close()

        with tempfile.TemporaryDirectory() as tmp:
            a, b = os.path.join(tmp, "in"), os.path.join(tmp, "out")
            os.makedirs(a), os.makedirs(b)
            for i in (1, 2):
                write(os.path.join(a, f"p.{i:04d}.exr"), 4, 2,
                      {"R": .1, "G": .1, "B": .1, "A": 1.0, "Z": 5.0,
                       "object_1": 0.5})
                write(os.path.join(b, f"x.{i:04d}.exr"), 8, 4,
                      {"R": .9, "G": .9, "B": .9, "topaz.R": .7})
            plan = ng.carry_plan(a, b)
            self.assertEqual([sorted(m) for _a, _b, m in plan],
                             [["A", "Z", "object_1"]] * 2)
            self.assertEqual(ng.carry_channels(plan), 2)
            f = OpenEXR.InputFile(os.path.join(b, "x.0001.exr"))
            self.assertEqual(sorted(f.header()["channels"]),
                             ["A", "B", "G", "R", "Z", "object_1", "topaz.R"])
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            z = np.frombuffer(f.channel("Z", pt), np.float32)
            r = np.frombuffer(f.channel("R", pt), np.float32)
            self.assertEqual(z.size, 32)                 # at the result's size
            self.assertAlmostEqual(float(z[0]), 5.0, places=2)
            self.assertAlmostEqual(float(r[0]), 0.9, places=2)   # its own: untouched
            self.assertEqual(ng.carry_plan(a, b), [])    # nothing left to bring
            os.remove(os.path.join(a, "p.0002.exr"))
            self.assertEqual(ng.carry_plan(a, b), [])    # they do not pair up

    def test_exr_select_puts_a_layer_in_the_main_rgb(self):
        try:
            import OpenEXR
            import Imath
        except ImportError:
            self.skipTest("OpenEXR")
        import numpy as np
        import exrselect_node as xs
        self.assertIn("exrselect", ng.ADDABLE)
        self.assertIs(ng.estimator("exrselect"), xs)
        self.assertEqual(xs.options({})["layer"], "")
        found = [("RGB", ["R", "G", "B"]), ("Z", ["Z"]),
                 ("N", ["N.R", "N.G", "N.B"])]
        self.assertEqual(xs.pick(found, "N")[0], "N")
        self.assertEqual(xs.pick(found, "")[0], "Z")     # first added
        self.assertIsNone(xs.pick(found, "gone"))
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = (os.path.join(tmp, x) for x in "abc")
            os.makedirs(a)
            hdr = OpenEXR.Header(4, 2)
            half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
            full = Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
            vals = {"R": .1, "G": .1, "B": .1, "Z": 5.0,
                    "N.R": .2, "N.G": .4, "N.B": .6}
            hdr["channels"] = {k: full if k == "Z" else half for k in vals}
            f = OpenEXR.OutputFile(os.path.join(a, "p.0001.exr"), hdr)
            f.writePixels({k: np.full((2, 4), v, np.float32 if k == "Z"
                                      else np.float16).tobytes()
                           for k, v in vals.items()})
            f.close()
            ff = ng.frame_files
            pt = Imath.PixelType(Imath.PixelType.FLOAT)

            def rgb(folder):
                g = OpenEXR.InputFile(os.path.join(folder, "p.0001.exr"))
                return (sorted(g.header()["channels"]),
                        [round(float(np.frombuffer(g.channel(k, pt),
                                                   np.float32)[0]), 2)
                         for k in "RGB"])
            xs.run(None, a, b, {"layer": "N"}, log=lambda *_: None,
                   frame_files=ff)
            self.assertEqual(rgb(b), (sorted(vals), [.2, .4, .6]))
            xs.run(None, a, c, {"layer": "Z"}, log=lambda *_: None,
                   frame_files=ff)
            self.assertEqual(rgb(c), (sorted(vals), [5.0, 5.0, 5.0]))
            with self.assertRaises(RuntimeError) as cm:
                xs.run(None, a, os.path.join(tmp, "d"), {"layer": "glow"},
                       log=lambda *_: None, frame_files=ff)
            self.assertIn("glow", str(cm.exception))

    def test_show_lists_what_the_exr_holds(self):
        try:
            import OpenEXR
            import Imath
        except ImportError:
            self.skipTest("OpenEXR")
        import numpy as np
        import compare_view as cv
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "a.exr")
            hdr = OpenEXR.Header(2, 2)
            half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
            hdr["channels"] = {c: half for c in (
                "R", "G", "B", "A", "Z", "depth.R", "depth.G", "depth.B",
                "N.R", "N.G", "N.B", "mask.R", "object_1")}
            f = OpenEXR.OutputFile(p, hdr)
            f.writePixels({c: np.zeros((2, 2), np.float16).tobytes()
                           for c in hdr["channels"]})
            f.close()
            labels = [l for l, _c in cv.layers_of(p)]
            self.assertEqual(labels, ["RGB", "A", "Z", "object_1", "N",
                                      "depth", "mask.R"])
            self.assertEqual(dict(cv.layers_of(p))["N"],
                             ["N.R", "N.G", "N.B"])
        self.assertEqual(cv.layers_of("/nope.exr"), [])

    def test_z_depth_writes_grey_or_heat_beside_z(self):
        import numpy as np
        import depth_node as dn
        o = dn.options({})
        self.assertEqual(o["show"], "grey")
        self.assertEqual(dn.options({"settings": {"depth": {"show": "x"}}})
                         ["show"], "grey")
        z = np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4)
        g = dn.depth_picture(z, o, "grey")
        self.assertEqual(g.shape, (4, 4, 3))
        self.assertTrue(np.allclose(g[..., 0], g[..., 2]))
        h = dn.depth_picture(z, o, "heat")
        self.assertFalse(np.allclose(h[..., 0], h[..., 2]))   # coloured
        self.assertIn("depth_picture(z, opts, opts[\"show\"])",
                      open(dn.__file__, encoding="utf-8").read())

    def test_z_depth_and_normals_add_to_the_stream_never_strip_it(self):
        try:
            import OpenEXR
            import Imath
        except ImportError:
            self.skipTest("OpenEXR")
        import numpy as np
        import depth_node as dn
        import normals_node as mn

        class App:
            CS_AUTO = "auto"

            def _resolve_input_colour(self, *a):
                return ("linear",)

            def _ups_raw_float(self, p):
                return dn.exr_rgb(*dn.read_exr(p))

            def _cs_to_lin709(self, a, k):
                return a

            def _organic_linear_to_display(self, lin):
                return (np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)

            def _adw_write_colorspace(self, *a):
                pass

            def _cs_sidecar(self, *a):
                return ()
        root = "/home/claude/vda_root"
        if not os.path.isdir(dn.code_dir(root)) \
                or not os.path.isdir("/home/claude/moge_root/code"):
            self.skipTest("no local copies of the models' code")
        with tempfile.TemporaryDirectory() as src:
            half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
            extra = {"A": None, "mask.R": None, "lens.R": None}
            for i in range(2):
                hdr = OpenEXR.Header(84, 56)
                hdr["channels"] = {c: half for c in list("RGB") + list(extra)}
                f = OpenEXR.OutputFile(os.path.join(src, f"p.{i:04d}.exr"), hdr)
                data = {c: (np.random.rand(56, 84) * 0.8).astype(np.float16)
                        .tobytes() for c in hdr["channels"]}
                f.writePixels(data)
                f.close()
            ff = lambda d: sorted(x for x in os.listdir(d) if x.endswith(".exr"))
            kept = set(list("RGB") + list(extra))
            for layer in (True, False):
                with tempfile.TemporaryDirectory() as out:
                    dn.run(App(), src, out, dict(dn.DEFAULTS, layer=layer,
                                                 temporal="off", edge=False),
                           log=lambda m: None, frame_files=ff, root=root,
                           weights=False)
                    chans = set(dn.read_exr(os.path.join(out, "p.0000.exr"))[1])
                    self.assertTrue(kept <= chans, (layer, chans))
                    self.assertIn("Z", chans)
                    self.assertEqual("depth.R" in chans, layer)
            mn.MODEL_DIR = "/home/claude/moge_root"
            for layer in (True, False):
                with tempfile.TemporaryDirectory() as out:
                    mn.run(App(), src, out, dict(mn.DEFAULTS, layer=layer,
                                                 tokens="1200"),
                           log=lambda m: None, frame_files=ff,
                           root="/home/claude/moge_root", weights=False)
                    chans = set(dn.read_exr(os.path.join(out, "p.0000.exr"))[1])
                    self.assertTrue(kept <= chans, (layer, chans))
                    self.assertEqual("N.R" in chans, layer)

    def test_the_output_shows_the_final_image(self):
        s, (a, b) = chain("organic", "depth")
        ui = ng.NodeGraphUI.__new__(ng.NodeGraphUI)
        ui.script = s
        out = ng.the(s, "output")["id"]
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "x.0001.exr"), "w").close()
            ui._outputs = {out: tmp}
            ui.cache_path = lambda nid: None
            self.assertEqual(ui.final_path(), tmp)
            self.assertEqual(ui._what_reaches(ng.the(s, "output"))["who"],
                             "Final image")
            ui._outputs = {}
            ui.cache_path = lambda nid: "/cache/b" if nid == b else None
            self.assertEqual(ui.final_path(), "/cache/b")
            ui.cache_path = lambda nid: None
            self.assertIsNone(ui.final_path())

    def test_a_right_click_counts_only_on_the_line(self):
        import compare_view as cv
        self.assertTrue(cv.near_line(105, 300, 100, 50, 0))
        self.assertFalse(cv.near_line(160, 300, 100, 50, 0))
        self.assertTrue(cv.near_line(50, 100, 100, 50, 45))     # along it

    def test_the_target_is_the_previous_node_or_any_upstream(self):
        import compare_view as cv
        s, (a, b, c) = chain("organic", "depth", "organic")

        class Var:
            def __init__(self, v): self.v = v
            def get(self): return self.v
        view = cv.CompareView.__new__(cv.CompareView)
        view.ui = type("U", (), {"script": s})()
        view.target = Var(cv.PREVIOUS)
        self.assertEqual(view.target_id(c), b)
        labels = [l for l, _i in view.choices(c)]
        self.assertEqual(labels, ["Z Depth", "Lens Studio #1", "Input"])
        view.target = Var("Input")
        self.assertEqual(view.target_id(c), ng.the(s, "input")["id"])
        self.assertEqual(view.choices(a), [("Input", ng.the(s, "input")["id"])])


class TestStopStopsEverything(unittest.TestCase):
    def test_stop(self):
        class Proc:
            ended = False

            def poll(self):
                return None

            def terminate(self):
                self.ended = True
        ui = ng.NodeGraphUI.__new__(ng.NodeGraphUI)
        said = []
        ui.say = lambda m, err=False: said.append(m)
        fal = []
        app = type("A", (), {})()
        app._pipeline_state = {"queue": ["x"]}
        app._sam_proc = Proc()
        app._fal_hold_n = 1
        app._fal_cancel_all = lambda ask=True: fal.append(ask)
        ui.app = app
        ui._shots_queue = ["sh020"]
        ui.stop_run()
        self.assertTrue(app._pipeline_state["cancel"])
        self.assertEqual(ui._shots_queue, [])
        self.assertTrue(app._sam_proc.ended)
        self.assertEqual(fal, [False])                # no question asked
        for flag in ("_usc_cancel", "_ups_cancel", "_det_cancel",
                     "_organic_cancel", "_sm_run_cancel"):
            self.assertTrue(getattr(app, flag), flag)
        idle = type("A", (), {"_pipeline_state": None})()
        ui.app, ui._shots_queue = idle, []
        ui.stop_run()
        self.assertEqual(said[-1], "Nothing is running.")


class TestSamIsRunning(unittest.TestCase):
    def test_the_words_are_read_from_the_buttons_label(self):
        class Lbl:
            def __init__(self, t): self.t = t
            def cget(self, k): return self.t

        class Btn:                         # a frame: it has no "text"
            def __init__(self, t): self._lbl = Lbl(t)
            def cget(self, k): raise RuntimeError('unknown option "-text"')
        app = type("A", (), {})()
        app.sam_btn = Btn("CANCEL RENDER")
        self.assertTrue(ng.sam_is_running(app))
        app.sam_btn = Btn("RUN SAM 3 ON SEQUENCE")
        self.assertFalse(ng.sam_is_running(app))

if __name__ == "__main__":
    unittest.main(verbosity=2)
