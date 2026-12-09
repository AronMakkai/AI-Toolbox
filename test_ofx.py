"""OpenFX host and node: the parts that need no plugin run anywhere;
the rest build tools/ofx_test/testgain.c (cc, or cl on Windows) and
run it through the host -- skipped when there is no compiler."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ofx_host          # noqa: E402
import ofx_node          # noqa: E402

SRC = os.path.join(HERE, "tools", "ofx_test", "testgain.c")
_built = {}


def build():
    """The test plugin as a bundle for this system; None: no compiler."""
    if "b" in _built:
        return _built["b"]
    tmp = tempfile.mkdtemp()
    d = os.path.join(tmp, "testgain.ofx.bundle", "Contents",
                     ofx_host.arch_dirs()[-1])
    os.makedirs(d)
    out = os.path.join(d, "testgain.ofx")
    ok = False
    if sys.platform == "win32":
        for cc in ("gcc", "clang"):
            if shutil.which(cc):
                ok = subprocess.run([cc, "-shared", SRC, "-o", out],
                                    capture_output=True).returncode == 0
                if ok:
                    break
        if not ok and shutil.which("cl"):
            ok = subprocess.run(["cl", "/nologo", "/LD", SRC, "/Fe:" + out],
                                capture_output=True, cwd=d).returncode == 0
    else:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc:
            ok = subprocess.run([cc, "-shared", "-fPIC", SRC, "-o", out],
                                capture_output=True).returncode == 0
    _built["b"] = os.path.dirname(os.path.dirname(d)) if ok else None
    return _built["b"]


class TestWithoutAPlugin(unittest.TestCase):
    def test_every_parameter_type_has_a_shape(self):
        for typ, (n, kind) in ofx_host.PARAM_TYPES.items():
            p = ofx_host.Param(typ, "x")
            self.assertEqual(len(p.props.v.get("OfxParamPropDefault", [])), n)
            q = p.instance()
            self.assertEqual(q.value is None, n == 0)

    def test_layer_name_and_frame_number(self):
        self.assertEqual(ofx_node.layer_name({"label": "Lens Distort 2!"}),
                         "lens_distort_2")
        self.assertEqual(ofx_node.layer_name({}), "ofx")
        self.assertEqual(ofx_node.first_number("shot.0101.exr"), 101)
        self.assertEqual(ofx_node.first_number("plate.exr"), 1)

    def test_a_missing_plugin_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "a.0001.exr"), "wb").close()
            with self.assertRaises(RuntimeError) as cm:
                ofx_node.run(None, tmp, os.path.join(tmp, "o"),
                             {"id": "nobody.home", "label": "Gone"},
                             log=lambda *_: None,
                             frame_files=lambda d: ["a.0001.exr"])
            self.assertIn("not installed", str(cm.exception))

    def test_a_bundle_without_this_system_says_what_it_holds(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = os.path.join(tmp, "x.ofx.bundle")
            os.makedirs(os.path.join(b, "Contents", "Amiga"))
            with self.assertRaises(RuntimeError) as cm:
                ofx_host.binary_of(b)
            self.assertIn("Amiga", str(cm.exception))

    def test_it_is_a_node(self):
        try:
            import node_graph as ng
        except Exception:
            self.skipTest("no Tk")
        self.assertIn("ofx", ng.ADDABLE)
        self.assertIs(ng.estimator("ofx"), ofx_node)


class TestWithThePlugin(unittest.TestCase):
    def setUp(self):
        self.bundle = build()
        if not self.bundle:
            self.skipTest("no C compiler")
        # never the user's own list of plugins
        self._keep = (ofx_node.STORE, ofx_node.LIST)
        self._tmp = tempfile.mkdtemp()
        ofx_node.STORE = os.path.join(self._tmp, "ofx")
        ofx_node.LIST = os.path.join(ofx_node.STORE, "plugins.json")

    def tearDown(self):
        if getattr(self, "_keep", None):
            ofx_node.STORE, ofx_node.LIST = self._keep
            shutil.rmtree(self._tmp, ignore_errors=True)

    def test_describe(self):
        got = ofx_node.describe(self.bundle)
        (p,) = got["plugins"]
        self.assertEqual(p["id"], "com.aronmakkai.test.gain")
        self.assertEqual(p["label"], "Test Gain")
        self.assertEqual(p["problems"], [])
        gain = next(q for q in p["params"] if q["name"] == "gain")
        self.assertEqual((gain["type"], gain["default"], gain["display_max"]),
                         ("Double", [1.0], [4.0]))
        mode = next(q for q in p["params"] if q["name"] == "mode")
        self.assertEqual(mode["options"], ["Multiply", "Multiply and invert"])
        self.assertTrue(next(q for q in p["params"]
                             if q["name"] == "count")["secret"])

    def test_render_and_the_variable_argument_calls(self):
        """The plugin fails its render unless every set / get of its
        integer, 3-D double and string parameters came back right --
        the check of this platform's calling convention."""
        try:
            import numpy as np
            import OpenEXR
            import Imath
        except ImportError:
            self.skipTest("OpenEXR")
        with tempfile.TemporaryDirectory() as tmp:
            src, out = os.path.join(tmp, "in"), os.path.join(tmp, "out")
            os.makedirs(src)
            names = []
            for i in (1, 2):
                hdr = OpenEXR.Header(8, 4)
                half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
                hdr["channels"] = {c: half for c in ("R", "G", "B", "Z")}
                a = np.zeros((4, 8), np.float16)
                a[0, :] = 0.25                      # the TOP row
                f = OpenEXR.OutputFile(os.path.join(src, f"p.{i:04d}.exr"),
                                       hdr)
                f.writePixels({c: (a if c != "Z" else a + 5).tobytes()
                               for c in hdr["channels"]})
                f.close()
                names.append(f"p.{i:04d}.exr")
            for layer, vals in ((False, {"gain": [3.0]}),
                                (True, {"gain": [2.0], "mode": [1]})):
                shutil.rmtree(out, ignore_errors=True)
                ofx_node._save([dict(p, bundle=self.bundle) for p in
                                ofx_node.describe(self.bundle)["plugins"]])
                ofx_node.run(None, src, out,
                             {"id": "com.aronmakkai.test.gain",
                              "bundle": self.bundle, "label": "Test Gain",
                              "values": vals, "layer": layer},
                             log=lambda *_: None,
                             frame_files=lambda d: sorted(
                                 x for x in os.listdir(d)
                                 if x.endswith(".exr")))
                f = OpenEXR.InputFile(os.path.join(out, names[1]))
                chans = sorted(f.header()["channels"])
                pt = Imath.PixelType(Imath.PixelType.FLOAT)

                def get(c):
                    return np.frombuffer(f.channel(c, pt),
                                         np.float32).reshape(4, 8)
                if not layer:
                    self.assertEqual(chans, ["B", "G", "R", "Z"])
                    self.assertAlmostEqual(float(get("R")[0, 0]), 0.75,
                                           places=3)       # top stayed top
                    self.assertAlmostEqual(float(get("R")[3, 0]), 0.0,
                                           places=3)
                    self.assertAlmostEqual(float(get("Z")[0, 0]), 5.25,
                                           places=2)       # kept
                else:
                    self.assertIn("test_gain.R", chans)
                    self.assertAlmostEqual(float(get("R")[0, 0]), 0.25,
                                           places=3)       # picture untouched
                    self.assertAlmostEqual(float(get("test_gain.R")[0, 0]),
                                           0.5, places=3)  # 1 - 0.25 * 2
                self.assertFalse(os.path.exists(
                    os.path.join(out, "_ofx_job.json")))

    def test_install_and_remove(self):
        new = ofx_node.install(self.bundle, log=lambda *_: None)
        self.assertEqual([p["id"] for p in new], ["com.aronmakkai.test.gain"])
        b = new[0]["bundle"]
        self.assertTrue(b.startswith(ofx_node.STORE))           # a copy
        self.assertEqual(len(ofx_node.installed()), 1)
        ofx_node.install(self.bundle, log=lambda *_: None)
        self.assertEqual(len(ofx_node.installed()), 1)          # not twice
        with open(ofx_node.LIST, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)[0]["label"], "Test Gain")
        ofx_node.remove(b)
        self.assertEqual(ofx_node.installed(), [])
        self.assertFalse(os.path.exists(b))
        with self.assertRaises(RuntimeError):
            ofx_node.install(os.path.join(self._tmp, "nope.ofx.bundle"))


if __name__ == "__main__":
    unittest.main()
