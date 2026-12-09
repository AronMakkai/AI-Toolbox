"""A small OpenFX host: enough of the OpenFX image-effect standard to
load a plugin, read what parameters it has, and render frames with it.

No other program is involved -- the plugin's own binary (the .ofx file
inside its .ofx.bundle) is loaded with ctypes and talked to through the
standard's suites, which are implemented here:

    property, image effect, parameter, memory, multi-thread, message,
    progress, time line

What this host offers a plugin (and so what plugins it can run):

  * contexts: filter and general, one connected input ("Source");
    generators too (no input)
  * images: 32-bit float, RGBA (or RGB / Alpha if that is all the
    plugin takes), the whole frame, on the CPU
  * frames at other times (a plugin may ask for its neighbours)
  * parameters: integer, double, boolean, choice, string, RGB, RGBA,
    2D / 3D integer and double, custom (as text); groups and pages for
    layout. No animation: one value per parameter
  * not offered: OpenGL / GPU rendering, on-screen overlays, parametric
    (curve) parameters, tiles, fields

A plugin is somebody else's compiled code, and a fault in it takes its
process with it -- so the app never loads one itself. It runs this
file as a program:

    python ofx_host.py describe <bundle or .ofx>       -> JSON on stdout
    python ofx_host.py render <job.json>               -> progress lines

Licence note: written against the OpenFX headers (BSD-3-Clause, Academy
Software Foundation); none of their code is copied here.
"""
import ctypes as C
import json
import os
import struct
import sys
import threading

OK, FAILED, ERR_FATAL, ERR_UNKNOWN, ERR_MISSING, ERR_UNSUPPORTED = range(6)
ERR_EXISTS, ERR_FORMAT, ERR_MEMORY, ERR_BAD_HANDLE, ERR_BAD_INDEX = range(6, 11)
ERR_VALUE, REPLY_YES, REPLY_NO, REPLY_DEFAULT = range(11, 15)

HOST_NAME = "com.aronmakkai.StudioToolbox"
DEBUG = bool(os.environ.get("OFX_HOST_DEBUG"))
FLOAT = "OfxBitDepthFloat"
RGBA, RGB, ALPHA = ("OfxImageComponentRGBA", "OfxImageComponentRGB",
                    "OfxImageComponentAlpha")
NCOMP = {RGBA: 4, RGB: 3, ALPHA: 1}
CONTEXTS = ("OfxImageEffectContextFilter", "OfxImageEffectContextGeneral",
            "OfxImageEffectContextGenerator")

# parameter type -> (how many values, kind)
PARAM_TYPES = {
    "OfxParamTypeInteger": (1, "i"), "OfxParamTypeDouble": (1, "d"),
    "OfxParamTypeBoolean": (1, "i"), "OfxParamTypeChoice": (1, "i"),
    "OfxParamTypeStrChoice": (1, "s"),
    "OfxParamTypeRGBA": (4, "d"), "OfxParamTypeRGB": (3, "d"),
    "OfxParamTypeDouble2D": (2, "d"), "OfxParamTypeInteger2D": (2, "i"),
    "OfxParamTypeDouble3D": (3, "d"), "OfxParamTypeInteger3D": (3, "i"),
    "OfxParamTypeString": (1, "s"), "OfxParamTypeCustom": (1, "s"),
    "OfxParamTypeBytes": (1, "s"),
    "OfxParamTypeGroup": (0, ""), "OfxParamTypePage": (0, ""),
    "OfxParamTypePushButton": (0, ""),
}


# ── handles ──────────────────────────────────────────────────────────
# Everything a plugin holds of ours is a number we gave it; the object
# is looked up again when the number comes back.

_objs = {}
_next = [0x10000]


def handle(obj):
    h = getattr(obj, "_h", None)
    if h is None:
        _next[0] += 16
        h = obj._h = _next[0]
        _objs[h] = obj
    return h


def of(h, kind=None):
    o = _objs.get(h or 0)
    if o is None or (kind is not None and not isinstance(o, kind)):
        return None
    return o


class Props:
    """A property set: name -> list of values."""

    def __init__(self, **start):
        self.v = {}
        self.keep = {}                 # strings handed out stay alive
        for k, val in start.items():
            self.set(k, val)
        handle(self)

    def set(self, name, val):
        self.v[name] = list(val) if isinstance(val, (list, tuple)) else [val]

    def get(self, name, i=0, default=None):
        vals = self.v.get(name)
        if vals is None or not 0 <= i < len(vals):
            return default
        return vals[i]

    def copy(self):
        p = Props()
        p.v = {k: list(v) for k, v in self.v.items()}
        return p


class Param:
    def __init__(self, typ, name):
        self.type, self.name = typ, name
        n, kind = PARAM_TYPES[typ]
        self.n, self.kind = n, kind
        zero = {"i": 0, "d": 0.0, "s": ""}.get(kind, 0)
        self.props = Props(**{
            "OfxPropType": "OfxTypeParameter", "OfxPropName": name,
            "OfxPropLabel": name, "OfxPropShortLabel": name,
            "OfxPropLongLabel": name, "OfxParamPropType": typ,
            "OfxParamPropScriptName": name, "OfxParamPropHint": "",
            "OfxParamPropParent": "", "OfxParamPropSecret": 0,
            "OfxParamPropEnabled": 1, "OfxParamPropAnimates": 0,
            "OfxParamPropIsAnimating": 0, "OfxParamPropIsAutoKeying": 0,
            "OfxParamPropPersistant": 1, "OfxParamPropEvaluateOnChange": 1,
            "OfxParamPropPluginMayWrite": 0, "OfxParamPropCanUndo": 1,
            "OfxParamPropCacheInvalidation": "OfxParamInvalidateValueChange",
            "OfxParamPropDataPtr": 0, "OfxPropIcon": ["", ""],
            "OfxParamPropInteractV1": 0,
            "OfxParamPropInteractSize": [0.0, 0.0],
            "OfxParamPropInteractSizeAspect": 1.0,
            "OfxParamPropInteractMinimumSize": [10.0, 10.0],
            "OfxParamPropInteractPreferedSize": [10, 10],
        })
        if n:
            self.props.set("OfxParamPropDefault", [zero] * n)
        if kind in ("i", "d"):
            big = 2 ** 31 - 1 if kind == "i" else 1e300
            lo = -big if kind == "d" else -2 ** 31
            if typ in ("OfxParamTypeRGBA", "OfxParamTypeRGB"):
                lo, big = 0.0, 1.0
            for k, val in (("Min", lo), ("Max", big), ("DisplayMin", lo),
                           ("DisplayMax", big)):
                self.props.set("OfxParamProp" + k, [val] * n)
        if kind == "d":
            self.props.set("OfxParamPropIncrement", 1.0)
            self.props.set("OfxParamPropDigits", 2)
            self.props.set("OfxParamPropDoubleType", "OfxParamDoubleTypePlain")
            self.props.set("OfxParamPropDefaultCoordinateSystem",
                           "OfxParamCoordinatesCanonical")
            self.props.set("OfxParamPropShowTimeMarker", 0)
        if n > 1:
            self.props.set("OfxParamPropDimensionLabel",
                           list("rgba"[:n]) if "RGB" in typ
                           else list("xyz"[:n]))
        if typ == "OfxParamTypeString":
            self.props.set("OfxParamPropStringMode",
                           "OfxParamStringIsSingleLine")
            self.props.set("OfxParamPropStringFilePathExists", 1)
        if typ in ("OfxParamTypeChoice", "OfxParamTypeStrChoice"):
            self.props.set("OfxParamPropChoiceOption", [])
            self.props.set("OfxParamPropChoiceOrder", [])
            self.props.set("OfxParamPropChoiceEnum", [])
        if typ == "OfxParamTypeGroup":
            self.props.set("OfxParamPropGroupOpen", 1)
        if typ == "OfxParamTypePage":
            self.props.set("OfxParamPropPageChild", [])
        self.value = None
        self.keep = None
        handle(self)

    def instance(self):
        p = Param(self.type, self.name)
        p.props = self.props.copy()
        if self.n:
            d = list(p.props.v.get("OfxParamPropDefault") or [])
            zero = {"i": 0, "d": 0.0, "s": ""}[self.kind]
            p.value = (d + [zero] * self.n)[:self.n]
        return p


class ParamSet:
    def __init__(self):
        self.params = {}               # name -> Param, in order
        self.props = Props(OfxPropParamSetNeedsSyncing=0)
        handle(self)


class Clip:
    def __init__(self, name):
        self.name = name
        self.props = Props(**{
            "OfxPropType": "OfxTypeClip", "OfxPropName": name,
            "OfxPropLabel": name, "OfxPropShortLabel": name,
            "OfxPropLongLabel": name,
            "OfxImageEffectPropSupportedComponents": [],
            "OfxImageEffectPropTemporalClipAccess": 0,
            "OfxImageClipPropOptional": 0, "OfxImageClipPropIsMask": 0,
            "OfxImageClipPropFieldExtraction": "OfxImageFieldDoubled",
            "OfxImageEffectPropSupportsTiles": 1,
        })
        self.effect = None
        handle(self)


class Image:
    def __init__(self, arr, comps, uid, premult):
        import numpy as np
        self.arr = np.ascontiguousarray(arr, np.float32)   # bottom row first
        h, w = self.arr.shape[:2]
        self.props = Props(**{
            "OfxPropType": "OfxTypeImage",
            "OfxImageEffectPropPixelDepth": FLOAT,
            "OfxImageEffectPropComponents": comps,
            "OfxImageEffectPropPreMultiplication": premult,
            "OfxImageEffectPropRenderScale": [1.0, 1.0],
            "OfxImagePropPixelAspectRatio": 1.0,
            "OfxImagePropData": self.arr.ctypes.data,
            "OfxImagePropBounds": [0, 0, w, h],
            "OfxImagePropRegionOfDefinition": [0, 0, w, h],
            "OfxImagePropRowBytes": int(self.arr.strides[0]),
            "OfxImagePropField": "OfxFieldNone",
            "OfxImagePropUniqueIdentifier": uid,
        })


class Effect:
    """A plugin's descriptor, or an instance of it."""

    def __init__(self, plugin, context=None):
        self.plugin = plugin
        self.paramset = ParamSet()
        self.clips = {}
        self.props = Props(**{
            "OfxPropType": "OfxTypeImageEffect",
            "OfxPropLabel": plugin.ident, "OfxPropShortLabel": plugin.ident,
            "OfxPropLongLabel": plugin.ident,
            "OfxPropVersion": [plugin.major, plugin.minor],
            "OfxPropVersionLabel": f"{plugin.major}.{plugin.minor}",
            "OfxPropPluginDescription": "",
            "OfxImageEffectPropSupportedContexts": [],
            "OfxImageEffectPluginPropGrouping": "",
            "OfxImageEffectPluginPropSingleInstance": 0,
            "OfxImageEffectPluginRenderThreadSafety":
                "OfxImageEffectRenderInstanceSafe",
            "OfxImageEffectPluginPropHostFrameThreading": 0,
            "OfxImageEffectPluginPropOverlayInteractV1": 0,
            "OfxImageEffectPropSupportsMultiResolution": 1,
            "OfxImageEffectPropSupportsTiles": 1,
            "OfxImageEffectPropTemporalClipAccess": 0,
            "OfxImageEffectPropSupportedPixelDepths": [],
            "OfxImageEffectPluginPropFieldRenderTwiceAlways": 1,
            "OfxImageEffectPropMultipleClipDepths": 0,
            "OfxImageEffectPropSupportsMultipleClipPARs": 0,
            "OfxImageEffectPropClipPreferencesSlaveParam": [],
            "OfxImageEffectInstancePropSequentialRender": 0,
            "OfxPluginPropFilePath": plugin.binary.bundle,
            "OfxImageEffectPropOpenGLRenderSupported": "false",
            "OfxPropIcon": ["", ""],
            "OfxImageEffectPropRenderQualityDraft": 0,
            "OfxImageEffectPropContext": context or "",
            "OfxPropInstanceData": 0, "OfxPropIsInteractive": 0,
        })
        handle(self)


# ── variadic callbacks ───────────────────────────────────────────────
# paramGetValue(param, ...) and its relatives take a variable list of
# arguments, which ctypes callbacks cannot declare. Where the variable
# arguments ARE is fixed by each platform's calling convention, so the
# callback is declared with ordinary arguments placed to land on them:
#
#   "regs"   x86-64 Unix / macOS Intel / Linux arm64: integers and
#            pointers in the next integer registers, doubles in the
#            next float registers, counted separately
#   "slots"  Windows x64: one positional slot per argument; a double's
#            bits are duplicated in the integer slot
#   "stack"  Apple Silicon: every variable argument is on the stack, 8
#            bytes each -- so the registers are filled with unused
#            arguments first, and the ones after them are the stack

def _abi():
    m = (os.uname().machine if hasattr(os, "uname") else "").lower()
    if sys.platform == "win32":
        return "slots"
    if sys.platform == "darwin" and m in ("arm64", "aarch64"):
        return "stack"
    return "regs"


ABI = _abi()
NVAR = 6


class VarArgs:
    def __init__(self, ints, dbls):
        self.ints, self.dbls = list(ints), list(dbls)

    def integer(self):
        return self.ints.pop(0) if self.ints else 0

    def double(self):
        if ABI == "regs":
            return self.dbls.pop(0) if self.dbls else 0.0
        return struct.unpack("<d", struct.pack("<Q", self.integer()
                                               & (2 ** 64 - 1)))[0]


def variadic(fixed, fn):
    """A C callback int f(<fixed>, ...) that calls
    fn(*fixed_values, VarArgs)."""
    nf = len(fixed)
    n_int = sum(1 for t in fixed if t is not C.c_double)
    n_dbl = nf - n_int
    if ABI == "slots":
        types = list(fixed) + [C.c_uint64] * NVAR

        def cb(*a):
            return fn(*a[:nf], VarArgs(a[nf:], ()))
    elif ABI == "stack":
        pad_i, pad_d = 8 - n_int, 8 - n_dbl
        types = (list(fixed) + [C.c_uint64] * pad_i + [C.c_double] * pad_d
                 + [C.c_uint64] * NVAR)

        def cb(*a):
            return fn(*a[:nf], VarArgs(a[nf + pad_i + pad_d:], ()))
    else:
        ni, nd = min(NVAR, 6 - n_int), 8 - n_dbl
        types = list(fixed) + [C.c_uint64] * ni + [C.c_double] * nd

        def cb(*a):
            return fn(*a[:nf], VarArgs(a[nf:nf + ni], a[nf + ni:]))

    def safe(*a):
        try:
            return int(cb(*a))
        except Exception as ex:                       # never into C
            sys.stderr.write(f"ofx host: {fn.__name__}: {ex}\n")
            return FAILED
    return C.CFUNCTYPE(C.c_int, *types)(safe)


def plain(restype, argtypes, fn):
    def safe(*a):
        try:
            r = fn(*a)
            return r if restype is not None else None
        except Exception as ex:
            sys.stderr.write(f"ofx host: {fn.__name__}: {ex}\n")
            return FAILED if restype is C.c_int else None
    return C.CFUNCTYPE(restype, *argtypes)(safe)


VP, CP, I, D = C.c_void_p, C.c_char_p, C.c_int, C.c_double
PVP, PI, PD = C.POINTER(C.c_void_p), C.POINTER(C.c_int), C.POINTER(C.c_double)
PCP = C.POINTER(C.c_char_p)


def _s(b):
    return b.decode("utf-8", "replace") if b else ""


class Host:
    """One host, for one process. `load_frame(t)` gives the Source
    picture at a time (float32 H x W x 4, top row first) or None."""

    def __init__(self, log=None):
        self.log = log or (lambda *_: None)
        self.load_frame = lambda t: None
        self.size = (0, 0)             # w, h of the pictures
        self.frames = (0.0, 0.0)       # first, last time
        self.fps = 24.0
        self.time = 0.0
        self.messages = []
        self._keep = []
        self._mem = {}
        self._images = {}
        self._tls = threading.local()
        self._mutex = {}
        self.out_image = None
        self.props = Props(**{
            "OfxPropType": "OfxTypeImageEffectHost", "OfxPropName": HOST_NAME,
            "OfxPropLabel": "Studio Toolbox", "OfxPropVersion": [1, 0, 0],
            "OfxPropVersionLabel": "1.0", "OfxPropAPIVersion": [1, 4],
            "OfxImageEffectHostPropIsBackground": 1,
            "OfxImageEffectPropSupportsOverlays": 0,
            "OfxImageEffectPropSupportsMultiResolution": 1,
            "OfxImageEffectPropSupportsTiles": 0,
            "OfxImageEffectPropTemporalClipAccess": 1,
            "OfxImageEffectPropSupportedComponents": [RGBA, RGB, ALPHA],
            "OfxImageEffectPropSupportedContexts": list(CONTEXTS),
            "OfxImageEffectPropSupportedPixelDepths": [FLOAT],
            "OfxImageEffectPropMultipleClipDepths": 0,
            "OfxImageEffectPropSupportsMultipleClipPARs": 0,
            "OfxImageEffectPropSetableFrameRate": 0,
            "OfxImageEffectPropSetableFielding": 0,
            "OfxImageEffectInstancePropSequentialRender": 0,
            "OfxImageEffectPropOpenGLRenderSupported": "false",
            "OfxImageEffectPropRenderQualityDraft": 0,
            "OfxImageEffectHostPropNativeOrigin":
                "kOfxImageEffectHostPropNativeOriginBottomLeft",
            "OfxParamHostPropSupportsCustomInteract": 0,
            "OfxParamHostPropSupportsCustomAnimation": 0,
            "OfxParamHostPropSupportsStringAnimation": 0,
            "OfxParamHostPropSupportsChoiceAnimation": 0,
            "OfxParamHostPropSupportsBooleanAnimation": 0,
            "OfxParamHostPropSupportsParametricAnimation": 0,
            "OfxParamHostPropSupportsStrChoice": 1,
            "OfxParamHostPropSupportsStrChoiceAnimation": 0,
            "OfxParamHostPropMaxParameters": -1,
            "OfxParamHostPropMaxPages": 0,
            "OfxParamHostPropPageRowColumnCount": [0, 0],
            "OfxPropHostOSHandle": 0,
        })
        self._suites = {}
        self._build()

        class OfxHost(C.Structure):
            _fields_ = [("host", VP),
                        ("fetchSuite", C.CFUNCTYPE(VP, VP, CP, I))]
        self._fetch = C.CFUNCTYPE(VP, VP, CP, I)(self._fetch_suite)
        self.struct = OfxHost(handle(self.props), self._fetch)

    # ── suites ──
    def _suite(self, name, version, funcs):
        class S(C.Structure):
            _fields_ = [(f"f{i}", VP) for i in range(len(funcs))]
        s = S(*[C.cast(f, VP) for f in funcs])
        self._keep.extend(funcs)
        self._suites[(name, version)] = s

    def _fetch_suite(self, _host, name, version):
        s = self._suites.get((_s(name), int(version)))
        return C.addressof(s) if s is not None else None

    def _build(self):
        P = self
        # property suite -------------------------------------------------
        def pset(kind):
            def one(h, name, i, val):
                p = of(h, Props)
                if p is None:
                    return ERR_BAD_HANDLE
                vals = p.v.setdefault(_s(name), [])
                zero = {"s": "", "d": 0.0}.get(kind, 0)
                while len(vals) <= i:
                    vals.append(zero)
                vals[i] = (_s(val) if kind == "s" else float(val)
                           if kind == "d" else int(val or 0))
                return OK
            return one

        def psetn(kind):
            def many(h, name, n, arr):
                p = of(h, Props)
                if p is None:
                    return ERR_BAD_HANDLE
                p.v[_s(name)] = [
                    (_s(arr[k]) if kind == "s" else float(arr[k])
                     if kind == "d" else int(arr[k] or 0)) for k in range(n)]
                return OK
            return many

        def put(p, name, i, kind, out, k=0):
            vals = p.v.get(name)
            if vals is None:
                if DEBUG:
                    sys.stderr.write(f"ofx host: unknown property {name}\n")
                return ERR_UNKNOWN
            if not 0 <= i < len(vals):
                return ERR_BAD_INDEX
            v = vals[i]
            if kind == "s":
                b = p.keep.setdefault((name, i, v),
                                      C.c_char_p(str(v).encode("utf-8")))
                out[k] = b
            elif kind == "d":
                out[k] = float(v)
            elif kind == "p":
                out[k] = int(v or 0) or None
            else:
                out[k] = int(v)
            return OK

        def pget(kind):
            def one(h, name, i, out):
                p = of(h, Props)
                if p is None:
                    return ERR_BAD_HANDLE
                return put(p, _s(name), i, kind, out)
            return one

        def pgetn(kind):
            def many(h, name, n, out):
                p = of(h, Props)
                if p is None:
                    return ERR_BAD_HANDLE
                for k in range(n):
                    st = put(p, _s(name), k, kind, out, k)
                    if st != OK:
                        return st
                return OK
            return many

        def preset(h, name):
            return OK

        def pdim(h, name, out):
            p = of(h, Props)
            if p is None:
                return ERR_BAD_HANDLE
            vals = p.v.get(_s(name))
            if vals is None:
                if DEBUG:
                    sys.stderr.write("ofx host: unknown property "
                                     f"{_s(name)} (dimension)\n")
                return ERR_UNKNOWN
            out[0] = len(vals)
            return OK
        f = plain
        self._suite("OfxPropertySuite", 1, [
            f(I, [VP, CP, I, VP], pset("p")), f(I, [VP, CP, I, CP], pset("s")),
            f(I, [VP, CP, I, D], pset("d")), f(I, [VP, CP, I, I], pset("i")),
            f(I, [VP, CP, I, PVP], psetn("p")),
            f(I, [VP, CP, I, PCP], psetn("s")),
            f(I, [VP, CP, I, PD], psetn("d")), f(I, [VP, CP, I, PI], psetn("i")),
            f(I, [VP, CP, I, PVP], pget("p")), f(I, [VP, CP, I, PCP], pget("s")),
            f(I, [VP, CP, I, PD], pget("d")), f(I, [VP, CP, I, PI], pget("i")),
            f(I, [VP, CP, I, PVP], pgetn("p")),
            f(I, [VP, CP, I, PCP], pgetn("s")),
            f(I, [VP, CP, I, PD], pgetn("d")), f(I, [VP, CP, I, PI], pgetn("i")),
            f(I, [VP, CP], preset), f(I, [VP, CP, PI], pdim)])

        # image effect suite -------------------------------------------
        def get_props(e, out):
            e = of(e, Effect)
            if e is None:
                return ERR_BAD_HANDLE
            out[0] = handle(e.props)
            return OK

        def get_paramset(e, out):
            e = of(e, Effect)
            if e is None:
                return ERR_BAD_HANDLE
            out[0] = handle(e.paramset)
            return OK

        def clip_define(e, name, out):
            e = of(e, Effect)
            if e is None:
                return ERR_BAD_HANDLE
            c = e.clips.setdefault(_s(name), Clip(_s(name)))
            c.effect = e
            if out:
                out[0] = handle(c.props)
            return OK

        def clip_handle(e, name, out, pout):
            e = of(e, Effect)
            c = e.clips.get(_s(name)) if e is not None else None
            if c is None:
                return ERR_BAD_HANDLE
            if out:
                out[0] = handle(c)
            if pout:
                pout[0] = handle(c.props)
            return OK

        def clip_props(c, out):
            c = of(c, Clip)
            if c is None:
                return ERR_BAD_HANDLE
            out[0] = handle(c.props)
            return OK

        def clip_image(c, time, _region, out):
            c = of(c, Clip)
            if c is None:
                return ERR_BAD_HANDLE
            comps = c.props.get("OfxImageEffectPropComponents", 0, RGBA)
            if c.name == "Output":
                im = P.out_image
            elif c.props.get("OfxImageClipPropConnected", 0, 0):
                im = P._source_image(float(time), comps)
            else:
                im = None
            if im is None:
                return FAILED
            P._images[handle(im.props)] = im
            out[0] = handle(im.props)
            return OK

        def clip_release(h):
            P._images.pop(h, None)
            return OK

        class RectD(C.Structure):
            _fields_ = [("x1", D), ("y1", D), ("x2", D), ("y2", D)]

        def clip_rod(c, time, out):
            if of(c, Clip) is None:
                return ERR_BAD_HANDLE
            out[0].x1, out[0].y1 = 0.0, 0.0
            out[0].x2, out[0].y2 = float(P.size[0]), float(P.size[1])
            return OK

        def abort(e):
            return 0

        def mem_alloc(_e, n, out):
            buf = C.create_string_buffer(max(1, int(n)))
            o = Props()
            P._mem[handle(o)] = buf
            out[0] = handle(o)
            return OK

        def mem_free(h):
            P._mem.pop(h, None)
            return OK

        def mem_lock(h, out):
            buf = P._mem.get(h)
            if buf is None:
                return ERR_BAD_HANDLE
            out[0] = C.addressof(buf)
            return OK

        def mem_unlock(h):
            return OK
        self._suite("OfxImageEffectSuite", 1, [
            f(I, [VP, PVP], get_props), f(I, [VP, PVP], get_paramset),
            f(I, [VP, CP, PVP], clip_define),
            f(I, [VP, CP, PVP, PVP], clip_handle), f(I, [VP, PVP], clip_props),
            f(I, [VP, D, VP, PVP], clip_image), f(I, [VP], clip_release),
            f(I, [VP, D, C.POINTER(RectD)], clip_rod), f(I, [VP], abort),
            f(I, [VP, C.c_size_t, PVP], mem_alloc), f(I, [VP], mem_free),
            f(I, [VP, PVP], mem_lock), f(I, [VP], mem_unlock)])

        # parameter suite ----------------------------------------------
        def param_define(ps, typ, name, out):
            ps = of(ps, ParamSet)
            if ps is None:
                return ERR_BAD_HANDLE
            typ, name = _s(typ), _s(name)
            if typ not in PARAM_TYPES:
                return ERR_UNSUPPORTED
            if name in ps.params:
                return ERR_EXISTS
            p = ps.params[name] = Param(typ, name)
            if out:
                out[0] = handle(p.props)
            return OK

        def param_handle(ps, name, out, pout):
            ps = of(ps, ParamSet)
            p = ps.params.get(_s(name)) if ps is not None else None
            if p is None:
                return ERR_UNKNOWN
            if out:
                out[0] = handle(p)
            if pout:
                pout[0] = handle(p.props)
            return OK

        def paramset_props(ps, out):
            ps = of(ps, ParamSet)
            if ps is None:
                return ERR_BAD_HANDLE
            out[0] = handle(ps.props)
            return OK

        def param_props(p, out):
            p = of(p, Param)
            if p is None:
                return ERR_BAD_HANDLE
            out[0] = handle(p.props)
            return OK

        def write_value(p, va):
            if p.value is None:
                return ERR_UNSUPPORTED
            for k in range(p.n):
                addr = va.integer()
                if not addr:
                    return ERR_VALUE
                v = p.value[k]
                if p.kind == "d":
                    C.cast(addr, PD)[0] = float(v)
                elif p.kind == "i":
                    C.cast(addr, PI)[0] = int(v)
                else:
                    p.keep = C.c_char_p(str(v).encode("utf-8"))
                    C.cast(addr, PCP)[0] = p.keep
            return OK

        def get_value(p, va):
            p = of(p, Param)
            return ERR_BAD_HANDLE if p is None else write_value(p, va)

        def get_value_at(p, _time, va):
            p = of(p, Param)
            return ERR_BAD_HANDLE if p is None else write_value(p, va)

        def zeros(p, va):
            p = of(p, Param)
            if p is None:
                return ERR_BAD_HANDLE
            for _k in range(p.n):
                addr = va.integer()
                if addr and p.kind == "d":
                    C.cast(addr, PD)[0] = 0.0
                elif addr and p.kind == "i":
                    C.cast(addr, PI)[0] = 0
            return OK

        def get_deriv(p, _time, va):
            return zeros(p, va)

        def get_integral(p, t1, t2, va):
            # one value per parameter, so its integral is value x span
            p = of(p, Param)
            if p is None:
                return ERR_BAD_HANDLE
            for k in range(p.n):
                addr = va.integer()
                if addr and p.kind == "d":
                    C.cast(addr, PD)[0] = float(p.value[k]) * (t2 - t1)
                elif addr and p.kind == "i":
                    C.cast(addr, PI)[0] = int(p.value[k] * (t2 - t1))
            return OK

        def read_value(p, va):
            if p.value is None:
                return ERR_UNSUPPORTED
            for k in range(p.n):
                if p.kind == "d":
                    p.value[k] = va.double()
                elif p.kind == "i":
                    v = va.integer() & 0xFFFFFFFF
                    p.value[k] = v - 2 ** 32 if v >= 2 ** 31 else v
                else:
                    p.value[k] = _s(C.cast(va.integer(), CP).value)
            return OK

        def set_value(p, va):
            p = of(p, Param)
            return ERR_BAD_HANDLE if p is None else read_value(p, va)

        def set_value_at(p, _time, va):
            p = of(p, Param)
            return ERR_BAD_HANDLE if p is None else read_value(p, va)

        def num_keys(p, out):
            out[0] = 0
            return OK

        def key_time(p, nth, out):
            return ERR_BAD_INDEX

        def key_index(p, time, direction, out):
            return FAILED

        def ok1(a):
            return OK

        def del_key(p, time):
            return OK

        def copy(to, frm, offset, rng):
            a, b = of(to, Param), of(frm, Param)
            if a is None or b is None:
                return ERR_BAD_HANDLE
            if b.value is not None:
                a.value = list(b.value)
            return OK

        def edit_begin(ps, name):
            return OK
        self._suite("OfxParameterSuite", 1, [
            f(I, [VP, CP, CP, PVP], param_define),
            f(I, [VP, CP, PVP, PVP], param_handle),
            f(I, [VP, PVP], paramset_props), f(I, [VP, PVP], param_props),
            variadic([VP], get_value), variadic([VP, D], get_value_at),
            variadic([VP, D], get_deriv), variadic([VP, D, D], get_integral),
            variadic([VP], set_value), variadic([VP, D], set_value_at),
            f(I, [VP, C.POINTER(C.c_uint)], num_keys),
            f(I, [VP, C.c_uint, PD], key_time),
            f(I, [VP, D, I, PI], key_index), f(I, [VP, D], del_key),
            f(I, [VP], ok1), f(I, [VP, VP, D, VP], copy),
            f(I, [VP, CP], edit_begin), f(I, [VP], ok1)])

        # memory suite -------------------------------------------------
        def m_alloc(_h, n, out):
            buf = C.create_string_buffer(max(1, int(n)))
            P._mem[C.addressof(buf)] = buf
            out[0] = C.addressof(buf)
            return OK

        def m_free(ptr):
            P._mem.pop(ptr, None)
            return OK
        self._suite("OfxMemorySuite", 1, [
            f(I, [VP, C.c_size_t, PVP], m_alloc), f(I, [VP], m_free)])

        # multi-thread suite -------------------------------------------
        TF = C.CFUNCTYPE(None, C.c_uint, C.c_uint, VP)
        ncpu = max(1, min(16, os.cpu_count() or 1))

        def mt(func, n, arg):
            if getattr(P._tls, "index", None) is not None:
                return ERR_EXISTS              # no threads inside threads
            n = max(1, min(int(n), ncpu))
            fn = C.cast(func, TF)

            def run(i):
                P._tls.index = i
                try:
                    fn(i, n, arg)
                finally:
                    P._tls.index = None
            if n == 1:
                run(0)
                return OK
            ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            return OK

        def mt_n(out):
            out[0] = ncpu
            return OK

        def mt_i(out):
            out[0] = getattr(P._tls, "index", None) or 0
            return OK

        def mt_spawned():
            return 1 if getattr(P._tls, "index", None) is not None else 0

        def mx_create(out, count):
            o = Props()
            P._mutex[handle(o)] = threading.RLock()
            out[0] = handle(o)
            return OK

        def mx_destroy(h):
            P._mutex.pop(h, None)
            return OK

        def mx_lock(h):
            m = P._mutex.get(h)
            if m is None:
                return ERR_BAD_HANDLE
            m.acquire()
            return OK

        def mx_unlock(h):
            m = P._mutex.get(h)
            if m is None:
                return ERR_BAD_HANDLE
            try:
                m.release()
            except RuntimeError:
                pass
            return OK

        def mx_try(h):
            m = P._mutex.get(h)
            if m is None:
                return ERR_BAD_HANDLE
            return OK if m.acquire(blocking=False) else FAILED
        self._suite("OfxMultiThreadSuite", 1, [
            f(I, [VP, C.c_uint, VP], mt), f(I, [C.POINTER(C.c_uint)], mt_n),
            f(I, [C.POINTER(C.c_uint)], mt_i), f(I, [], mt_spawned),
            f(I, [PVP, I], mx_create), f(I, [VP], mx_destroy),
            f(I, [VP], mx_lock), f(I, [VP], mx_unlock), f(I, [VP], mx_try)])

        # message suite (the text is taken as written, unformatted) ------
        def message(_h, typ, _id, fmt, _va):
            t, text = _s(typ), _s(fmt)
            P.messages.append((t, text))
            P.log(f"plugin: {text}")
            return REPLY_YES if t == "OfxMessageQuestion" else OK

        def clear_message(_h):
            return OK
        msg = [variadic([VP, CP, CP, CP], message),
               variadic([VP, CP, CP, CP], message),
               f(I, [VP], clear_message)]
        self._suite("OfxMessageSuite", 1, msg[:1])
        self._suite("OfxMessageSuite", 2, msg)

        # progress and time line ---------------------------------------
        def prog_start(_e, label):
            return OK

        def prog_update(_e, frac):
            return OK                       # (REPLY_NO would abort)

        def prog_end(_e):
            return OK
        self._suite("OfxProgressSuite", 1, [
            f(I, [VP, CP], prog_start), f(I, [VP, D], prog_update),
            f(I, [VP], prog_end)])

        def tl_get(_e, out):
            out[0] = float(P.time)
            return OK

        def tl_goto(_e, time):
            return OK

        def tl_bounds(_e, a, b):
            a[0], b[0] = float(P.frames[0]), float(P.frames[1])
            return OK
        self._suite("OfxTimeLineSuite", 1, [
            f(I, [VP, PD], tl_get), f(I, [VP, D], tl_goto),
            f(I, [VP, PD, PD], tl_bounds)])

    # ── pictures ──
    def _source_image(self, t, comps):
        import numpy as np
        a = self.load_frame(t)
        if a is None:
            return None
        a = np.asarray(a, np.float32)[::-1]            # bottom row first
        if comps == RGB:
            a = a[:, :, :3]
        elif comps == ALPHA:
            a = a[:, :, 3:4]
        return Image(a, comps, f"src{t:.3f}", "OfxImageOpaque"
                     if comps == RGB else "OfxImageAlphaUnPremultiplied")


# ── a plugin binary ──────────────────────────────────────────────────

class OfxPluginStruct(C.Structure):
    _fields_ = [("pluginApi", CP), ("apiVersion", I),
                ("pluginIdentifier", CP), ("pluginVersionMajor", C.c_uint),
                ("pluginVersionMinor", C.c_uint),
                ("setHost", C.CFUNCTYPE(None, VP)),
                ("mainEntry", C.CFUNCTYPE(I, CP, VP, VP, VP))]


def arch_dirs():
    m = (os.uname().machine if hasattr(os, "uname") else "").lower()
    if sys.platform == "win32":
        return ["Win64"]
    if sys.platform == "darwin":
        return ["MacOS", "MacOS-arm-64" if "arm" in m else "MacOS-x86-64"]
    return ["Linux-arm-64" if m in ("arm64", "aarch64") else "Linux-x86-64"]


def binary_of(path):
    """The loadable file of a plugin: `path` itself if it is the .ofx,
    else the one inside the bundle for this system. (bundle, file)."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        b = path
        for _k in range(3):
            b = os.path.dirname(b)
        return (b if b.lower().endswith(".bundle") else os.path.dirname(path),
                path)
    for a in arch_dirs():
        d = os.path.join(path, "Contents", a)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(".ofx"):
                    return path, os.path.join(d, f)
    have = []
    try:
        have = sorted(os.listdir(os.path.join(path, "Contents")))
    except Exception:
        pass
    raise RuntimeError(
        "this plugin has no build for this system (looked for Contents/"
        + " or ".join(arch_dirs()) + "; it holds: "
        + (", ".join(have) or "nothing") + ")")


class Binary:
    def __init__(self, path, host):
        self.bundle, self.file = binary_of(path)
        self.host = host
        if sys.platform == "win32":
            try:
                os.add_dll_directory(os.path.dirname(self.file))
            except Exception:
                pass
        self.lib = C.CDLL(self.file)
        self.lib.OfxGetNumberOfPlugins.restype = I
        self.lib.OfxGetPlugin.restype = C.POINTER(OfxPluginStruct)
        self.lib.OfxGetPlugin.argtypes = [I]
        self.plugins = []
        for i in range(self.lib.OfxGetNumberOfPlugins()):
            st = self.lib.OfxGetPlugin(i).contents
            if _s(st.pluginApi) != "OfxImageEffectPluginAPI":
                continue
            self.plugins.append(Plugin(self, st))

    def plugin(self, ident=None):
        for p in self.plugins:
            if ident in (None, "", p.ident):
                return p
        raise RuntimeError(f"no plugin {ident!r} in {self.file}")


class Plugin:
    def __init__(self, binary, st):
        self.binary, self.st = binary, st
        self.ident = _s(st.pluginIdentifier)
        self.major, self.minor = int(st.pluginVersionMajor), \
            int(st.pluginVersionMinor)
        self.loaded = False
        self.desc = None
        self.ctx = {}

    def action(self, name, target=None, inargs=None, outargs=None):
        return self.st.mainEntry(
            name.encode(), handle(target) if target is not None else None,
            handle(inargs) if inargs is not None else None,
            handle(outargs) if outargs is not None else None)

    def load(self):
        if self.loaded:
            return
        self.st.setHost(C.addressof(self.binary.host.struct))
        st = self.action("OfxActionLoad")
        if st not in (OK, REPLY_DEFAULT):
            raise RuntimeError(f"the plugin refused to load (status {st})")
        self.loaded = True
        self.desc = Effect(self)
        st = self.action("OfxActionDescribe", self.desc)
        if st not in (OK, REPLY_DEFAULT):
            raise RuntimeError(f"the plugin could not describe itself "
                               f"(status {st})")

    def context(self):
        want = self.desc.props.v.get("OfxImageEffectPropSupportedContexts", [])
        for c in CONTEXTS:
            if c in want:
                return c
        raise RuntimeError(
            "this plugin only works as: "
            + ", ".join(w.replace("OfxImageEffectContext", "") for w in want)
            + " — this host offers Filter, General and Generator")

    def describe_in(self, context):
        if context not in self.ctx:
            d = Effect(self, context)
            d.props.v.update({k: list(v) for k, v in self.desc.props.v.items()})
            d.props.set("OfxImageEffectPropContext", context)
            d.paramset.params.update(self.desc.paramset.params)
            st = self.action("OfxImageEffectActionDescribeInContext", d,
                             Props(OfxImageEffectPropContext=context))
            if st not in (OK, REPLY_DEFAULT):
                raise RuntimeError("the plugin could not describe itself "
                                   f"as a {context} (status {st})")
            self.ctx[context] = d
        return self.ctx[context]

    def info(self):
        """What the app needs to show the plugin as a node."""
        self.load()
        ctx = self.context()
        d = self.describe_in(ctx)
        depths = d.props.v.get("OfxImageEffectPropSupportedPixelDepths", [])
        params = []
        for p in d.paramset.params.values():
            g = p.props.get
            params.append({
                "name": p.name, "type": p.type.replace("OfxParamType", ""),
                "label": g("OfxPropLabel") or p.name,
                "hint": g("OfxParamPropHint") or "",
                "parent": g("OfxParamPropParent") or "",
                "secret": bool(g("OfxParamPropSecret")),
                "enabled": bool(g("OfxParamPropEnabled", 0, 1)),
                "n": p.n, "kind": p.kind,
                "default": list(p.props.v.get("OfxParamPropDefault", [])),
                "min": list(p.props.v.get("OfxParamPropMin", [])),
                "max": list(p.props.v.get("OfxParamPropMax", [])),
                "display_min": list(p.props.v.get("OfxParamPropDisplayMin", [])),
                "display_max": list(p.props.v.get("OfxParamPropDisplayMax", [])),
                "options": list(p.props.v.get("OfxParamPropChoiceOption", [])),
                "string_mode": g("OfxParamPropStringMode") or "",
            })
        clips = [{"name": c.name,
                  "optional": bool(c.props.get("OfxImageClipPropOptional")),
                  "mask": bool(c.props.get("OfxImageClipPropIsMask"))}
                 for c in d.clips.values()]
        problems = []
        if depths and FLOAT not in depths:
            problems.append("it does not take 32-bit float pictures")
        need = [c["name"] for c in clips
                if c["name"] not in ("Output", "Source") and not c["optional"]]
        if need:
            problems.append("it needs more inputs than one ("
                            + ", ".join(need) + ")")
        return {"id": self.ident, "version": [self.major, self.minor],
                "label": d.props.get("OfxPropLabel") or self.ident,
                "group": d.props.get("OfxImageEffectPluginPropGrouping") or "",
                "description": d.props.get("OfxPropPluginDescription") or "",
                "context": ctx.replace("OfxImageEffectContext", ""),
                "params": params, "clips": clips, "problems": problems}

    def instance(self, values=None):
        self.load()
        ctx = self.context()
        d = self.describe_in(ctx)
        host = self.binary.host
        w, h = host.size
        e = Effect(self, ctx)
        e.props.v.update({k: list(v) for k, v in d.props.v.items()})
        e.props.v.update({
            "OfxPropType": ["OfxTypeImageEffectInstance"],
            "OfxImageEffectPropContext": [ctx],
            "OfxImageEffectPropProjectSize": [float(w), float(h)],
            "OfxImageEffectPropProjectOffset": [0.0, 0.0],
            "OfxImageEffectPropProjectExtent": [float(w), float(h)],
            "OfxImageEffectPropPixelAspectRatio": [1.0],
            "OfxImageEffectInstancePropEffectDuration":
                [float(host.frames[1] - host.frames[0] + 1)],
            "OfxImageEffectPropFrameRate": [float(host.fps)],
            "OfxPropInstanceData": [0], "OfxPropIsInteractive": [0],
        })
        for name, p in d.paramset.params.items():
            e.paramset.params[name] = p.instance()
        for name, c in d.clips.items():
            k = e.clips[name] = Clip(name)
            k.effect = e
            k.props.v.update({kk: list(v) for kk, v in c.props.v.items()})
            sup = k.props.v.get("OfxImageEffectPropSupportedComponents") or []
            comps = next((x for x in (RGBA, RGB, ALPHA)
                          if not sup or x in sup), RGBA)
            on = name in ("Output", "Source")
            k.props.v.update({
                "OfxImageEffectPropPixelDepth": [FLOAT],
                "OfxImageEffectPropComponents": [comps],
                "OfxImageClipPropUnmappedPixelDepth": [FLOAT],
                "OfxImageClipPropUnmappedComponents": [comps],
                "OfxImageEffectPropPreMultiplication":
                    ["OfxImageAlphaUnPremultiplied"],
                "OfxImagePropPixelAspectRatio": [1.0],
                "OfxImageEffectPropFrameRate": [float(host.fps)],
                "OfxImageEffectPropUnmappedFrameRate": [float(host.fps)],
                "OfxImageEffectPropFrameRange": list(map(float, host.frames)),
                "OfxImageEffectPropUnmappedFrameRange":
                    list(map(float, host.frames)),
                "OfxImageClipPropFieldOrder": ["OfxFieldNone"],
                "OfxImageClipPropConnected": [1 if on else 0],
                "OfxImageClipPropContinuousSamples": [0],
            })
        st = self.action("OfxActionCreateInstance", e)
        if st not in (OK, REPLY_DEFAULT):
            raise RuntimeError(f"the plugin could not start (status {st})")
        # the node's values, told to the plugin as a user's edits
        changed = []
        for name, val in (values or {}).items():
            p = e.paramset.params.get(name)
            if p is None or p.value is None:
                continue
            val = list(val) if isinstance(val, (list, tuple)) else [val]
            conv = {"i": lambda x: int(round(float(x))), "d": float,
                    "s": str}[p.kind]
            try:
                new = [conv(x) for x in val][:p.n]
            except Exception:
                continue
            if len(new) == p.n and new != p.value:
                p.value = new
                changed.append(name)
        if changed:
            why = Props(OfxPropChangeReason="OfxChangeUserEdited")
            self.action("OfxActionBeginInstanceChanged", e, why)
            for name in changed:
                self.action("OfxActionInstanceChanged", e, Props(
                    OfxPropType="OfxTypeParameter", OfxPropName=name,
                    OfxPropChangeReason="OfxChangeUserEdited",
                    OfxPropTime=float(host.frames[0]),
                    OfxImageEffectPropRenderScale=[1.0, 1.0]))
            self.action("OfxActionEndInstanceChanged", e, why)
        self._preferences(e)
        return e

    def _preferences(self, e):
        out = Props(**{
            "OfxImageEffectPropFrameRate": float(self.binary.host.fps),
            "OfxImagePropPixelAspectRatio": 1.0,
            "OfxImageEffectPropPreMultiplication":
                "OfxImageAlphaUnPremultiplied",
            "OfxImageClipPropContinuousSamples": 0,
            "OfxImageEffectFrameVarying": 0,
            "OfxImageClipPropFieldOrder": "OfxFieldNone"})
        for name, c in e.clips.items():
            out.set("OfxImageClipPropComponents_" + name,
                    c.props.get("OfxImageEffectPropComponents"))
            out.set("OfxImageClipPropDepth_" + name, FLOAT)
            out.set("OfxImageClipPropPAR_" + name, 1.0)
        self.action("OfxImageEffectActionGetClipPreferences", e, None, out)
        for name, c in e.clips.items():
            comps = out.get("OfxImageClipPropComponents_" + name)
            if comps in NCOMP:
                c.props.set("OfxImageEffectPropComponents", comps)
            if out.get("OfxImageClipPropDepth_" + name) != FLOAT:
                raise RuntimeError("the plugin asked for pictures that are "
                                   "not 32-bit float")

    def render(self, e, t):
        """One frame at time t: float32 H x W x 4, top row first."""
        import numpy as np
        host = self.binary.host
        w, h = host.size
        host.time = float(t)
        comps = e.clips["Output"].props.get("OfxImageEffectPropComponents")
        src = host.load_frame(t)
        out = np.zeros((h, w, NCOMP[comps]), np.float32)
        host.out_image = Image(out, comps, f"out{t:.3f}",
                               "OfxImageAlphaUnPremultiplied")
        common = {"OfxImageEffectPropRenderScale": [1.0, 1.0],
                  "OfxImageEffectPropSequentialRenderStatus": 0,
                  "OfxImageEffectPropInteractiveRenderStatus": 0,
                  "OfxImageEffectPropRenderQualityDraft": 0,
                  "OfxImageEffectPropOpenGLEnabled": 0}
        seq = Props(**dict(common, **{
            "OfxImageEffectPropFrameRange": [float(t), float(t)],
            "OfxImageEffectPropFrameStep": 1.0, "OfxPropIsInteractive": 0}))
        self.action("OfxImageEffectActionBeginSequenceRender", e, seq)
        st = self.action("OfxImageEffectActionRender", e, Props(**dict(
            common, **{"OfxPropTime": float(t),
                       "OfxImageEffectPropFieldToRender": "OfxFieldNone",
                       "OfxImageEffectPropRenderWindow": [0, 0, w, h]})))
        self.action("OfxImageEffectActionEndSequenceRender", e, seq)
        res = host.out_image.arr[::-1]
        host.out_image = None
        host._images.clear()
        if st not in (OK, REPLY_DEFAULT):
            said = "; ".join(m for _t, m in host.messages[-2:])
            raise RuntimeError(f"the plugin failed to render frame {t:g} "
                               f"(status {st})" + (f": {said}" if said else ""))
        full = np.zeros((h, w, 4), np.float32)
        if src is not None:
            full[:] = np.asarray(src, np.float32)
        else:
            full[:, :, 3] = 1.0
        if comps == RGBA:
            full[:] = res
        elif comps == RGB:
            full[:, :, :3] = res
        else:
            full[:, :, 3] = res[:, :, 0]
        return full

    def destroy(self, e):
        try:
            self.action("OfxActionDestroyInstance", e)
        except Exception:
            pass


# ── as a program ─────────────────────────────────────────────────────

def describe(path):
    host = Host()
    host.size, host.frames = (1920, 1080), (1.0, 1.0)
    b = Binary(path, host)
    out = []
    for p in b.plugins:
        try:
            out.append(p.info())
        except Exception as ex:
            out.append({"id": p.ident, "label": p.ident, "params": [],
                        "clips": [], "problems": [str(ex)]})
    return {"bundle": b.bundle, "file": b.file, "plugins": out}


def render_job(job, say=print):
    """job: {"plugin": path, "id": ident, "src": folder, "out": folder,
    "frames": [names], "all": [every frame name of the clip],
    "first": the time of all[0], "values": {...}, "layer": name or "",
    "fps": 24}."""
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import depth_node as dn
    import Imath
    src, out_dir = job["src"], job["out"]
    names_all = job.get("all") or job["frames"]
    first = float(job.get("first", 1))
    cache = {}

    def load(t):
        # a time off either end of the clip holds its first / last
        # frame (a retime asking past the end gets a picture, not black)
        j = min(max(int(round(float(t) - first)), 0), len(names_all) - 1)
        if j not in cache:
            if len(cache) > 6:
                cache.clear()
            hdr, ch = dn.read_exr(os.path.join(src, names_all[j]))
            rgb = dn.exr_rgb(hdr, ch)
            a = np.ones(rgb.shape[:2] + (4,), np.float32)
            a[:, :, :3] = rgb
            if "A" in ch:
                h2 = dict(hdr)
                h2["channels"] = {c: hdr["channels"]["A"] for c in "RGB"}
                a[:, :, 3] = dn.exr_rgb(h2, {c: ch["A"] for c in "RGB"})[:, :, 0]
            cache[j] = a
        return cache[j]

    host = Host(log=lambda m: say("L " + m))
    probe = load(first + names_all.index(job["frames"][0]))
    host.size = (probe.shape[1], probe.shape[0])
    host.frames = (first, first + len(names_all) - 1)
    host.fps = float(job.get("fps") or 24.0)
    host.load_frame = load
    plugin = Binary(job["plugin"], host).plugin(job.get("id"))
    inst = plugin.instance(job.get("values") or {})
    os.makedirs(out_dir, exist_ok=True)
    layer = job.get("layer") or ""
    try:
        for k, name in enumerate(job["frames"]):
            t = first + names_all.index(name)
            res = plugin.render(inst, t)
            hdr, ch = dn.read_exr(os.path.join(src, name))
            extra = {}
            for i, c in enumerate("RGBA"):
                if c == "A" and (layer or "A" not in ch):
                    continue
                if c in ch or c != "A":
                    full = c in ch and hdr["channels"][c].type.v \
                        == Imath.PixelType.FLOAT
                    extra[f"{layer}.{c}" if layer else c] = (
                        res[:, :, i], "float" if full else "half")
            dn.add_channels(os.path.join(out_dir, name), hdr, ch, extra)
            say(f"P {k + 1} {len(job['frames'])}")
    finally:
        plugin.destroy(inst)
    return out_dir


def main(argv):
    # one encoding for what goes back to the app, whatever the console's
    # (Windows pipes default to cp1252, which cannot hold every name)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if len(argv) >= 3 and argv[1] == "describe":
        # the plugin may print to stdout itself: the answer goes last,
        # on a line of its own
        res = describe(argv[2])
        sys.stdout.write("\nOFXJSON " + json.dumps(res) + "\n")
        return 0
    if len(argv) >= 3 and argv[1] == "render":
        with open(argv[2], encoding="utf-8") as fh:
            job = json.load(fh)

        def say(line):
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        try:
            render_job(job, say)
        except Exception as ex:
            say(f"E {type(ex).__name__}: {ex}")
            return 1
        say("D")
        return 0
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
