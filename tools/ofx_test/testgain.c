/* A tiny OpenFX plugin for testing ofx_host.py on every platform.
 *
 * Self-contained (its own declarations of the few OpenFX structures it
 * uses, so no SDK is needed to build it). It multiplies the picture by
 * the "gain" parameter -- and, to prove the host's variable-argument
 * parameter calls work under this platform's calling convention, it
 * sets an integer, a 3-D double and a string parameter itself, reads
 * them back, and FAILS the render if any came back wrong.
 *
 *   cc -shared -fPIC testgain.c -o testgain.ofx        (macOS, Linux)
 *   cl /LD testgain.c /Fe:testgain.ofx                  (Windows)
 */
#include <string.h>
#include <stddef.h>

#if defined(_WIN32)
#  define EXPORT __declspec(dllexport)
#else
#  define EXPORT __attribute__((visibility("default")))
#endif

typedef int OfxStatus;
typedef void *H;
typedef struct { H host; const void *(*fetchSuite)(H, const char *, int); } OfxHost;
typedef OfxStatus (Entry)(const char *, const void *, H, H);
typedef struct {
  const char *pluginApi; int apiVersion; const char *pluginIdentifier;
  unsigned int major, minor; void (*setHost)(OfxHost *); Entry *mainEntry;
} OfxPlugin;

typedef struct {
  OfxStatus (*propSetPointer)(H, const char *, int, void *);
  OfxStatus (*propSetString)(H, const char *, int, const char *);
  OfxStatus (*propSetDouble)(H, const char *, int, double);
  OfxStatus (*propSetInt)(H, const char *, int, int);
  OfxStatus (*propSetPointerN)(H, const char *, int, void *const *);
  OfxStatus (*propSetStringN)(H, const char *, int, const char *const *);
  OfxStatus (*propSetDoubleN)(H, const char *, int, const double *);
  OfxStatus (*propSetIntN)(H, const char *, int, const int *);
  OfxStatus (*propGetPointer)(H, const char *, int, void **);
  OfxStatus (*propGetString)(H, const char *, int, char **);
  OfxStatus (*propGetDouble)(H, const char *, int, double *);
  OfxStatus (*propGetInt)(H, const char *, int, int *);
  OfxStatus (*propGetPointerN)(H, const char *, int, void **);
  OfxStatus (*propGetStringN)(H, const char *, int, char **);
  OfxStatus (*propGetDoubleN)(H, const char *, int, double *);
  OfxStatus (*propGetIntN)(H, const char *, int, int *);
  OfxStatus (*propReset)(H, const char *);
  OfxStatus (*propGetDimension)(H, const char *, int *);
} PropSuite;

typedef struct {
  OfxStatus (*getPropertySet)(H, H *);
  OfxStatus (*getParamSet)(H, H *);
  OfxStatus (*clipDefine)(H, const char *, H *);
  OfxStatus (*clipGetHandle)(H, const char *, H *, H *);
  OfxStatus (*clipGetPropertySet)(H, H *);
  OfxStatus (*clipGetImage)(H, double, const void *, H *);
  OfxStatus (*clipReleaseImage)(H);
  OfxStatus (*clipGetRegionOfDefinition)(H, double, void *);
  int (*abort)(H);
  OfxStatus (*imageMemoryAlloc)(H, size_t, H *);
  OfxStatus (*imageMemoryFree)(H);
  OfxStatus (*imageMemoryLock)(H, void **);
  OfxStatus (*imageMemoryUnlock)(H);
} EffectSuite;

typedef struct {
  OfxStatus (*paramDefine)(H, const char *, const char *, H *);
  OfxStatus (*paramGetHandle)(H, const char *, H *, H *);
  OfxStatus (*paramSetGetPropertySet)(H, H *);
  OfxStatus (*paramGetPropertySet)(H, H *);
  OfxStatus (*paramGetValue)(H, ...);
  OfxStatus (*paramGetValueAtTime)(H, double, ...);
  OfxStatus (*paramGetDerivative)(H, double, ...);
  OfxStatus (*paramGetIntegral)(H, double, double, ...);
  OfxStatus (*paramSetValue)(H, ...);
  OfxStatus (*paramSetValueAtTime)(H, double, ...);
} ParamSuite;

static OfxHost *gHost;
static const PropSuite *gProp;
static const EffectSuite *gFx;
static const ParamSuite *gParam;

static OfxStatus describe(H effect) {
  H props;
  gFx->getPropertySet(effect, &props);
  gProp->propSetString(props, "OfxPropLabel", 0, "Test Gain");
  gProp->propSetString(props, "OfxImageEffectPluginPropGrouping", 0, "Studio Toolbox test");
  gProp->propSetString(props, "OfxImageEffectPropSupportedContexts", 0, "OfxImageEffectContextFilter");
  gProp->propSetString(props, "OfxImageEffectPropSupportedPixelDepths", 0, "OfxBitDepthFloat");
  return 0;
}

static OfxStatus describeInContext(H effect) {
  H props, params, p;
  gFx->clipDefine(effect, "Output", &props);
  gProp->propSetString(props, "OfxImageEffectPropSupportedComponents", 0, "OfxImageComponentRGBA");
  gFx->clipDefine(effect, "Source", &props);
  gProp->propSetString(props, "OfxImageEffectPropSupportedComponents", 0, "OfxImageComponentRGBA");
  gFx->getParamSet(effect, &params);
  gParam->paramDefine(params, "OfxParamTypeDouble", "gain", &p);
  gProp->propSetDouble(p, "OfxParamPropDefault", 0, 1.0);
  gProp->propSetDouble(p, "OfxParamPropDisplayMin", 0, 0.0);
  gProp->propSetDouble(p, "OfxParamPropDisplayMax", 0, 4.0);
  gProp->propSetString(p, "OfxParamPropHint", 0, "Multiplies the picture.");
  gParam->paramDefine(params, "OfxParamTypeInteger", "count", &p);
  gProp->propSetInt(p, "OfxParamPropSecret", 0, 1);
  gParam->paramDefine(params, "OfxParamTypeDouble3D", "point", &p);
  gProp->propSetInt(p, "OfxParamPropSecret", 0, 1);
  gParam->paramDefine(params, "OfxParamTypeString", "note", &p);
  gProp->propSetInt(p, "OfxParamPropSecret", 0, 1);
  gParam->paramDefine(params, "OfxParamTypeChoice", "mode", &p);
  gProp->propSetString(p, "OfxParamPropChoiceOption", 0, "Multiply");
  gProp->propSetString(p, "OfxParamPropChoiceOption", 1, "Multiply and invert");
  return 0;
}

static OfxStatus render(H effect, H inArgs) {
  H params, pGain, pCount, pPoint, pNote, pMode, out, src, outImg, srcImg;
  double time, gain = 0, x = 0, y = 0, z = 0, g2 = 0;
  int count = 0, mode = 0, win[4], row, yy, xx, c;
  char *note = 0;
  float *o, *s;

  gProp->propGetDouble(inArgs, "OfxPropTime", 0, &time);
  gProp->propGetIntN(inArgs, "OfxImageEffectPropRenderWindow", 4, win);
  gFx->getParamSet(effect, &params);
  gParam->paramGetHandle(params, "gain", &pGain, 0);
  gParam->paramGetHandle(params, "count", &pCount, 0);
  gParam->paramGetHandle(params, "point", &pPoint, 0);
  gParam->paramGetHandle(params, "note", &pNote, 0);
  gParam->paramGetHandle(params, "mode", &pMode, 0);

  /* the calling-convention check: set, then read back, every shape */
  gParam->paramSetValue(pCount, 7);
  gParam->paramSetValueAtTime(pPoint, time, 0.5, -0.25, 2.0);
  gParam->paramSetValue(pNote, "hello host");
  gParam->paramGetValue(pCount, &count);
  gParam->paramGetValueAtTime(pPoint, time, &x, &y, &z);
  gParam->paramGetValue(pNote, &note);
  gParam->paramGetValue(pGain, &gain);
  gParam->paramGetValueAtTime(pGain, time, &g2);
  gParam->paramGetValue(pMode, &mode);
  if (count != 7 || x != 0.5 || y != -0.25 || z != 2.0 || !note
      || strcmp(note, "hello host") != 0 || gain != g2)
    return 1;

  gFx->clipGetHandle(effect, "Output", &out, 0);
  gFx->clipGetHandle(effect, "Source", &src, 0);
  if (gFx->clipGetImage(out, time, 0, &outImg) != 0) return 1;
  if (gFx->clipGetImage(src, time, 0, &srcImg) != 0) return 1;
  gProp->propGetPointer(outImg, "OfxImagePropData", 0, (void **)&o);
  gProp->propGetPointer(srcImg, "OfxImagePropData", 0, (void **)&s);
  gProp->propGetInt(outImg, "OfxImagePropRowBytes", 0, &row);
  for (yy = win[1]; yy < win[3]; yy++) {
    float *po = (float *)((char *)o + (size_t)yy * row);
    float *ps = (float *)((char *)s + (size_t)yy * row);
    for (xx = win[0]; xx < win[2]; xx++)
      for (c = 0; c < 4; c++) {
        float v = ps[xx * 4 + c];
        if (c < 3) { v *= (float)gain; if (mode == 1) v = 1.0f - v; }
        po[xx * 4 + c] = v;
      }
  }
  gFx->clipReleaseImage(srcImg);
  gFx->clipReleaseImage(outImg);
  return 0;
}

static OfxStatus mainEntry(const char *action, const void *handle, H inArgs, H outArgs) {
  (void)outArgs;
  if (!strcmp(action, "OfxActionLoad")) {
    gProp = (const PropSuite *)gHost->fetchSuite(gHost->host, "OfxPropertySuite", 1);
    gFx = (const EffectSuite *)gHost->fetchSuite(gHost->host, "OfxImageEffectSuite", 1);
    gParam = (const ParamSuite *)gHost->fetchSuite(gHost->host, "OfxParameterSuite", 1);
    return (gProp && gFx && gParam) ? 0 : 4;
  }
  if (!strcmp(action, "OfxActionDescribe")) return describe((H)handle);
  if (!strcmp(action, "OfxImageEffectActionDescribeInContext")) return describeInContext((H)handle);
  if (!strcmp(action, "OfxImageEffectActionRender")) return render((H)handle, inArgs);
  return 14; /* kOfxStatReplyDefault */
}

static void setHost(OfxHost *h) { gHost = h; }
static OfxPlugin gPlugin = { "OfxImageEffectPluginAPI", 1, "com.aronmakkai.test.gain", 1, 0, setHost, mainEntry };

EXPORT int OfxGetNumberOfPlugins(void) { return 1; }
EXPORT OfxPlugin *OfxGetPlugin(int nth) { return nth == 0 ? &gPlugin : 0; }
