# Studio Toolbox

> **This is the `studio-toolbox-nodes` branch — Studio Toolbox Nodes.** The row of module tabs is replaced by a node graph between an Input block and an Output block: add modules as nodes (they lay themselves out, evenly spaced), branch a node onto a row underneath, and bring a branch back with an EXR Merge as a named EXR layer. Red wire = movie, yellow = image sequence. Each node has its own settings; the graph saves as a Studio Toolbox script (`*.stscript`) that runs without the UI: `python pipeline.py run --script chain.stscript --input shot.mov`, and writes one `StudioToolbox_v##` folder. It replaces the Batch tab of the `studio-toolbox` branch.

A Python/Tkinter desktop application for VFX workflows on macOS.

Studio Toolbox is AI-Toolbox without the ADW modules (ADW-Blur,
ADW-CurveLock, ADW-AreaLock, ADW-Interpolate). It lives on the
`studio-toolbox` branch of this repository; `main` is AI-Toolbox.
Project files (`.adwproj`) and Lens Studio presets are interchangeable
between the two: an AI-Toolbox project opens here with its ADW sections
ignored.

## Overview

Studio Toolbox is a VFX processing suite featuring:

- **Lens Studio** — Optical effects (chromatic aberration, bloom, vignette, grain)
- **Expansion Studio** — SDR-to-HDR tone mapping with AI upsampling
- **Upscale Studio** — Video upscaling (SeedVR2, FlashVSR, ESRGAN)
- **Detail Studio** — Texture at the input resolution: downscale, upscale back, keep only the invented detail
- **Colourspaces** — Every module has the same Input colour / Output colour dropdowns (Auto / Same as input, Scene-linear Rec.709, Display sRGB, Display Rec.709, Display PQ / Rec.2020, Working ACEScg, Archive ACES2065-1) with a ⓘ explaining each
- **Batch** — Tick *Batch: all shots in this folder* in Upscale, Detail, Expansion or MOV→EXR and Run applies the tab's settings to every shot under the picked folder, one version folder with a subfolder per shot
- **Paint Studio** — Per-frame hand painting and smudging
- **Fix Missing Frames** — rebuild dropped, black or held frames with RIFE or Wan VACE
- **Batch** — Tick Fix Missing Frames / Upscale Studio / Detail Studio / Expansion Studio / Lens Studio, save the tabs' settings as a preset file, and run it from the command line without opening the UI: `python pipeline.py run --preset NAME-or-file.json --input shot.mov`
- Plus: MOV ↔ EXR conversion and SAM 3 segmentation

## Getting Started

See [HANDOVER.md](HANDOVER.md) for:
- Project structure and module reference
- Testing procedures and requirements
- Color handling details
- Known limitations and unverified features

## Requirements

- **Python 3.13** (Miniconda recommended)
- **macOS** (Apple Silicon or Intel)
- See HANDOVER.md for dependencies and testing setup

## Development

Follow the testing routine documented in HANDOVER.md section "Testing":

```bash
PYTHONPATH=_stub python3.13 test_organic_masks.py > n.log 2>&1
grep -E "^(FAIL|ERROR):" n.log | sort > n.txt
comm -13 tests_baseline.txt n.txt  # must print nothing
```

Maintain:
- ✅ Exact pyflakes count at **22 warnings** on this branch (64 on `main`)
- ✅ Test failures matching the baseline (28 expected failures)
- ✅ Full test coverage for changes

## Building

macOS .dmg:
```bash
bash build_dmg.sh
```

That produces `Studio-Toolbox-Installer.dmg` with the app (icon from
`AppIcon.icns`), `READ ME FIRST.txt` and `Fix Permissions.command` from
`dmg/` — the notes and the one-click fix a colleague needs to run an
unsigned app (`xattr -cr`, `chmod +x`). Build it on a Mac: `hdiutil` and
`codesign` are macOS-only.

```
```

Windows launcher: `Studio-Toolbox.bat`
