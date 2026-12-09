# AI-Toolbox — handover

Written 5 October 2026 for whoever (person or Claude session) picks this
repository up next. Owner: Aron Makkai. It replaces a long chat in which
the app was developed by sending files back and forth; from here on, work
is committed to this repository.


## Studio Toolbox Nodes — this branch (28–29 Nov 2026)
- Branch `studio-toolbox-nodes`, cut from `studio-toolbox`. Merge order is `main` → `studio-toolbox` → `studio-toolbox-nodes`; never the other way. Everything branch-specific lives in files `main` does not have: `node_graph.py`, `test_node_graph.py`, and the renamed `build_dmg.sh` / `dmg/*` (app `Studio-Toolbox-Nodes`, bundle id `com.aronmakkai.studiotoolboxnodes`, so it installs beside Studio Toolbox). `ai_toolbox.py` and `pipeline.py` are byte-identical to `studio-toolbox`: `App._node_graph_install()` (on main) imports `node_graph` when the file is beside it and calls `node_graph.install(app)`; `pipeline.py run --script` says so when the module is absent.
- **Shape of the strip.** The tab bar is replaced by a toolbar row and a canvas. The **Input** and **Output** are blocks at either end — always exactly one of each, not addable or deletable (`new_script()` makes them joined; `normalise()` brings any older script to that shape; `the(script, "input"|"output")`). Between them each module is a node: MOV → EXR, Fix Missing Frames, Upscale, Detail, Expansion, Lens Studio, EXR Merge (`ADDABLE`).
- **Where the strip sits**: over the viewer column only, so the parameter column keeps the window's full height. `_make_holders()` puts, at the top of every tab's right pane (the second pane of its `_two_col` PanedWindow; a tab without one gets it across its top), a holder frame of the strip's height and a sash under it styled like the other panels' (grey bar, dotted grip). The strip is ONE frame, a child of the app, `place(in_=holder)`-ed into the showing tab's holder by `dock(key)`; `app.show` is wrapped on the instance so every tab switch re-docks. `set_height()` sizes all holders together: the strip follows the graph's rows until the sash is dragged (`_manual_h`), a double-click on the sash fits it again, and a strip shorter than the graph scrolls its rows with the wheel.
- **Nothing is placed by hand.** `layout(script)` derives `col`/`row` from the wires: column = steps from the Input (a Merge sits after both inputs; the Output is the last column), row 0 = the stream from the Input, each branch the next row down; a node continues on the row of its main-input source, and of a node's main-input targets the FIRST in `script["edges"]` stays on the row — so edge order matters and `insert_after` / `remove_node` / `enforce_converters` all edit edges in place. `NodeGraphUI._place()` turns that into pixels: columns evenly spaced between the blocks for the current canvas width, nodes near-square (`NODE_W_MAX` 96 × `NODE_H` 62) with the name on two lines from `NODE_NAME` ("Detail" / "Studio") and the state on a third, width shrinking when crowded, canvas height growing with the rows. Nodes cannot be dragged.
- **Editing** (`insert_after`, `branch_from`, `merge_back`, `remove_node`): "+ Node" adds after the selected node, else at the end of the top row before the Output; "+ Branch" (or right-click → Branch from here, or dragging a node's right dot into the open space below) starts a new row fed by that node; right-click a branch's last node → "Merge back into the stream as an EXR layer…" asks a layer name and puts an **EXR Merge** at the end of the stream the branch left, with the branch on its layer input (the dot under the merge; a branch's right dot can also be dragged onto an existing Merge). Delete closes the gap (the node's source feeds what it fed). Rewiring by hand: drag a node's right dot onto another node or the OUTPUT block to make it that node's main input (the wire that was there is replaced); onto an EXR Merge it goes to the layer input unless dropped on the Merge's left dot. Any wire can be selected and deleted (Delete key or right-click); an Output with nothing reaching it is reported by `check()` at run time.
- **Edges**: `[src, dst]` = main input, `[src, dst, "layer"]` = an EXR Merge's layer input (`_port`, `source_of`, `layer_source_of`, `sources_of`, `targets_of(…, port)`). One wire per input port; no loops (`is_upstream` follows both ports).
- **EXR Merge** (`_start_merge` → `merge_layer`): writes `ADW/MERGE_vNN` = the stream's EXR frames, each with the branch's matching frame as `<layer>.R/G/B` via `App._organic_write_layered` (every channel the stream already carries is kept, so merges stack and A / BlowMask survive). Layer names are cleaned to letters/digits/underscores (`clean_layer`); `check()` refuses a Merge with nothing on its layer input and two Merges writing the same layer. A branch whose frame count or size differs from the stream stops the run with the reason. The example it exists for: Expansion on the stream, one Lens Studio branch merged as `lens_smudge`, another with different settings as `aberration`.
- **Shots — a script is procedural (29 Nov)**. `shot_tracker.py` (branch-only, no widgets) + the "shots" block of `NodeGraphUI`. Settings in `~/.ai_toolbox/tracker.json` (`load_config/save_config`, chmod 600): shared `storage` root, `output_template` / `work_template` / `plate_template` (`fill()`; `{storage} {project} {sequence} {shot} {task} {version}`), ShotGrid `sg_url` + `sg_script`/`sg_key` or `sg_login`/`sg_password`, `sg_project`, `sg_publish_type`, `map_from`→`map_to` path mapping, `sg_publish`. Edited in a window opened from a card at the top of the Setup tab (`_make_setup_card` → `open_shots_setup`; also Project ▾ → Shots setup): Save / Test connection / Install ShotGrid library (pip `shotgun-api3` into the app's Python).
  - Backends, one interface (`projects`, `shots`, `tasks`, `latest_publish`, `publish`, `test`): `ShotgunBackend` (shotgun_api3; `backend(cfg)` picks it when `uses_shotgrid(cfg)`) and `FolderBackend` (no tracker: `{storage}/{project}/{sequence}/{shot}/{task}/v###` read off the disk). `resolve_input(cfg, ctx)` = the latest Published File on the shot's task (highest `version_number`, then newest) → `publish_local_path` (local_path_mac / local_path / file URL, then `map_path`) → `readable_input` (a frame pattern becomes its folder, a movie stays a file, a folder of v### becomes the newest). Errors are `TrackerError` with a sentence for the artist.
  - A shot is a context dict (`shot_context`: project/sequence/shot/task + ids). The Input block holds one (`input["shot"]`, plus `publish` for display and `manual` when the file was chosen by hand — then the shot stays the context but the file is not swapped). Double-click INPUT → `pick_shot()` (project, filterable shot list, task, live "latest publish" line; tracker calls run in `_bg` threads); "By hand…" keeps the old movie/folder choice. `run_script(shot=, cfg=)`: with a shot and no manual file the latest publish is looked up AT RUN TIME; the Output goes to `shot_tracker.output_dir` (next free version of the output template) unless a folder was chosen by hand; and with `sg_publish` (Setup) or the Output's "Register this output in ShotGrid" tick, `ShotgunBackend.publish` creates a Version (`sg_path_to_frames`) and a Published File — a failed publish is logged, it does not fail the render. "Run on shots…" → `run_on_shots` / `_run_shots`: the same script over a multi-selected list, one after another, failures noted and skipped, summary in the Log. CLI: `pipeline.py run --script X --shot PROJECT/SEQUENCE/SHOT --task NAME`.
  - **Hand work belongs to a shot** (`SHOT_SPECIFIC`: Paint Studio — now a node type `smudge` — and Fix Missing Frames). It is never stored in the script: `shot_tracker.work_file(cfg, ctx, node_id, kind)` = `<work_template>/<kind>_<node id>/` (beside the input when no storage is set). Fix Missing Frames: `markers.json` (`save_ff_work`/`load_ff_work`); Paint: one `.npz` per painted frame holding exactly `App.sm_edits`' float arrays + `paint.json` (`save_paint_work`/`load_paint_work`; `paint_signature` detects change because strokes are painted in place). The UI notices hand work on the open node (`_hand_work`: FF markers cleared by hand — `app._ff_clear_markers` is wrapped to set `_ff_edited`; Paint: any painted frame) and, on leaving the node / Save / Run / Run on shots, `_offer_work_save` → `_ask_work_save` dialog: Save under <shot> / Another shot… / Don't save / Cancel. Opening such a node on a shot with a work file loads it into the tab (`_load_work`). At run time `_start_hand_work`: FF with saved markers skips the scan and fixes exactly those (none saved = "nothing here is a fault" = pass through); Paint with saved strokes renders them via `_smudge_run`, with none passes the frames through; a shot with no work file runs automatically (FF's own scan).
  - **SAM 3 is a node** (`sam`, shot-specific): its clicks, boxes, per-object text and matte settings (`App.sam_objects`, minus the `_preview_*` images) and the prompt frame are the shot's work file `sam.json` (`save_sam_work`/`load_sam_work`/`apply_sam_work`/`sam_signature`); the node's own settings are the `sam_*` variables (`EXTRA_PREFIXES`, since the Batch engine has no SAM step) including the text prompt. Run (`_start_hand_work`): saved prompts → `_sam_load_folder`, `apply_sam_work`, `_sam_run`, polled through `sam_is_running` (the Run button reads CANCEL RENDER; SAM keeps no flag), result = `ADW/SAM_EXR` frames newer than the start; no work file but a text prompt in the node → runs on the text alone; neither → frames pass through. Opening the node on a shot without a work file clears clicks left from another shot. **Not run for real here** (needs the SAM 3 install); tested with a stand-in app and driven in the real UI up to Run.
  - **Every node has a left-hand panel**, the Input, Output and EXR Merge included: `_make_block_tab` builds one extra tab (`BLOCK_TAB = "ngblock"`, right side = the script log, fed by `_block_log_add`), and `select` on those three shows it and fills it (`_block_panel`): Read — shot (choose / re-read / forget) and file (movie / frame folder); Write — folder, file name, keep module folders, register in ShotGrid; Merge — layer name. `set_node`, `set_input`, `name_layer`, `new`, `load`, `delete_node` call `_block_refresh`. Double-click and right-click still work as before.
  - **Only the Input reads a file.** `_lock_inputs` (at build) hides the modules' own input controls — the picker boxes of MOV → EXR, Fix Missing Frames, SAM 3, Expansion, Upscale and Detail, Paint's "Choose folder…", Lens's two Load buttons — and `_drop_empty_input_cards` then hides the Batch "all shots in this folder" ticks and any Input card left with only text (Upscale/Detail keep theirs for Anamorphic; Paint keeps its frame stepper). A node's tab is fed by `_preview` from the node before it (`_upstream_path`: the last output / cache of an upstream node, else the Input).
  - **Nodes run one after another into a cache; nothing is saved beside the footage but the Output** (`NodeCache`, `cache_root`, `session_dir`, `input_stamp`, `_open_session`, `_remember`). Each input gets one cache folder `~/.ai_toolbox/cache/<sha1(input path)[:12]>/` (Setup → More settings → "Cache folder", `cache_dir`, per machine). `_start_input` stages the Input there as `<session>/input` — converted to ACEScg, or a folder of links when it already is, or a link to a movie — so every module's own "next to the input" output root (`StudioToolbox/<Module>_vNN`) lands inside the session without the modules knowing. Toolbar "▶ Run to Selected" (green; also on the right-click menu) → `execute(nid)` → `run_script(..., upto=nid, cache=self._cache)`; "▶ Run Chain" passes the same cache. With a cache every step is recorded (`NodeCache.put`: node id → `{sig, path}`, plus `index.json` sig → path on disk, so a result is found again after a restart or in a re-made graph); a node run again after an edit has its old folder deleted (unless another node stands on it; never anything outside the cache root). `node_signature` = input path + `input_stamp` (count, first/last frame size+date — a re-publish under the same name is a new input) + type/settings/layer of every node upstream and itself + the shot's work-file stamps; `cache_hit` needs the same signature and a result on disk. Good nodes are skipped (status `cached`); the Output always copies from a kept cache. Runs without a cache (Run on shots, `pipeline.py`) use `<session>.run<pid>`, removed at the end (also on failure). `prune()` at start drops inputs untouched for `CACHE_DAYS` (7); right-click → "Clear the cache" wipes it. Stand-in apps without `_resolve_input_colour` (the unit tests' fakes) keep the old beside-the-input path. **Node colours** (`_draw_node`): green box (`NODE_CACHED`) = cached, light grey (`NODE_UNCACHED`) = not cached, yellow (`NODE_SELECTED`) = the open node, with a green/grey band along its bottom for its own state; orange outline = running, red = failed; shot-only nodes keep a red outline. `_upstream_path` feeds a node's tab from the cache of the node before it. Verified for real (frames input): Run to Selected → Lens cached, nothing beside the plate; edit the last node → only it turns grey and re-runs; Run Chain → only `StudioToolbox_vNN` appears beside the plate; a restarted app shows the same graph green. Tests: `TestTheCache`.
  - **Colour is managed at the two ends only; every node works in ACEScg** (`WORKING_CS = "acescg"`). Input node `colour` (Auto or a `CS_IN_CHOICES` name) says what the footage is; `_start_input` resolves it (`App._resolve_input_colour`) and, unless the folder is already tagged ACEScg, writes a working copy (`<cache session>/input`) (`to_working` → `recolour_frame`: R,G,B and every `<layer>.R/G/B` converted with `App._cs_convert`, all other channels copied as data, source precision kept, file tagged via `_exr_write_planes(tag=)` + sidecar) — removed by `_tidy` after a full run, cached by Execute. A movie input is converted by its MOV → EXR node, told to read as the Input says and write ACEScg. `apply_settings` always ends in `force_working_colour`: each module's Input colour is held at Auto (reads the ACEScg tag) and Output colour at Same as input (`CS_VARS`), and `_hide_colour_rows` takes those dropdowns out of the panels. The modules that call an AI model already encode for the model and decode back to their input space, so results come back as ACEScg. Output node `colour` (`OUT_SAME` default = what the Input was read as; a movie input = ACEScg) and `depth`: `collect_output(convert=(from, to), half=)` recolours on the way out and rewrites the sidecar. Limits: the conversion rewrites the EXR (channel types become float/half, header extras such as timecode are not carried); integer ID channels would not survive. Verified for real: linear plate → ACEScg → Lens → back to linear (round trip within half-float precision), ACES2065-1 32-bit out (header + sidecar say ACES), movie → ACEScg EXR, every module's Auto reads the working folder as ACEScg. Tests: `TestColourAtTheEnds`.
  - **The ShotGrid key is hidden.** The Script key row is absent from the Shots settings window (and so left as saved) until the Amazon MGM logo in the header is clicked 10 times in a row (`UNLOCK_CLICKS`, pauses over 2 s start over; `_bind_unlock`/`_logo_click`; unlocked for the session only). The studio's key is **never committed** (the repo is public): it lives in `tracker_site.json` beside `shot_tracker.py` (git-ignored; same keys as `DEFAULTS`), `build_dmg.sh` copies it into the app when present, `load_config` fills blank user values from it and `save_config` does not copy a site secret into `~/.ai_toolbox/tracker.json`. This keeps the key out of sight, not out of reach: anyone who opens the app bundle can read the file.
  - **Shared settings per show.** `shot_tracker`: the show's file is `<show_settings>/studio_toolbox_settings.json`, `show_settings` defaulting to `{storage}/{project}/Settings` (project = the shot's, else the Default project). `load_config(project=)` layers built-in defaults < `tracker_site.json` < the show's file < the user's `~/.ai_toolbox/tracker.json`; a blank local value, or one that is only the built-in default, does not override the show (`_local_counts`); `LOCAL_ONLY` (`storage`, `show_settings`, personal login) never comes from a show file. `save_config` leaves values equal to the show's blank locally so later show changes propagate (not `sg_project`: it locates the file). Settings window: **Import…** (`read_settings`: fills the fields, not saved until Save; an imported key stays out of sight when locked), **Export…** and **Save for the show** (`export_settings`: never a personal login; the ShotGrid script key is always written, so the file carries it to the next install, while the field stays hidden in the window). Ten clicks on the logo now opens the settings window with the key row focused. Tests: `TestShowSettings`, `TestStudioKey`.
  - **Settings window in plain words**: `SETUP_FIELDS` is `(label, setting, tip, advanced)`. Shown at once: Shows folder (`storage`), Show (`sg_project`), Site address, Script name (and the key when unlocked), then the buttons. Everything else (folder templates, personal login, publish type, path mapping, "add results to ShotGrid") is under "▸ More settings" (`_setup_more`).
  - **Shot Mode** (`shot_mode`, off by default; the hand-gun tile in the window's top bar, `_make_shot_tile`/`toggle_shot_mode`/`_set_shot_mode`). **Off**: the script is procedural — Paint Studio is not offered (`HIDDEN_WITHOUT_SHOT`), cannot be added or opened, and a paint node already in a script passes through; SAM 3's Include/Exclude/Box/Clear buttons are hidden and clicks on its viewer do nothing (text prompt still works); Fix Missing Frames' two clear-marker buttons are hidden and `_ff_clear_markers` refuses; no hand work is loaded, offered for saving, or used by a run (`app._ng_shot_mode` False → `_start_hand_work` ignores the work folder; attribute absent, as in `pipeline.py --shot`, counts as on). **On**: a shot must be chosen first (the picker opens; cancel leaves it off; with no Shows folder set up, the current input counts as the shot); hand work is saved to the shot without the dialog; Save writes the script into the shot's work folder (`_shot_script_dir`, `<shot>.stscript`); the Input's file choosers, "Forget the shot", the Output's folder chooser and "Run on shots…" are locked out (`_shot_locked`). SAM 3 is red only in Shot Mode. Tests: `TestShotMode`; driven in the real window.
  - **The context: Sequence / Beat / Shot drop-downs** in the top bar, left of Shot Mode (`_make_context_bar`, each `-` until chosen; the show is Setup's "Show", or a launcher's). The deepest level set is the context (`shot_tracker.shot_context(..., beat=)`, `context_level/name/text`, `parse_context`): `set_context` points the Input at that level's latest publish for the task in Setup ("Task to read", default `Generation`; settings files are versioned — `SETTINGS_VERSION` 2 — and a `plate` left in an older file is the old default, dropped by `_drop_stale`), Save writes the script into that level's work folder, the Output writes under it — at show, sequence, beat or shot level. Nothing published at a level: the Input keeps its file (marked by hand) and says so. Templates use `{context}` (= SHOW[/SEQ[/BEAT[/SHOT]]]); the pre-level default templates in a saved file are treated as unset (`OLD_DEFAULTS`). Levels are read off the folders (`FolderBackend.sequences/beats/shots_in`: a task folder holds `v###` or frames, a beat holds shots, `Settings`/`studio_toolbox`/`ADW` are skipped); with ShotGrid, sequences and shots come from ShotGrid, beats and anything read above shot level from the folders (a beat is not a stock ShotGrid level — **assumption, unverified**). **Launchers**: environment `STUDIO_TOOLBOX_CONTEXT=SHOW/SEQ/BEAT/SHOT` (`-` for an unset level) sets it at start-up; headless `pipeline.py run --script F --context SHOW/SEQ/BEAT/SHOT [--task T]`. Shot Mode needs a shot-level context and turns off when the shot is set back to `-`. A stopped run now removes its `WORK_vNN` copy. Tests: `TestContextLevels`.
  - **"Test ShotGrid"** in the settings window: `shot_tracker.diagnose(cfg)` checks step by step (Shows folder, show folder and its sequences, which ShotGrid fields are missing, the add-on, log in, the project by name — with a capitals hint, its shots and sequences, one publish and whether its file is on this Mac) and stops at the first failure with what to do; shown in a results window (`_show_test`). Tests: `TestDiagnose` (fake connection; not run against a real site).
  - **"⟳ Refresh"** beside the context drop-downs (`refresh_context`): re-reads the three lists and the latest publish of the level chosen (a newer version is picked up); a file the user picked by hand on the Input (`inp["picked"]`) is kept.
  - **Settings are checked before they are kept** (`shot_tracker.validate_settings` → `(cfg, errors, notes)`; `NodeGraphUI._setup_checked`): Save and Test refuse a Shows folder that is not there, a Show with no folder in it (listing what is there), a Site address that is not one, and folder patterns with unknown `{words}`; the field is outlined red and nothing is written. Slips that can be put right are (`holding_folder`: the show's own folder or its Settings folder picked as the Shows folder → its parent; wrong capitals in the show's name; missing `https://`), and said. The same check runs on opening the window and after Browse. The red reason beside the drop-downs is clickable and opens the window. Tests: `TestSettingsAreChecked`.
  - **Beats from ShotGrid**: `ShotgunBackend.beat_field()` finds the Shot field labelled "Beat" (or named `sg_beat`/`beat`, else any with "beat" in it) from `schema_field_read("Shot")`, or uses Setup's "Beat field" (`sg_beat_field`); text, list and entity-link values all read (`_text`). `shots()` (cached per backend) carries each shot's beat; `beats()`/`shots_in()` come from it; with no beat chosen the Shot list is the whole sequence and picking a shot fills its beat in (`beat_of`, `_ctx_changed`). No beat field at all → beats from folders as before. "Test ShotGrid" says which field was used. **Not run against a real site** — the field name on Aron's site is unknown.
  - **Preview shot vs Shot.** With Shot Mode off the third drop-down is labelled "Preview shot": the context (`inp["shot"]`) stays the beat / sequence / show, the chosen shot is only `inp["preview"]` and decides what the Input reads to look at (`set_context(..., preview=)`, `preview_shot`, `read_context`, `_ctx_normalise`). **Run** in that state (`run` → `context_shots` → `_run_shots`) works on every shot of the beat, else the sequence, each reading its own latest publish and writing to its own folder; a file picked by hand, or no sequence chosen, runs on the Input as it stands (`run_input`). Shot Mode on: the label is "Shot", the preview shot becomes the context; off again it goes back to preview. `pipeline.py --context` at beat/sequence level still runs once at that level (no fan-out there yet).
  - **The Input has a viewer**: clicking INPUT shows the loaded input (the preview shot) on the right, with a frame slider, the frame count / length and what colour it was read as (`_view_open/_view_load/_view_draw`), above the script log. It shows a frame the way MOV ↔ EXR does: a movie through `App._m2e_frame_values` (read as the Input colour says, converted to the working space) and both movie and frames through that module's display step `_e2m_exposed_display`; its frames are the app's standard box timeline (`App._timeline`) in the shared bar along the bottom (`_tl_frames["ngblock"]`), shown only while the Input is open.
  - **"What is published…"** on the Input's panel (`show_publishes`; `ShotgunBackend.publishes`/`shot_info`, `FolderBackend.publishes`): every Published File of the shot being read with task, type, version and file, plus the shot's cut in/out from ShotGrid; "Use this one now" sets the Input, "Always read this task / type" saves `task` + `sg_publish_type`. Added because on Aron's site the newest publish on the task was a long source clip rather than the shot — which publish type is the shot on his site is still unknown, so the read now chooses: `ShotgunBackend.latest_publish` with no type set takes the newest publish of each type on the task plus the newest Version with media (`versions`), and when there are several `pick_the_shot` reads the one whose length (`media_length`: frames in a folder, ffprobe for a movie) is closest to the shot's cut (`sg_cut_duration`, else cut out − cut in + 1), else the shortest; the reason is carried as `pub["why"]` and shown. A type named in Setup wins outright; "Version" as the type reads Versions. Tests: `TestTheShotNotItsSource`.
  - **Fix Missing Frames markers (shared code, on main)**: each row of the Found list starts with a tick box (`FF_TICK_ON/OFF` glyphs; a click within `FF_TICK_WIDTH` px toggles `fa["on"]` — `_ff_list_click`, `_ff_toggle_fault`); unticked markers stay listed and on the timeline in grey (`FF_OFF_COLOR`) and Fix skips them (`_ff_active_faults`, used by `_ff_fix_start`, the worker and `_pipeline_ff_after_scan`). Buttons "Remove selected" (`_ff_remove_selected`: the row selected in the list, whole, else the frame shown) and "Remove all in timeline" (`_ff_clear_range`); the right-click Clear marker menu is gone. Selecting a row selects that frame on the timeline and opens the range if it was out of view (`_ff_goto_fault`). In the node graph both buttons and the ticking are **Shot Mode only** (hidden / refused with the reason when off — `_shot_widgets`, the `_ff_toggle_fault` wrapper); the `on` flag is saved in the shot's `markers.json`. Detection ticks, Sensitivity and Thresholds are node settings, editable in either mode.
  - **A node opened on the Input's own files reads them as the Input says** (`force_working_colour(..., raw=True)`, set from `select`/`_preview` when the node's upstream path is the Input's path — i.e. nothing has run or been executed yet): before, the module's Auto guessed for itself and could disagree with the Input's viewer (a Scene-linear Rec.709 plate looked high-contrast in Fix Missing Frames). On a node's result or the ACEScg working copy the module still reads the tag (Auto), and a run always does. The modules' colour variables are no longer stored in a node's settings (`collect_settings` drops `CS_VARS`); changing the Input's colour clears the loaded previews.
  - **A saved script is published to ShotGrid as the work file** (the toolbar's **Publish workfile** → `publish_workfile`: a pop-up asks for notes, reminds once if they are empty, then `_do_publish_workfile` saves into the context's work folder and `_publish_workfile` → `ShotgunBackend.publish_workfile` registers it with the notes as the publish's description; plain Save only saves): a versioned copy `<name>_v###.stscript` beside the saved file, and a PublishedFile of type `sg_workfile_type` (Setup → "Work file type", default "Expansion Workfile"; the PublishedFileType is created if the site lacks it, with a clear message if the script may not) linked to the Shot, else the Sequence (a beat-level script too, the beat named in the description), else the Project (`_context_entity`), with the shot's task when it exists; `version_number` is the last one for that name + 1. The save itself never depends on it; a failure is said in the status line. Tests: `TestWorkfilePublish` (fake connection only).
  - **Load = the latest published work file of the level chosen** (`load_latest`, the toolbar's Load): with a sequence, beat or shot chosen it loads `shot_tracker.latest_workfile(cfg, ctx)` without asking — ShotGrid's newest work-file publish on that entity that is on this machine and inside the level's work folder (`ShotgunBackend.workfiles`; the folder test is what tells beats apart, since a beat's script is registered on its sequence), else the highest `_v###` script in the work folder, else the one saved last — keeps the chosen context, and goes on working on the unversioned `<name>.stscript` so a published copy is never saved over. Nothing chosen, or nothing published there: the file browser (opened in that level's work folder). Tests: `TestLoadLatestWorkfile`.
  - **"Run on shots…" opens on the scope of the drop-downs** (`pick_shot(..., scope=self.shot())`): with a beat chosen only that beat's shots are listed, with a sequence that sequence's, all selected from the start; with nothing chosen it lists the whole show, none selected. Rows show sequence / beat / shot; the task defaults to Setup's.
  - **The patience notice** (`NodeGraphUI.patience`): the app's own "models are external and slow" pop-up (`App._slow_model_notice`) is raised once at the start of a run from the graph — always for a run over shots (`_run_shots`), and for Run / Execute when the script has an AI node (`AI_NODES`). "I hear you" sets `app._ng_notice_heard` and keeps it away for the session. `run_script` still silences the modules' own notices during the run (one per node per shot otherwise).
  - **Nothing opens a Finder window by itself**: `install` replaces `app._reveal` with one that only passes a call made from a module's "Open output folder" button (`_jump_btn_widget`, told by the caller's qualname); a module finishing, and a graph run finishing, no longer open the output folder. The Output's panel has "Open folder" for the last result (`_reveal_now`).
  - **Results are published under the Expansion task.** `out_task` (Setup → "Publish under task", default `Expansion`) is separate from the task that is read (`task`, default `Generation`): `shot_tracker.out_context` swaps it in, so `output_dir` writes to `<level>/Expansion/studio_toolbox/v###`, and `ShotgunBackend.publish` (the Version + Published File of a shot's result) and `publish_workfile` link to that task — created on the shot if it is not there (`_task_entity(create=True)`), published unlinked with a log line if it cannot be. Publishing a result is now **on by default** (`sg_publish` True; `SETTINGS_VERSION` 3 treats an older file's False as the old default). Only a shot's result is registered; sequence- and beat-level runs fan out to shots anyway.
  - **One playhead for every node, and a timeline that opens on the whole shot.** Shared code (main): the timeline proxy has `go(i)` (select + show the frame, as a click) and a click tells `App._tl_pick_hook(timeline, i)` if set. The graph sets that hook (`_frame_picked` → `NodeGraphUI._frame`) and on opening a node calls `_follow_frame(module)`: waits for the module's clip, sets its range slider to the full clip when the clip is new to that module (`RANGE_BARS`; the modules' own default is a 22-frame window; a range the user set since is left alone) and `go`es to the shared frame, clamped to the clip (`TIMELINES`). The Input's viewer opens on the shared frame too.
  - **The modules' output folder is `StudioToolbox`, not `ADW`** in the Studio Toolbox editions (shared code: `App.OUT_ROOT` / `OUT_ROOTS` / `PAINT_OUT`, chosen by `APP_NAME`; AI-Toolbox on main keeps `ADW` and `ADW-Paint`). `_adw_output_root` still reuses an `ADW` folder an input already sits in. Paint writes `StudioToolbox/Paint_vNN`. The working copy is `StudioToolbox/WORK_vNN`. The `_adw_colorspace.json` sidecar keeps its file name (every reader looks for it).
  - **One picture at every node** (movie inputs). Two faults made a shot look different after MOV → EXR: (1) Fix Missing Frames' viewer on Auto ignored the folder's ACEScg tag and showed the values as Rec.709 (washed out) — `App._ff_to_display` now reads `_cs_tagged_key` (main). (2) codec overshoot / video super-white above 1.0 in the converted frames tripped `_resolve_input_colour`'s HDR test, so Upscale, Detail, Lens and Paint rolled the highlights off (`_ups_shoulder`) while Input, FF, SAM and Expansion did not — the graph now sets `app.m2e_legal_sdr = True` (`force_working_colour` for `exr`, and the Input viewer), and `_erun` / `_m2e_frame_values` pass `legal=` to `_cs_convert`, holding a Rec.709 / sRGB movie to 0..1 before it goes to ACEScg (PQ and the AI-Toolbox tab untouched; off by default on main). `CACHE_RULES` (in `node_signature`) was raised so older cached frames are not reused. Verified by sampling the screen at every node after MOV → EXR: identical values in Input, FF, Upscale, Detail, Expansion, SAM (Paint within 1–2 codes; Lens shows its effect). Still different by design: a genuinely HDR EXR plate is rolled off in the Upscale/Detail/Lens/Paint viewers and clipped in the others.
  - **The Input says its format**: `input_format(path)` → "Format:  MOV" / "EXR" / "PNG" / "EXR + PNG" and "Image sequence — N frame(s)." / "Movie file." in the Input's File card. `NodeCache.put` only replaces a node's old result within the same input's folder (another shot's cache stays).
  - **A new preview shot re-frames the open node**: `set_input` → `_reload_open()` re-runs `_preview` + `_follow_frame` for the open module node, and `_follow_frame`'s `frame_it` now always sets the range slider to the new clip's full length (it used to act only when the slider sat at the 22-frame default, so a slider left at the previous shot's length stayed there); a range the user sets afterwards is left alone. The Input's own timeline is set to the full clip too. The playhead keeps its frame, clamped to the new length. Verified in the window (30 → 60 → 3 → 30 frames) for Lens, Fix Missing Frames, Upscale.
  - **Run to Selected works on what the Input holds** (`execute` passes `input_override=<Input path>` and `shot=<Input shot>`): with a beat or sequence chosen and a preview shot, `run_script` used to look up "the latest publish" of the beat itself, found none ("Nothing is published for …") and never started — so nothing could be cached; on ShotGrid it could instead resolve a different file than the one previewed, whose fingerprint the graph then never matched. Also `_sig` now asks the window for the fingerprint (`NodeCache.sig_of` / `.script`) on a window run, so what a run records is exactly what `_draw_node` looks up (the engine and the window could disagree about a shot's work-file stamps). A Fix Missing Frames that finds nothing passes its input on and is cached as that folder (verified: frames and movie input, with and without Shot Mode, preview shot).
  - **Save and Load say which file** (`NodeGraphUI.confirm` → `messagebox.showinfo`/`showwarning`, plus the status line): "Save as…" (`save_as`), "Load" (`load_latest` — the latest work file with its version, where it came from and its notes; or `_load_and_tell` after the file browser), "Publish workfile" (saved + published as type/version, or saved but NOT published and why), and Project ▾ Save Project / Save Version / Load Project (`project_save`, `project_load`, read from `app._project_current_path`). `save()` itself stays silent (runs and publishes call it). Headless drives must stub `ng.messagebox.showinfo`.
  - **Bypass** (`is_bypassed(n, shot_mode)`, node field `bypass`): D on the selected node (canvas `<Key-d>`/`<Key-D>`) or right-click → "Bypass (D)" → `toggle_bypass`. A bypassed node gets a black X and "bypassed"; `_next` hands its input straight on (status `skipped`, nothing cached for it), and `node_signature` adds a "bypassed" marker so the nodes after it are no longer cached. Not for Input, Output, Merge. **Shot work is bypassed outside Shot Mode**: Paint Studio always, SAM 3 unless its settings hold a text prompt (`sam_text_var` — words work on any shot); the run's Shot Mode is `st["shot_mode"]` (from `app._ng_shot_mode`, True when headless) and is part of the fingerprint. Every `SHOT_ONLY` node carries a small hand gun top right (`_draw_gun`, the Shot Mode tile's). Tests: `TestBypass`.
  - **Run on shots shows itself**: `_run_shots` opens the Input (its viewer + the Script log under it, made taller) before the first shot, and `follow(ctx)` makes each shot the preview as it starts — Input `preview` + `path` (the run's resolved file), the Preview shot drop-down, the viewer — so at the end the preview is the last shot. The summary lines go to the Script log too. Verified on local storage (2 shots).
  - **The Output always says whether it published** (`_start_output`): "✓ published to ShotGrid: CODE (a Version and a Published File) under task Expansion", or "✖ NOT published to ShotGrid: …" with the reason (ShotGrid not set up / not a shot / switched off in Setup / the error). `ShotgunBackend.publish` no longer loses the Version when the Published File is refused: a local path outside the site's Local File Storages is retried as a `file://` link (`warning` says so), and a refusal returns `publish_id=None` + `warning`. Run on shots lists each shot's ShotGrid line in the summary, counts "Published to ShotGrid: K of N", and raises a pop-up when K < N. **Still never run against a real site** — Aron reported nothing visible under Expansion after a Run on shots; cause not yet known (waiting for his log lines).
  - **Run on shots drives the progress bar under the timeline**: for the length of `_run_shots`, `app.progress` is overridden on the instance by `overall(value, label)`, which folds every module's own progress into the whole job — (shots done + nodes done of this shot + the module's fraction) / shots — labelled "Shot 2/5 · sh020 · Lens Studio 5/12"; node status changes update it too. Removed (`del app.progress`) at the end, which sets "Run on shots done — K of N shot(s)". The end pop-up lists each shot, its version and whether it was published; Load / Publish workfile pop-ups state Version / Target.
  - **A review movie with every publish** (`make_preview_movie`, `_preview_movie`, `shot_tracker.preview_movie_path`, `ShotgunBackend.attach_movie`): after the Output publishes a shot's result, its frames are read by their colour tag, shown as the viewers show them (`_cs_to_lin709` → `_organic_linear_to_display`), piped to ffmpeg as H.264 yuv420p Rec.709 (≤1920 wide, `preview_fps` from Setup → More settings, default 24; mpeg4 if the ffmpeg has no x264) and written BESIDE the version folder as `<shot>_<name>_vNNN.mov`; then `sg.update(Version, sg_path_to_movie)` + `sg.upload(Version, …, field_name="sg_uploaded_movie")` so ShotGrid transcodes and plays it. `preview_movie: False` in the settings turns it off. Failures are logged ("✖ no preview movie", "✖ preview movie NOT in ShotGrid") and never fail the render. Only made when a publish happened (not on storage-only setups). Movie making verified for real; the upload only against a stand-in.
  - **Worker threads no longer write to the window** (`_thread_log(st)` / `_flush_thread_log`): the Output, the Input conversion and the preview movie run on threads and used to call `app._pipeline_log` → Tk from there, which can segfault the app (it did, in a headless drive). Their lines are queued and written by `_wait` on the Tk loop.
  - **A chain step renders every frame** (`App._pipeline_whole_range`, main): every module's Run renders its range slider's span, and loading a clip opens Lens Studio's slider on 22 frames and Expansion Studio's on 80 — so a graph (or Batch chain) run of a longer shot came out cut short (40 frames in, 22 out; verified, then fixed). `_pipeline_launch` now opens the slider over the whole clip before Run for Lens / Upscale / Detail / Expansion, and `_start_hand_work` does it for Paint. **Open design question (asked Aron 3 Dec):** "Run to Selected renders only the playhead's frame" — the modules can only show the frames their input folder holds, so a one-frame run leaves a one-frame timeline in the node's tab; options put to him (one frame / a few around it / the range slider's span; same button or a separate one). Models with a floor: Expansion's Wan VACE (81 frames), FF (needs neighbours), Paint / SAM / FF hand work are keyed by frame index of the whole clip.
  - **Run to Selected renders a few frames** (Aron's answers, 3 Dec: playhead ± 5; on the Run to Selected button). `run_window(script, nid, frame, count, shot_mode, whole=)` → `(lo, hi)` (hi excluded) or None = every frame: `FRAME_PAD` 5 each side, widened to a node's floor (`min_frames`: `FIXFRAMES_MIN` 25; `MODEL_MIN_FRAMES` by the node's selected models — `wan_vace` 81, `topaz`/`seedvr`/`flashvsr` 17, **the last three are guesses**), None when a non-bypassed SAM 3 or a Fix Missing Frames with saved markers is in the chain (their marks are on the clip's own frames) or the shot is no longer than the span. `run_script(frames=)`: a frame-folder Input is cut down at once (`link_frames` → `<session>.fLO-HI/pick`, then staged/converted as usual, the whole run lives in `<session>.fLO-HI`); a movie is converted whole in the input's own session (`node_signature(window=)` ignores the window for a movie's Input and MOV → EXR) and its frames cut down for the next node (`_next`, `st["wsession"]`). Paint's saved edits are shifted by `lo`. Window results have their own fingerprints; `cache_path` looks for the whole shot's result first, then any span on disk that holds the playhead (`windows_on_disk`, `_windows_here`), and `execute` re-uses such a span instead of cutting a new one — so moving a frame or two does not re-render. Node text: "all frames" / "fr 16–26"; boxes are recoloured when the playhead moves. The shared playhead counts in the whole shot: a tab showing a span starts part-way in (`_clip_offset`, `window_of_path`). Right-click → "Run to Selected (all frames)" (`execute(nid, all_frames=True)`); Run Chain and Run on shots are always every frame. Verified for real: frames + movie input with Lens, FF (25), re-use, all-frames; the AI models' floors are untested. Tests: `TestRunOnAFewFrames`.
  - **Cached frames are orange in the Input's timeline** (`cached_frames()` → "all" or the spans on disk in which some module node's result is a cache hit; `_view_frame_colour` is the timeline's `get_frame_color`, `FRAME_CACHED` `#9A5A1E`; the playhead box keeps its own colour). `_cache_changed()` (after a run, after Clear the cache) drops the memos and redraws the timeline. A module's own tab shows only the rendered span, so nothing is marked there.
  - **One range-slider span for every node** (`_range`, `_range_picked`, `_apply_range`; main: `_maya_range_bar` calls `App._range_hook(slider, v0, v1)` on the user's own drags, not on `set_n`/`set_view`): the span is kept in whole-shot frames like the playhead, put on each module's slider when its node is opened (the part of it the module's clip holds — a Run to Selected span starts part-way in; the whole clip when they do not meet), and reset to the whole shot only when the Input's path changes (`set_input`). Replaces the per-module "frame the whole clip" of `_follow_frame`. Verified with a real drag on Lens → FF → Upscale and a shot change.
  - **Every node has the same bottom strip** (`_uniform_tabs`, `_uniform_log`, `_small_log`, `_add_range_bar`; main: `App.UNIFORM_TABS` — True where `node_graph.py` sits beside `ai_toolbox.py` — makes `_timeline` draw every module's timeline full-width, tall and numbered). The graph adds a range slider to the strips that had none (MOV → EXR, SAM 3: `app.exr_range_bar` / `app.sam_range_bar`, sized by `_apply_range` since their modules never call `set_n`; the Input: `_view_rb`, `_apply_view_range`), renames every timeline heading to "Frames", and holds every Activity Log to one small size: `LOG_LINES` (5) where the Text has its own height (the box is fixed with `pack_propagate(False)` — the scrollbar asks for ~266 px otherwise), `LOG_PX` (150) by moving the divider where the log is the bottom pane of a vertical PanedWindow (MOV → EXR, SAM 3, Upscale, Detail, Expansion). Lens Studio's fold-away "Log" is opened and titled "Activity Log"; Fix Missing Frames' log gets the heading; the Input's "Script log" is "Activity Log". **Still different:** Paint Studio's log is in its left column; Lens and Paint have a Play / Loop row, Fix Missing Frames its Remove buttons; the Exposure / Gamma row sits above the log in some modules and below it in Lens. Checked by screenshot of all nine nodes.
  - **The review movie is the cut only** (`shot_tracker.cut_span(info, count)`, `make_preview_movie(span=)`, setting `preview_handles` — False by default, no UI): `_preview_movie` asks `shot_info` for the shot's `sg_head_in / sg_cut_in / sg_cut_out / sg_tail_out / sg_cut_duration`, finds the cut inside the published frames (head = cut in − head in; the head and the cut's length decide when the tail differs) and leaves the heads and tails out of the .mov — the published frames keep them. When ShotGrid has no cut fields, or they do not fit the frame count (cut longer than the clip, head unknown), every frame goes in and the log says which. **Never run against a real site**: field names are the standard ones, Aron's may differ.
  - **One settings-column width** (`_uniform_panel`, `_tab_split`, `PANEL_W` 420): each tab's horizontal PanedWindow had its own divider (FF / Lens 380, MOV → EXR / Upscale / Detail / Expansion 420, Input 440, Paint 460, SAM 500). On opening a node its divider is put where Expansion Studio's is (420, or wherever the user has dragged Expansion's this session).
  - **Wan inpaint on short shots** (main: `App._vace_fill(n, want)`, `_usc_ai_generate`, `_usc_ai_store(count=)`): a span under `VACE_MIN_GEN` (81) used to be refused ("the model will not generate fewer than 81"). It is now sent played forward-and-back up to 81 (no jump cut), the mask clip and the request are that long, and only the clip's own frames are stored. Billed as 81. **Not run against fal.** `CACHE_RULES` is 3: results cached while Lens / Expansion stopped at 22 / 80 frames are not reused. Expansion Studio's Shadows / Highlights tabs are `DarkTabs` (a ttk.Notebook is a light system box on macOS).
  - **Wan inpaint is given the whole shot** (`WHOLE_SHOT_MODELS`, `whole_shot_model(n)`): `run_window` returns None (every frame, heads and tails) when a non-bypassed node in the chain has `wan_vace` selected — it replaced the 81-frame span. `_watch_models` wraps `app._usc_models_changed`: switching Wan on while the Expansion node holds only a rendered span puts a red line under the graph telling the user to press Run to Selected (`_whole_shot_hint`).
  - **A shot's publish, to the show's spec (Aron, 3 Dec)** — all in `shot_tracker` unless said:
    - *Where and what it is called*: `output_template` default is now `{storage}/{shot_path}/{task_l}/v{version:03d}` (`{shot_path}` = SHOW/SEQ/SHOT for a shot — **no beat folder** — and the context for other levels; `{task_l}` = the task lower-cased) and `output_name` `{shot}_{task_l}_v{version:03d}` → `MOMR/Go-Kart/SH0120/expansion/v001/SH0120_expansion_v001.0951.exr`. `output_name(cfg, ctx, version)` names the files (`_start_output` passes it to `collect_output` instead of the Output node's name) and is the Version's and Published File's `code`; the Published File's `name` is the code without `_v###`. `OLD_DEFAULTS["output_template"]` is a tuple of the two earlier defaults; `is_old_default` drops them from a user's, a site's or a show's file.
    - *Frame numbers*: `input_numbers(root_input, shot_info)` → the Input folder's own numbers (951…), or ShotGrid's head in / cut in as the first for a movie; `collect_output(numbers=)`. Shot runs only — a plain local run still numbers as before.
    - *On the Version*: `frames_pattern(folder)` → `sg_first_frame`, `sg_last_frame`, `frame_count`, `frame_range`.
    - *Publish type*: `sg_output_type` ("Expansion EXR", made if missing via `_publish_type`).
    - *Links*: `publish(upstream=)` → `upstream_published_files` = the work file (`script["workfile"]`, set by Load-latest and Publish workfile) and what the Input read (`st["in_publish"]`: `resolve_input`'s row, or the Input node's stored `publish` — rows now carry `id` + `entity`; a Version row cannot be an upstream publish and is left out).
    - *Task*: `_start_task` sets `sg_status_list` to `ip` when it is `wtg` / `rdy` / empty.
    - *Shot*: `_set_latest` points `sg_latest_field` (default `sg_latest_expansion`) at the Published File, the Version or the code, by what `schema_field_read` says the field holds.
    - Every extra is tried on its own; a site that refuses one gets a "✖ …" note in the log (`r["notes"]`) and the publish still stands. Setup → More settings has "Result publish type", "Shot “latest” field", "Result name". **None of this has met a real site** — field names (`sg_latest_expansion`, `upstream_published_files`, status codes) are the standard / guessed ones.
  - **The modules' Run buttons are hidden** (`RUN_BUTTONS`, `_hide_run_buttons`: `eb`, `sm_run_btn`, `organic_run_btn`, `ff_fix_btn`, `sam_btn`, `usc_run_btn`, `ups_run_btn`, `det_run_btn` — forgotten, and their `pack`/`grid` made no-ops so a module cannot show them again). Preview buttons, Paint's Save Frame and MOV → EXR's other sub-tools stay. Main: `App.log` hands a line from a worker thread to the Tk loop (`after(0)`) — `runcmd` logged from its reader thread and segfaulted the app in a headless drive.
  - **A shot is read with its heads and tails** (`shot_lengths(info)` → (cut, head-in..tail-out), `pick_the_shot(whole_frames=)`, `handles_note`, `MAX_HANDLES` 24): of several things published on a shot's task the one whose length is closest to the shot WITH handles wins (it used to be the one closest to the cut — i.e. a cut-only copy); with only the cut known, the longest candidate within cut + min(48, cut) frames, else the closest to the cut. When what is read is shorter than head-in..tail-out, the row carries `note` and the Input's line / the run's log say "✖ no heads and tails: …". Nothing is trimmed anywhere in the graph except the review movie.
  - **Branch `nodes_optimised`** (from `studio-toolbox-nodes` d3a7632, 4 Dec): one layout for every node, and opening a node is fast. Measured headless (40-frame clip, every node type): opening a node took 10–550 ms (Upscale Studio 450–550, Detail 160–240) and some tabs moved after it opened; now 15–100 ms, nothing moves after.
    - *Only what differs is set* (`apply_settings` → `restore_changed`; `_pipeline_state_apply` skipped when `_pipeline_state_collect` already equals the node's state). Every `var.set` fires the module's traces — Upscale Studio re-read the frame and recomputed its frequency spectrum for each.
    - *Repaints held while a node opens* (`PAINTERS`, `_batched`, the `held` wrappers installed in `_one_layout`): no-argument calls of the modules' painters made during `select` are run once, after `update_idletasks`, at the end. Outside a `select` they run at once as before. `select` → `_batched(_select)`.
    - *No timed fix-ups*: the `after(300)` re-layout and `_follow_frame`'s 250 ms polling and 400/1000/2000 ms range re-applies are gone. Each module timeline's `set_frames` and range bar's `set_n` are wrapped: when the shown module's clip lands, `_follow_frame` / `_apply_range` run at idle. The settings width is set straight after `show` (`_uniform_panel` lays the tab out first). The modules' `_xxx_reset_sash` (scheduled 150 ms after `show`) are replaced on the instance by a plain redraw (and MOV → EXR's graphs at 150 px).
    - *One Activity Log* (`shared_log`, 4 lines, fixed height) in `app._tl_bar` above every timeline strip — outside the tabs, so it never moves. `app.log` is wrapped: a line for a module's log (`LOGS`) or the graph's `block_log` also goes to the shared log as "Lens Studio │ …" (the module's own, hidden, keeps its lines — tests and modules read them back). The modules' logs are taken off their tabs (`_hide_module_logs`: the pane of a vertical split when it holds only the log — MOV → EXR, SAM 3, Upscale, Detail, Expansion — else the box and its heading; Lens Studio's fold-away row), so each viewer gets the room.
    - *Every strip alike* (`_even_strip`): the "Frames" row is `STRIP_ROW_H` (24) high in every module, rows spaced the same, the modules' own counters replaced by one "frame N / M" (`_strip_label`, the frame in the whole shot). Measured: strip, log and settings column at the same place and size in all 11 node types.
    - *Output and Merge show a picture*: the block tab's viewer is always shown; an Output or a Merge shows what reaches it (`_what_reaches`: the node before's cached result, else the Input). The viewer's info is one line (it was two, and the viewer jumped).
    - Still differs between nodes: what each module has above / below its viewer (MOV → EXR's graphs, Exposure rows, Lens / Paint Play-Loop), so the picture's top and height vary by up to ~30 px; the engine still drives each module's own Run (no headless per-node processing).
  - **Shot-only nodes are red** (`SHOT_ONLY = ("smudge", "sam")`): red name, dark red fill, "this shot" under the name, and "— this shot only" in the add menus (macOS menus ignore colour). Fix Missing Frames is not red: it runs by itself and only hand-cleared markers are per shot.
  - Model fixes from a random-edit fuzz (`TestModelHoldsUnderAnyEdit`): a version-2 script whose Output wire was deleted loads back unwired (`normalise` only joins the Output for pre-Output scripts); `insert_after`/`branch_from`/`merge_back` refuse the Output/Input; `layout` starts each cut-off stream at its first node; `merge_back` refuses a merge that would loop (was possible on a cut-off stream); `remove_node` never leaves a self-wire.
  - Not verified against a real ShotGrid site (none reachable from the sandbox): `ShotgunBackend` is tested with a fake connection that answers like shotgun_api3; field names assumed are the stock ones (`Shot.sg_sequence`, `Task.content`, `PublishedFile.path/version_number/task/entity/published_file_type`, `Version.sg_path_to_frames/sg_task`). Verified for real here on a folder tree: pick shot, latest publish, per-shot work files for FF and Paint (real Paint render), run on two shots, shot output folders, CLI `--shot`. Tests: `python test_shot_tracker.py` (38).
- **Per-node settings**: click a node → its module's panel shows below with THAT node's settings (`select` → `stash` the open node, `apply_settings` the new one; `{"vars", "state"}` exactly as a Batch preset stores a module), so a module can appear any number of times. Setup and the Project menu are the only links on the right of the toolbar; SAM 3 and Paint Studio are nodes (`sam`, `smudge`). The Batch tab is still built (its engine runs the nodes) but nothing points to it.
- **Wires**: red = movie, yellow = image sequence, grey = nothing chosen (`kind_of`). A movie reaching anything but MOV → EXR (or the Output) gets a MOV → EXR node inserted (`enforce_converters`, on connect / set_input / branch).
- **Scripts**: `*.stscript` JSON, `version` 2 (`{"kind": "studio-toolbox-script", "nodes": [{id, type, path?, name?, layer?, settings?, keep_input?}], "edges": [...]}`), default folder `~/.ai_toolbox/scripts`. `pipeline.py run --script FILE [--input PATH] [--output DIR] [--json FILE]`.
- **Running**: `run_script()` walks `order()` — a topological order over both kinds of edge, so both arms of a branch finish before the Merge that needs them — applies each node's settings and starts it through `App._pipeline_launch`, polling `st["busy"]` / `st["result"]`; Merge and Output do their file work in a thread behind the same pair. It sets `app._pipeline_state` / `_pipeline_active` (Finder stays shut; Lens Studio's per-shot seeds key off the Input). A movie that still reaches a frame module is converted first.
- **Output block**: the script's one result folder. The modules still write their own folders while the chain runs, then `_start_output` → `collect_output()` moves the last node's frames to `<shot>/StudioToolbox_vNN/StudioToolbox.####.exr` (`default_output_dir`; or the block's `path` / `name`; CLI `--output`), with the colourspace sidecar and any Rec.709 movie, and `_tidy` → `remove_made_folders()` deletes the folders the run made (`st["made"]`: only folders a node wrote, born during the run, never the Input, the Output or a passed-through folder). `keep_intermediates` keeps them; a failed run keeps everything. The user's own Input frames are copied, never moved.
- **Input as a layer** (older than the Merge, still there): a node ON THE STREAM with `keep_input` hands the frames that went into it to the Output as `lens_in` / `expansion_in` / … (`INPUT_LAYER`, default on for Lens Studio, right-click to toggle, "+layer" on the node). Nodes on a branch are not on the stream; a Merge is how they become layers.
- Selecting a node also loads what it will work on into its tab when that is on disk already (`_preview`).
- Not done / known limits: no undo; node settings are captured when you leave a node, save or run (not live); no EXR → MOV node; a Merge takes one branch (chain Merges for more); the strip does not scroll — it shrinks nodes instead. Tests: `python test_node_graph.py` (32, no window needed). Verified for real here: a two-Lens-branch script → one `StudioToolbox_v01` with `R,G,B,A,BlowMask` + `lens_smudge.*` + `aberration.*`, working folders removed.

## Studio Toolbox (branch `studio-toolbox`)

On 5 October 2026 the app was branched into **Studio Toolbox**: the
same code with the four ADW modules removed — ADW-Blur (`rife`),
ADW-CurveLock (`curve`), ADW-AreaLock (`area`) and ADW-Interpolate
(`interp`). `main` stays AI-Toolbox. Everything below applies to both
branches except where noted.

What was removed: the four `_tab_*` builders, their `_rife_*`,
`_curve_*`, `_area_*`, `_interp_*`, `_ip_*` methods, the Blur run/pick/
PNG-cache cluster (`_rrun`, `_rpick*`, `_build_png_cache*`,
`_adw_generate_extra_pairs`, `_dual_timeline`, …), the project save/
load sections for `area`, `curve` and `rife` (an old project still
loads; those sections are ignored), their manual pages in Setup, their
demo steps, the Blur preset map, and their test classes.

What stayed, because other modules call it: the RIFE engine
(`_rife_inference_script`, `_rife_run_pair_stepped`, `_rife_upscale` —
Fix Missing Frames and Upscale Studio), every `_vace_*` helper and the
`VACE_*` constants (Fix Missing Frames, Expansion Studio, Upscale
Studio), `_ip_pv_frame` / `_ip_source_is_encoded` / `_interp_luma_small`
(the colour-aware frame reader and motion scan used by Fix Missing
Frames and Paint Studio), and `_fal_*`. The Wan request settings that
used to be Interpolate-tab widgets (`ip_vace_*_var`) are now created in
`_vace_init_shared_settings`, called from `__init__` before `_build`.

Branch numbers: pyflakes is **22** (was 64 on `main`); the full suite
on this branch has 178 classes. `tests_baseline.txt` is per branch.

The `ADW/` output root and the `ADW-Paint_vNN` folder name are
unchanged on purpose — they are the on-disk convention existing
projects rely on. Renaming them is in Open offers below.

## What this is

AI-Toolbox is a Python/Tkinter desktop app for VFX work, run on macOS. It
is one very large file, `ai_toolbox.py` (about 51,000 lines, one `App`
class), plus one test file.

| File | What it is |
|---|---|
| `ai_toolbox.py` | The whole app. |
| `test_organic_masks.py` | The whole test suite (176 test classes; the name is historical). |
| `_stub/torch/` | A fake `torch` so the app imports for tests without a real install. |
| `tests_baseline.txt` | The 28 tests that already fail in a Linux sandbox (see Testing). |
| `build_dmg.sh` | Builds the macOS .dmg. |
| `AI-Toolbox.bat` | Windows launcher. |

## Modules (tabs, in order)

The names on screen were changed; the code keeps the old keys and
prefixes. Use this table before searching.

| Tab | Tab key | Code prefix |
|---|---|---|
| Setup & Install | `setup` | `_setup_*` |
| MOV ↔ EXR | `exr` | `_exr_*`, `_e2m_*`, `_m2e_*` |
| Upscale Studio | `upstudio` | `_ups_*` |
| Detail Studio | `detail` | `_det_*` |
| Expansion Studio | `upscale` | `_usc_*` |
| Lens Studio (was ADW-Organic) | `organic` | `_organic_*` |
| Paint Studio (was ADW-Paint) | `smudge` | `_smudge_*`, `sm_*` |
| Fix Missing Frames, CurveLock, AreaLock, Blur, Interpolate, SAM 3 | | |

- **Expansion Studio** turns SDR into HDR (tone map, Topaz, Wan inpaint via
  fal). Writes EXR (ACES2065-1 or Linear Rec.709), or an HDR10 movie. Can
  write every ticked model as separate EXR layers ("Multi model output")
  and include `BlowMask` / `CrunchMask` channels.
- **Upscale Studio** is the same workflow for upscaling: SeedVR2
  (`fal-ai/seedvr/upscale/video`), FlashVSR
  (`fal-ai/flashvsr/upscale/video`) and local ESRGAN. SeedVR2 is capped
  (`UPS_MAX_SHORT_SIDE`), with a popup stating the resulting resolution.
- **Detail Studio** (added 23 Oct 2026) is Upscale Studio's workflow
  for texture at the input resolution: model tiles (ESRGAN / SeedVR2 /
  FlashVSR), Preview & Compare (Wipe / Diff / Detail on black), the
  frequency graph (limit line at 0.5/k = the downscale), per-model
  settings (`det_seedvr_noise_var`, `det_flash_accel_var`), the shared
  cache button and Multi model output (EXR layers). Each frame is
  downscaled (½ or ¼, `_det_downscale`), upscaled back, and the invented
  high band laid over the original (`_det_blend`: Detail only keeps the
  original's low band; Protect keeps the plate's own HF where its local
  energy matches the upscaler's; Strength blends). A model runs once per
  frame (`_det_mem` / fal cache); the sliders re-blend instantly
  (`_det_reblend` → `_det_view`). It calls Upscale Studio's helpers
  (`_ups_read_source`, `_ups_scene`, `_ups_out_px`, `_ups_fal_upscale`,
  `_ups_fal_args`, `_rife_upscale`, `_usc_write_frame`,
  `_usc_write_exr_layers`, `_ups_spectrum`, `_ups_render`) with its own
  state passed as parameters (`mode=`, `hdr=`, `sig=`, `read=`,
  `fal_kw=`, `noise=`, `accel=`) — never through `_ups_*` state. Paid models get the 1/k frames staged under
  `~/.ai_toolbox/detail_stage/<hash>/` so the fal cache hits on re-runs.
  Output `ADW/DETAIL_vNN/`, EXR tagged scene-linear.
- **Lens Studio** applies lens and sensor effects in linear float. Output
  goes to `ADW/Lens_Studio_vNN/Lens_Studio.NNNNN.exr`.
- **Paint Studio** is hand paint/smudge per frame.

## SAM 3

- The full run (`_sam_run`) writes `App.SAM_RUNNER_SRC` to
  `~/RifeApp/sam_runner.py` and executes it in the RifeApp venv, once per
  object, parsing `[i/total]` lines for progress. The runner is readable
  source, not a one-line string.
- Engines, chosen by `--temporal` (the Frame Linking checkbox): `1` is
  SAM 3's video tracker (`Sam3TrackerVideoModel`, streaming session),
  prompted once on `--prompt_frame` (the frame shown when Run is
  pressed) and tracked forward to the end, then backward to the start
  in a second session. `0` is the old per-frame engine, also the
  automatic fallback when the venv's transformers has no
  `Sam3TrackerVideoModel` (the Setup tab's SAM 3 row says so).
- Text prompts: with the video engine the detector (`Sam3Model`) finds
  the concept on the prompt frame and its box becomes the tracker's
  prompt; with points as well, the detector's box is added to them.
- `_stub/transformers` is a fake SAM 3 with the documented API shapes
  (a model that follows a bright blob); `TestSamVideoTracking` runs the
  real runner against it. The real model has never been run from the
  sandbox: the streaming API calls are taken from the transformers
  v5.20 docs for `Sam3TrackerVideoModel` and need checking on the Mac.
- The single-frame preview (`sam_server.py`) is unchanged and still
  per frame.
- Input colour (combo under the folder card, same choices as Upscale
  Studio: Auto / sRGB / Linear / ACES2065-1 / HDR PQ). `_sam_resolve_input`
  sets `_sam_in_mode` via `_resolve_input_colour`; `_sam_display_rgb8`
  reads EXR/DPX as float and converts (`_scene_from_raw` +
  `_organic_linear_to_display`) for the viewer, `_load_frame_bgr` (the
  preview) and the per-frame fallback; the full run passes `--colour` to
  the runner, which has the same maths (`float_rgb_to_display_u8`,
  checked pixel-for-pixel in `TestSamInputColour`) and reads EXR floats
  via OpenEXR -> cv2 -> ffmpeg `gbrpf32le`, since pip OpenCV usually has
  the EXR codec compiled out. PNG/JPG/TIF are display pictures whatever
  the choice says.

## Anamorphic (Upscale Studio and Detail Studio)

- Checkbox + squeeze factor (`UPS_SQUEEZES`: 1.33 / 1.5 / 1.8 / 2.0) in
  the Input card of both studios (`_anam_row`); `ups_anam_var` /
  `ups_squeeze_var` and `det_anam_var` / `det_squeeze_var`. An EXR with
  `pixelAspectRatio` > 1 ticks it and sets the factor on load
  (`_anam_autodetect`, `_exr_pixel_aspect`); a non-EXR source leaves the
  choice alone.
- Desqueeze happens in the reader: `_ups_read_source(..., squeeze=)`
  widens the base (and the HDR gain map) by the factor, so the
  upscalers, the viewer and the graph all see square pixels. Both runs
  call `_resqueeze` on the pixels to write (after `_ups_out_px`, i.e. a
  squeeze of linear light) and pass `pixel_aspect=` to the writers, which
  tag the EXR (`_exr_write_planes`, `_organic_write_exr`,
  `_usc_write_exr_layers`, `_usc_write_frame`).
- Output size: `_ups_model_size` = `_usc_target` on the desqueezed
  picture. A fixed preset (UHD) means 3840 wide AS SEEN, so the file is
  3840 / squeeze wide and keeps its aspect; a factor is a factor either
  way. Cache signatures carry `|sq=`.

## Batch: all shots in this folder (Upscale, Detail, Expansion, MOV→EXR)
- One toolkit, `_batch_*`, inserted before `_anam_row`. `BATCH_MODULES` maps a tab key to the module's running flag, accept, run, log, cancel flag and kind (`seq`/`mov`). `_batch_row(parent, key)` builds the tick box + Shot dropdown + count label; state in `self._batch[key]` (a property over `__dict__["_batch_d"]`, stub-safe).
- Hooks: each module's accept starts with `if self._batch_wants(key, path): return` (sets the root, scans shots, loads the picked shot through the same accept with `_batch_loading` set); each Run starts with `if self._batch_wants_run(key): return` (confirms, then `_batch_next` loads shot i, calls the module's own Run and polls its running flag every 400 ms; a Run that does not start counts as failed; the module's cancel flag ends the queue). `_e_accept` was split out of `_epick`; `_erun` now keeps `_e_running`.
- Output while a batch runs: `_adw_versioned_output_dir` / `_adw_peek_next_version_dir` defer to `_batch_output_dir` → one version folder per module per batch with a subfolder per shot (`ADW/UPSCALE_v03/sh010`). The version folder is itself a batch root for the next module. `_adw_propagate_output` and `_batch_reveal` only fire on the last shot; `_slow_model_notice` once per batch.
- `_batch_confirm` (None → messagebox) is injected by tests. Tests: `TestBatchShots`.

## Colourspaces — one list, every module (28 Oct 2026)
- `CS_KEYS` linear/srgb/rec709/pq/acescg/aces; `CS_NAMES` ("Scene-linear Rec.709", "Display sRGB", "Display Rec.709", "Display PQ / Rec.2020", "Working ACEScg (AP1)", "Archive ACES2065-1 (AP0)"); `CS_IN_CHOICES` = Auto + names, `CS_OUT_CHOICES` = Same as input + names; `CS_LEGACY` maps every old dropdown string; `_cs_key(choice)`; `CS_IN_TIP` / `CS_OUT_TIP` are the ⓘ texts; `_cs_combo` builds a dropdown.
- Hub is scene-linear Rec.709 (1.0 = diffuse white): `_cs_to_lin709(a, key)`, `_cs_from_lin709(lin, key)`, `_cs_convert(a, src, dst)`. PQ = ST.2084 with Rec.2020 primaries, 1.0 linear = `HDR_SDR_WHITE` (100 nits). ACEScg via `_M_709_TO_AP1`. `CS_NUMPY_SRC` is the same maths as plain numpy for venv scripts (SAM EXR merge); a test checks parity.
- `_cs_out_key(choice, in_key, movie)` — Same as input = the input's key; a movie only holds a display space (rec709 fallback). `_cs_sidecar(key)` → (colorspace, primaries) for `_adw_write_colorspace`; `_cs_tagged_key(folder)` reads it back (primaries now also "acescg"/"pq"/"srgb"/"rec709"). EXR writers take `tag=` (chromaticities for aces / acescg, `ACES_AP1_CHROMA`).
- Upscale / Detail: `UPS_IN_CHOICES = CS_IN_CHOICES`; `_resolve_input_colour` resolves via `_cs_key` + tagged key; modes now include rec709 / acescg; `_ups_eotf(mode, explicit)` — sRGB curve only when Display sRGB was chosen by hand; `_ups_out_px(..., out=key)`; `ups_cs_out_var` / `det_cs_out_var` + "Writes →" labels (`_ups_cs_out_key`, `_det_cs_out_key`, `_cs_out_note`).
- Expansion: `usc_cs_out_var` (default Archive ACES2065-1) replaces the EXR colour combo; `_usc_cs_out_key(exr)` — Same as input on an expanding run = linear EXR / PQ movie; the HDR write converts `_lin` with `_cs_from_lin709`; `_usc_exr_aces()` kept.
- Lens: `LENS_IN_CHOICES = CS_IN_CHOICES`; `_organic_source_cs` holds rec709 / acescg on top of the old flags; `_organic_in_key`, `_organic_cs_out_key(fmt)`, `organic_cs_out_var`; `_organic_write_frame(..., cs=)`; `_organic_load_linear(..., cs=)`.
- MOV→EXR: `_m2e_keys(csp, out, transfer)`, `_m2e_plan(in, out)` → (zscale vf or "", mid_key); everything from mid_key to out_key is `_cs_convert` in the app (one loop replaced the linearise + ACES loops); `_m2e_src_transfer` probed on pick.
- Paint: `sm_cs_out_var`; `_smudge_natural_out`, `_smudge_cs_out_key`, `_smudge_aces_out(lin, dst, g=)` rewrites the ffmpeg EXR in the output space; a Run with a different Output re-encodes copied frames too (`_reencode`).
- Fix Missing Frames: `ff_cs_var` is now Input colour (Auto…), `ff_cs_out_var`; `_ff_target_convention` returns (ext, CS key); `_ff_write_repaired_frame` takes the key; the copy step converts EXRs when Output differs.
- SAM 3: `sam_cs_out_var`; the EXR merge script gets `cs_in` / `cs_out` and converts RGB with `CS_NUMPY_SRC`; the SAM runner's `float_rgb_to_display_u8` knows rec709 / acescg / pq-2020.
- ADW modules (AI-Toolbox only): one shared row `_adw_cs_row` bound to `adw_cs_in_var` / `adw_cs_out_var`; Input drives `adw_source_encoded_var` and `_adw_gamma_encode` converts aces/acescg/pq to 709 linear first; `_adw_cs_finish(out_dir, log)` converts written EXRs after the render (called from the four `*_after_run_sendto` / `_vace_apply_done`).
- Tests: `TestColourspaceToolkit`; the old name-based tests were rewritten.

## Output names and the Rec.709 preview MOV (28 Oct 2026)
- `_adw_out_stem(name, frames, i)` names every studio frame `<Module>.<plate frame>` (`UPS_OUT_NAME` Upscale_Studio, `DET_OUT_NAME` Detail_Studio, `USC_OUT_NAME` Expansion_Studio, Lens unchanged); movies encode via `_adw_glob_input(folder)` (ffmpeg glob) so numbering need not start at 1.
- `_adw_rec709_mov(out_dir, name, fps, log_w, key, frames)` reads the written frames back, converts the folder's colourspace to Display Rec.709 and encodes `<name>_Rec709.mov` (ProRes 422 HQ, bt709 tags). `_mov709_row` is the "+ Rec.709 MOV" tick box in the three studios' Output cards (`ups_mov709_var` / `det_mov709_var` / `usc_mov709_var`, ignored when Write is a MOV); Lens's and Paint's "Out .MOV" boxes were relabelled and Lens now encodes through the same helper (its old `_organic_encode_mov` is unused). Tests: `TestStudioOutputNames`, `TestRec709PreviewMov`.

## Batch tab: presets that run without the UI (4–6 Nov 2026)
- The "Batch" tab (key `pipeline`, built last in `_build`; code is `_pipeline_*`) ticks which modules run — Fix Missing Frames, Upscale Studio, Detail Studio, Expansion Studio, Lens Studio, always in that order — and saves a preset. `PIPELINE_STEPS` = (key, label, var prefix): exr/`exr`, fixframes/`ff`, upstudio/`ups`, detail/`det`, upscale/`usc`, organic/`organic`. `PIPELINE_AUTO = ("exr",)`: MOV→EXR is not a tick, it always leads and skips itself on a frame-folder input. `PIPELINE_DEFAULT_ON` = fixframes + upscale.
- A preset is JSON — `~/.ai_toolbox/presets/NAME.json` (`PIPELINE_DIR`, "Save preset") or any path ("Save as…" / "Load file…", `pipe_preset_file`) so it can live with the job: `{"steps": [...], "modules": {step: {"vars": {...}}}}`, collected with `_project_collect_vars(prefix)` — every tk Var of the six tabs — and applied with `_project_restore_vars`. `_pipeline_preset_collect/_save/_read/_apply/_list/_preset_path` (read/list/path are classmethods so the CLI can use them without a window; `_preset_path` accepts a name or a path).
- `_pipeline_run(preset, input, steps=None, on_log=None, on_done=None)` is a Tk `after`-driven state machine (`_pipeline_state` dict): `_pipeline_step` calls the tab's own accept + Run (`_e_accept/_erun`, `_ff_accept/_ff_scan_start` then `_ff_fix_start` only when `ff_faults` is non-empty, `_ups_accept/_ups_run`, `_det_accept/_det_run`, `_usc_accept/_usc_run`, `_organic_load_folder/_organic_run`), `_pipeline_wait` polls the running flag (`_e_running`, `_ff_busy`, `_ups_running`, `_det_running`, `_usc_running`, `_organic_running`) every 500 ms, then `result()` finds the output folder (`dirname/EXR`, the `FF_` folder, newest `ADW/UPSCALE_vNN` / `DETAIL_vNN` / `EXPAND_vNN` / `Lens_Studio_vNN` via `_pipeline_newest`) and feeds it to the next step. Every module's "Batch: all shots in this folder" tick is cleared first (`_batch_d`) so accepts stay single-shot. A step that does not start or writes nothing ends the run (`_pipeline_finish(False, err)`), on_done(ok, {step: folder}).
- While a run is active `_pipeline_active` is True: `_reveal` (now an instance method) opens nothing, `_slow_notice_heard` is set so the slow-model popup stays away. The tab's own Run reveals the last output when done.
- Beyond `<prefix>_*` tk Variables a module's preset also holds `PIPELINE_EXTRA_PREFIXES` (Lens Studio's effect controls are `og_*`) and a `state` dict from `_pipeline_state_collect/_apply`: the model tiles' selection + render model for Upscale/Detail/Expansion (`_ups/_det/_usc_sel`, `_view_pref`, re-synced via `_models_changed()` + `_redraw_tiles()`), and Lens Studio's solo/mute per effect (`_organic_fx_solo/_mute`, `_organic_fx_sync()`). Any new non-Var setting a module's Run reads must be added there, or presets silently miss it. The settings view shows state as ★ lines.
- Settings view (right column, `pipe_view_txt`, `_pipeline_view_refresh`): for every ticked module, each setting as the tab holds it now (`_pipeline_pretty_key` strips prefix/`_var`); with a preset loaded (`pipe_loaded`, set by load/save) lines that moved since are marked ● with the preset's value, and the header counts them. Buttons jump to each module's tab (`show(key)`); `show("pipeline")` refreshes the view. Workflow: load preset → open Expansion → change → back to Batch → Save preset.
- `pipeline.py` (repo root) is the CLI: `list`, `show --preset NAME|file.json`, `run --preset NAME|file.json --input PATH [--steps ...] [--json FILE] [--quiet]`; it builds `App(modules=["pipeline"])`, withdraws it, runs the preset and exits 0/1. It is still a Tk program: it needs the app's Python (the launcher writes it to `~/.ai_toolbox/python`) and a logged-in desktop session on the Mac. Tests: `TestPipeline`.
- Not done: packaging the batch runner as its own app/DMG — Aron said "it is not done yet".

## Lens Studio: effect as an EXR layer (8 Nov 2026)
- Tick "Effect as EXR layer “lens”, source stays main" (`organic_layer_var`; `_organic_layer_mode(fmt)` = tick + an EXR Write format; `LENS_LAYER = "lens"`). Each output EXR is then a copy of the source frame — header, data window and every channel's bytes untouched (R, G, B, A, BlowMask, mattes…) — plus the render as `lens.R/G/B` (`_organic_write_layered(dst, src, rgb, half, layer)`; an existing `lens` layer is replaced; header attributes that cannot be re-written are dropped on a second attempt).
- The layer is written in the SOURCE's colourspace (`_organic_in_key()`), so Output colour is ignored and the folder sidecar is the source's key; the worker converts with `_cs_from_lin709(out, key)`. The plate's own values are not touched by the Expansion adjustment (that only feeds the render). A non-EXR source frame falls back to a plain render with one log line.
- `_adw_rec709_mov(..., layer=)` + `_exr_read_layer(path, layer)`: the "+ Rec.709 MOV" shows the lens layer in this mode. Tests: `TestLensLayerOutput`.

## Lens Studio: seeds vary per shot (10 Nov 2026)
- "Vary seeds per shot" (`organic_seed_shot_var`, default on). `_organic_shot_key()` = the shot's path with generic folders stripped (`_ORGANIC_GENERIC_DIR`: ADW, EXR, FF_*, *_vNN, *_frames, *_EXR, Lens_Studio*), taken from the pipeline input (`_pipeline_state["input"]`), else `_organic_src_movie`, else `organic_folder` — so plate, Expansion output and Fix output are one shot. `_organic_shot_offset()` = md5 of that key → 1..996 (0 with the tick off / nothing loaded). `_organic_params()` shifts `_ORGANIC_SEED_KEYS` (smudge, scratch, bloom noise) with `_organic_seed_for(base, off)` (kept in 1..999), so preview and render agree; `_organic_frame_seed` adds the offset for grain; the worker logs the effective seeds. Tests: `TestLensSeedsPerShot`.

## Install on a bare Mac: everything from the app (25 Nov 2026)
- Goal: download the DMG, open the app, press buttons — no Terminal typing. Two halves, because the app cannot start without a Python:
  1. **Before the app can run** (studio branch): the launcher in `build_dmg.sh`, finding no Python with torch/cv2/numpy/PIL/OpenEXR, shows "Set it up now?" and opens `Resources/setup_python.sh` (source: `tools/setup_python.sh`) in Terminal via `~/.ai_toolbox/setup_python.command`. That script installs Miniforge into `~/.ai_toolbox/miniforge3` (or reuses an existing conda), creates env `studio-toolbox` (Python 3.13 + ffmpeg from conda-forge), pip-installs torch, torchvision, opencv-python, numpy, pillow, OpenEXR, fal-client, onnxruntime, transformers, writes `~/.ai_toolbox/python` and reopens the app. No Homebrew, Xcode or password. `dmg/Set Up Python.command` runs the same script by hand. The launcher also puts the chosen Python's bin first on PATH.
  2. **Inside the app** (main): Setup & Install has a "Python packages" component (`PYTHON_PACKAGES`: OpenEXR, fal_client, onnxruntime, transformers — detect via `_python_missing`, Install = `sys.executable -m pip install`, Test = import in a subprocess); ffmpeg Install tries `conda install -p <env> -c conda-forge ffmpeg` first (`_conda_env_of()`), Homebrew only as the fallback; at import the interpreter's bin folder is prepended to PATH so the env's ffmpeg is found when launched from the Dock.
- Not verified on a real Mac from here: the Miniforge download/installer run and the dialog → Terminal hand-off (the script was exercised on Linux up to env creation). Tests: `TestSetupInstallsThePython`.

## Z Depth node — Video Depth Anything Small (6 Dec 2026, nodes_optimised)
- `depth_node.py` (engine) + node type `depth` ("Z Depth", engine-native like EXR Merge: `_MODULE["depth"] = None`, `_start_depth` thread dispatched in `_next`, settings in `n["settings"]["depth"]` so `node_signature` covers them). Panel: `_depth_panel` (Values: near white / near black / raw; Detail: 518 / 756 px; model status + "Download now" → `_depth_download`).
- Model: code from GitHub `DepthAnything/Video-Depth-Anything` pinned at `CODE_SHA` (only `video_depth_anything/`, `utils/util.py`, LICENSE kept), weights `depth-anything/Video-Depth-Anything-Small/video_depth_anything_vits.pth` (116 MB, Apache-2.0) into `~/.ai_toolbox/models/video_depth_anything`; missing einops/easydict/tqdm/torchvision pip-installed into `sys.executable`. All fetched by the first run (or the button).
- `_import` isolates the model's top-level `utils` package from ours; `_lean_attention` swaps DINOv2 attention for `F.scaled_dot_product_attention` (same result to 1e-7; the stock attention ran out of memory). fp32 off CUDA, `PYTORCH_ENABLE_MPS_FALLBACK=1`, MPS/CUDA error → retries on CPU.
- Frames are read as they look on screen (`_resolve_input_colour` → `_cs_to_lin709` → display transform), at most 1280 px, depth normalised over the whole clip (0.5–99.5 percentile; per frame would flicker), resized back to full res, written as EXR R=G=B half + Z float, same file names, working-colour sidecar. Movies refused (needs MOV → EXR before it). Run to Selected gives it at least `DEPTH_MIN` = 32 frames.
- To keep the picture: branch Z Depth off and EXR Merge it back (layer e.g. `depth`).
- Not verified: real weights (huggingface.co is blocked from the dev sandbox; tested with random weights on CPU, 40 frames 480×270 ≈ 2 min), MPS on a Mac. Tests: `TestZDepth`.

## One compare, one look (7 Dec 2026, nodes_optimised)
- `_one_compare()`: the studios' own Wipe / Diff buttons are hidden (`OWN_COMPARES` + `_ups_mode_btns` / `_det_mode_btns` "wipe","diff"; Lens ROI, "Hi on black", "Detail on black" stay) and their wipes are pinned shut by class-level properties `_usc_wipe_t` / `_ups_wipe_t` / `_det_wipe_t` (always 0.0, sets ignored — a data descriptor on `type(app)`, graph builds only), so each viewer shows its result whole. Modes left in "diff" are put back.
- `_plain_ticks()`: every `Checkbutton` in the app restyled as Lens Studio's (fg white, selectcolor #2A2A14, FSM); "Add as EXR layer" keeps red/bold.
- CompareView: zoom/pan (`zoom`, `cx`, `cy`; `_fit` crops the source rect; scroll, ⌥-drag, − + 1:1 ⊙ buttons) and Exposure / Gamma (`ev`, `gamma`, applied to the drawn picture) in a foot strip (`FOOT_H`) under the overlay. On the BLOCK_TAB (Input / Output / Merge / Z Depth / Normals / AdjustMotionBlur / Retime) the overlay is always the viewer when the node has a result (`own`), so those nodes have the same exposure, gamma and view buttons as the module tabs.

## Render = the one frame (7 Dec 2026, nodes_optimised)
- `FRAME_PAD` 5 → 0: Render / Run to Selected renders only the playhead's frame (`run_window` → (f, f+1)). Wider only when a node needs it (`min_frames`): AdjustMotionBlur `max(3, 2·ceil(shutter/720)+1)`, SAM 3 (text) `SAM_MIN` 3, Z Depth temporal-on 32, Fix Missing Frames 25, fal video models 17. Whole clip still for SAM 3 – Shot (marks on the clip's frames), Retime, Wan inpaint. Whenever it is more than one frame, `frames_notice(text)` pops a small non-blocking window (auto-closes after 9 s) saying why and which frames; `ui.last_frames_notice` for tests. Run Chain / Run on shots / right-click "all frames" unchanged.
- Compare's wipe sides are labelled Selected / Other (were A / B), in the bar's note too.

## Nodes add to the stream; the Output shows the final image (7 Dec 2026, nodes_optimised)
- Z Depth and Normals never strip channels: every EXR source frame is read whole and rewritten with the node's data added — layer on: `Z` + `depth.R/G/B` / `N.R/G/B`; layer off: `R,G,B` replaced by the depth/normal picture (+ `Z`), every other channel (A, mattes, other layers) kept. Decided per frame (`exr_f`), not all-or-nothing on the folder; non-EXR frames get a picture of their own. `depth_node.run` derives the mode from `layer` itself.
- `NodeGraphUI.final_path()`: the Output's own folder from the last Run Chain (`_outputs[output]`) if it still holds frames, else the cache of the node before the Output. `_what_reaches(Output)` shows it ("Final image"); with nothing rendered it shows the Input and says so. For a Merge it now names the node whose result is actually shown. `CompareView.result_path(output)` → `final_path()`, so Show / Compare work on the Output too.

## Show dropdown in the viewport; Z Depth "Depth as" (7 Dec 2026, nodes_optimised)
- The View cards on Z Depth / Normals are gone (`_view_card`, `_view_chan`, `_z_image`, `_n_image` removed). Z Depth's Output card: Add as EXR layer + **Depth as** grey / heat (`settings.depth.show`, `SHOWS`). With the layer on the file holds RGB(A)+everything untouched, `Z` float, and `depth.R/G/B` half = `depth_picture(z, opts, show)` (grey = `to_display` replicated, heat = TURBO). Layer off: main RGB = grey/heat picture, plus Z. Sidecar gains `show`, `layer`. Normals: "Written as" moved into Output.
- Viewport bar now starts with **Show** (`CompareView.layer`, `layers_of(path)` → RGB, plain channels, then layers as name / name.X; `shows()` cached per frame). Any choice but RGB draws that channel/layer of the open node's result over the module's viewer (`_show_only`, `shown()`): 3-channel `DATA_LAYERS` (N, depth…) as-is (normals −1..1 → 0..1), other 3-channel layers through the display transform, `Z` via `to_display` + sidecar, other single channels clipped 0..1. With Compare on, both A and B are shown in that layer (B falls back to RGB). `_compare_soon` now always refreshes (the dropdown is current with no Compare).

## Compare in the viewport (7 Dec 2026, nodes_optimised)
- `compare_view.py`, `CompareView` (ui.compare), installed by `_one_layout` on every module tab + BLOCK_TAB: a bar packed at the top of the viewer pane (under the docked graph strip) — Compare tick, "vs" dropdown ("Previous node" + every upstream node, nearest first, `choices`), Wipe / Difference / Dissolve, Mix/Gain slider — and a canvas `place`d over the module's viewer while on. State is shared across tabs.
- A = open node's cached result, B = target's (`result_path`: cache, or the Input's own folder), at the shared playhead frame (`ui._frame`, window offset honoured); read as the viewers do (`_ups_raw_float` → `_cs_to_lin709` → `_e2m_exposed_display`), small picture cache. Not rendered → says so.
- Wipe: drag moves the line, right-click within 14 px of it turns it 45° (`near_line`, `wipe_side`). `compose()` is pure (tested).
- Refreshed via `ui._compare_soon()` from `_select`, `_frame_picked`, `_cache_changed`.
- SAM 3 nodes (`sam`, `samshot`): extra target `MASKED` ("Masked element over colour"), first in the dropdown and auto-chosen when a SAM node is opened: A = plate, B = `over_colour(pic, A channel, app.sam_removal_color)` (swatch colours, Checker, B&W = matte) from the node's own cached frames; follows the swatch. SAM's own Wipe button is hidden in the graph (`OWN_COMPARES`).
- SAM nodes (7 Dec, later): opening one turns Compare ON with MASKED + Wipe (the on-state from before is restored on leaving, `_on_before`); Difference / Dissolve are not packed (`_sam`). Not rendered → no overlay (SAM's own viewer stays for placing prompts), bar says to Render. `_sam_no_wipe()` wraps `app._sam_set_mode` so "wipe" becomes "include" (the module put itself in wipe after preview/run; with its button hidden it was stuck) and resets `sam_mode` on node open and after runs. `sam_preview_btn` hidden (`OWN_COMPARES`).
- SAM Preview is back (`sam_preview_btn` no longer hidden): one frame, uncached, for tuning. `_sam_no_wipe` replaces `app._wipe_draw_on_main` with `to_compare`, which hands `_wipe_orig_base` / `_wipe_mask_base` (plate, element over colour — the module rebuilds them on every slider / colour change via `_sam_reapply_preview`) to `CompareView.set_preview(nid, frame, a, b)`; `_masked` shows that for the same node + frame, ahead of the cache; cleared by `_cache_changed` (a render).
- **SAM nodes never actually waited for SAM 3** until 7 Dec: `sam_is_running` asked the button frame for "text" (a `_mkbtn` is a Frame + `_lbl`), the TclError was swallowed as "not running", so every run ended "✖ SAM 3: did not start" at once while SAM 3 carried on in the background. Now reads `sam_btn._lbl`. `sam_jump` (Open output folder) hidden on SAM nodes.
- Note: Tk `Canvas.lift` is tag_raise — use `tk.Misc.lift(cv)`.

## Cancel fal render (7 Dec 2026, all branches)
- `App._fal_cancel_btn` in the window's progress bar, packed only while `_fal_hold_n > 0` (`_fal_cancel_show` from `_fal_hold_begin/_end` and `progress(-1)`). Click → `_fal_cancel_all()`: confirm, `_fal_cancel_req = True` (every `_fal_call_with_watchdog_inner` wait raises at its next poll, whatever its own cancel_check), raises `FAL_CANCEL_FLAGS` (`_usc_cancel`, `_ups_cancel`, `_det_cancel`, `_ip_vace_cancel`), runs `_fal_cancel_hooks`. `VACE_FAL_POLL_S` 5 → 1 s.
- Graph (`install`) registers `NodeGraphUI._fal_cancelled`: sets the run's `cancel` (`_next` stops) and empties Run on shots' remaining queue (`_shots_queue`).
- Tests: TestFalCancel (test_organic_masks), TestFalCancelInTheGraph.

## Retime node + shutter graphic (7 Dec 2026, nodes_optimised)
- `retime_node.py`, type `retime` (ESTIMATORS, folder `Retime_vNN`): ADW-Blur's speed-up rebuilt on AdjustMotionBlur's engine. `motionblur_node.run_times(app, src, out_dir, names, times, outs, chans_from, ...)` is now the shared engine: output j = Σ w·clip(t) over `times[j]`, written as `outs[j]` with other channels from source frame `chans_from[j]`. Worker job takes `times` (per-output [(t, w)]) instead of `plan`; `moment_at(t, count, steps)`.
- Retime: output j at source time j×Speed; shutter measured in OUTPUT frames (spans Speed×Shutter/360 source frames); samples grow with the span (cap `MAX_SAMPLES` 33). `out_count(n, speed)`; frames renamed in the source's pattern from its first number (`numbered`); `_adw_retime.json`. `run_window` → whole clip for a Retime upstream. Speeds 0.25× … 8× (2.5× = 60→24 fps). Heads/tails retimed too; EXR Merge with an un-retimed branch will refuse (frame counts differ).
- Shutter now any angle 0–720 (`options` rounds), combo lists presets + the custom value.
- `shutter_graphic.py`: `ShutterGraphic` (Tk canvas pair, PIL-drawn): rotary disk (drag / scroll sets the angle, snaps 15°, Shift 5°, commits on release) + a ball rendered with the node's real sample plan (Samples, Weighting, Retime speed + source-frame ticks). Used in `_motionblur_panel` (shared by both nodes).
- Tests: TestRetime, TestShutterGraphic.

## AdjustMotionBlur node (7 Dec 2026, nodes_optimised)
ADW-Blur (main's `_tab_rife`, ~6k lines, not on the studio branches) rebuilt as an engine-native node: `motionblur_node.py`, type `motionblur`, in `ESTIMATORS` (folder `MotionBlur_vNN`), panel `_motionblur_panel`.
- What was optimised: ONE worker under RIFE's venv Python (`~/RifeApp/venv/bin/python3 motionblur_node.py --worker job.json`) loads the model once and walks the clip (ADW-Blur spawned a process per pair per doubling); float EXR in/out, no 8-bit PNG cache; frames encoded for RIFE with a reversible curve `encode`/`decode` ((x/(1+x))^(1/2.2)), in-betweens decoded and averaged in LINEAR; exact timesteps on RIFE ≥ 3.9 (`model.inference(a, b, t, scale)`), halving to 1/8 on older; shared moments made once (`made` cache); OOM → flow-scale ladder 1 → 0.5 → 0.25.
- `sample_plan(shutter°, samples, weight)` → centred offsets/weights; `moment(i, offset, count, steps)` → (k, f), clip ends clamp.
- Worker reads EXR with cv2 (`OPENCV_IO_ENABLE_OPENEXR=1`); if it cannot ("E noexr"), the app hands it float16 .npy frames instead. Worker emits "F i path" per finished frame; the app writes the EXR at once (`_write`: source copied, R/G/B replaced in their own type, all else untouched) and deletes the .npy. Progress + Stop as Z Depth.
- Not carried over from ADW-Blur: re-time / speed-up (a node keeps the frame count), motion mask, blend bias, caches, upscale. It only adds blur.
- Install = Setup's existing RIFE row (`SETUP_ROW = False`, `SETUP_NAME = "RIFE"`); MIT.
- Not verified: real RIFE (not installable in the sandbox — weights are on Google Drive). Tested with `weights=False` (a cross-fade stand-in under sys.executable). Tests: `TestAdjustMotionBlur`.

## Z Depth / Normals: install in Setup only, panels like the studios (7 Dec 2026)
- `setup_models_card` now adds two rows to Setup → **Components** with the app's own `_step_ui` / `_step_set` (keys `ng_depth`, `ng_normals`; button command re-pointed after each `_step_set`: Install → `ensure()` in a thread, Working → re-check). The separate "Local models" card and the nodes' Model card / Download button (`_model_card`, `_model_download`) are gone. A run still fetches a missing model; the panel shows one amber line pointing to Setup while it is missing (`_p_missing`).
- Panels rebuilt from module parts: `_p_combo` (app._combo + ⓘ tip), `_p_tick` (module-style tick + ⓘ); long explanations moved into tooltips; View buttons styled like the app's toggles (`_view_card(n, modes)`).

## "Add as EXR layer" everywhere + Render button (7 Dec 2026)
- One name, `NodeGraphUI.ADD_LAYER` = "Add as EXR layer", default on: Z Depth (`settings.depth.layer`; `options()` derives `output` add_z / depth_only, old `output` still read), Normals (`settings.normals.layer` → source EXR copied + `N.R/G/B` half via `depth_node.add_channels`; off = normal picture), Lens Studio (`organic_layer_var`, label renamed), SAM 3 (`sam_exr_var`, was "Multi-layer (+ per-object channels)", now default on). Lens/SAM renames are in ai_toolbox.py on all branches.
- Normals writes `_adw_normals.json`; panel has a View card (Picture / Normals, `_n_image`) via shared `_view_card`.
- **Render** button fixed at the bottom of every node's settings column (`_add_render_buttons`, packed side=bottom before the column's first child, for every module tab + BLOCK_TAB; `render_btns`): `render()` = `execute()` (Run to Selected), `run()` on the Output.

## Two SAM 3 nodes (7 Dec 2026, nodes_optimised)
- `sam` = "SAM 3": text prompts only, procedural, never auto-bypassed, not in SHOT_SPECIFIC (no work file). `samshot` = "SAM 3 – Shot": same module (`_MODULE` "sam"), Include / Exclude / Box + text, work saved per shot (`SHOT_SPECIFIC["samshot"] = "sam"`), in `SHOT_ONLY` → gun icon, bypassed with Shot Mode off. `SAM_TYPES` = both.
- UI: `_sam_tools(on)` on opening either node hides/shows `sam_inc_btn/exc/box`, clears points+bbox for the text node; `_sam_gate_clicks` rebinds the SAM canvas mouse once so nothing is placed while a text node is open (Pick Opaque/Transparent still work).
- Engine: both go through `_start_hand_work`; `sam` has no folder → runs on its text, or passes frames through with a log line when the text is empty.
- Older scripts: a `sam` node that had placed prompts is now a text node (its saved clicks are not read) — re-add it as SAM 3 – Shot.

## Slow-model notice narrowed; Lens layer default (7 Dec 2026, all branches)
- Blip Blop (`_slow_model_notice`) now only when the selection about to run has a **fal.ai video model** on: `App.FAL_VIDEO_MODELS` = topaz, wan_vace, seedvr, flashvsr. Gate `_slow_notice_due(attr)` reads `self.__dict__[attr]` (`_usc_sel` / `_ups_sel` / `_det_sel`; `SLOW_NOTICE_SEL` maps Batch keys). Graph: `patience()` now gated by `_has_fal_video_node()` (non-bypassed nodes' `settings.state.models`); `AI_NODES` gone. Tests: TestPatienceNotice; TestSlowModelNotice still passes (one `self._slow_model_notice()` per entry, after the guard).
- Lens Studio: `organic_layer_var` (Effect as EXR layer "lens", source stays main) **defaults on**; non-EXR source still falls back to a plain render with a log line.
- Merged main → studio-toolbox → studio-toolbox-nodes → nodes_optimised.

## Z Depth node, as planned (7 Dec 2026, nodes_optimised)
Built to the plan written in Aron's other chat (VDA Small only: Depth Pro 2 is research-only, VDA Base/Large non-commercial; DA3 Base is Apache but not needed).
- **Write**: `add_z` (default) copies the source EXR — header and every channel, raw bytes — and adds `Z` float (`add_z`, `read_exr`); `depth_only` = R=G=B shown + Z. Non-EXR frames fall back to depth_only.
- **Values** (`convert` / `to_display`): `norm` near=1 (default, ZDefocus far=0), `norm_inv`, `inv_z`, `distance`. Disparity → 0..1 over the clip (0.5–99.5 pct); 1/Z and Distance map linearly in 1/Z between Near and Far (scene units, not measured). **Sky = far** clamps at Far; off → beyond the clip's far end is infinite (Distance `FAR_AWAY` 1e6, 1/Z 0).
- **Detail** 518 / 756 / 1024. **Temporal** on = VDA's 32-frame windows; off = `net.forward` per frame (T=1), scaled per frame; `min_frames` then 1 instead of `DEPTH_MIN`.
- **Edge refine** (default on): guided filter (`guided`, He et al., cv2.boxFilter) at full res, guide = plate luma^(1/2.2), radius `edge_radius` = 2 model px.
- **Worker process**: `estimate_in_worker` saves frames .npy in `<out>/.work`, runs `python -u depth_node.py --worker job.json`; stdout protocol "P i n" / "L text"; MPS/CUDA failure → CPU inside the worker. Cancel kills it.
- **Stop** (graph toolbar, `stop_run`): sets `st["cancel"]`; `_next` finishes the run before the next node; estimators get `cancel=` (Z Depth stops at once, nothing kept — depth is scaled over the whole clip, so a part-run has no meaning).
- **Progress**: estimators get `progress=(fraction, text)` → `st["progress"]` → `_show_progress` in `_wait` → `app.progress`.
- **MOV**: a movie reaching an estimator goes through MOV → EXR first (`convert_for`, `_landed` starts the estimator).
- **Sidecar** `_adw_depth.json` (`sidecar()`): model, licence, convention, units, near/far, sky, size, temporal, edge. add_z also copies the source's `_adw_*.json` colour notes (the picture is unchanged).
- **Viewer**: panel View card Picture / Z grey / Z heat (`_view_chan`, `_z_image`, TURBO), shows the frame's Z min…max.
- **Setup**: `setup_models_card` (node_graph.install) adds "Local models (nodes)" under Components: status + Install for Z Depth and Normals.
- Folder `Z_Depth_vNN`, frames keep their source names (the graph matches frames by name). Old settings `look` are read as conventions (depth_only).
- Tests: `TestZDepth`, `TestZDepthPlan` (worker test needs /home/claude/vda_root, else skipped). Real weights unverified (HF blocked in sandbox).

## Normals node — MoGe-2 small (6 Dec 2026, nodes_optimised)
- Rule from Aron: **only models whose licence is clean for commercial use.** Video Depth Anything Small = Apache-2.0 (Base/Large are NOT — CC-BY-NC); MoGe-2 code + `Ruicheng/moge-2-vits-normal` weights = MIT. Rejected: NormalCrafter (weights licence unstated, "business licensing" by email), Marigold normals/IID (CreativeML Open RAIL++-M, use restrictions), DSINE (Imperial College licence), Cosmos DiffusionRenderer (NVIDIA Open Model License, 7B, CUDA). So **no albedo node**: nothing clean runs locally on video.
- `normals_node.py` + node type `normals`. Engine shared with Z Depth: `ESTIMATORS` {type: (module, folder)}, `estimator(t)`, `_start_estimator` (was `_start_depth`); panels `_normals_panel` / `_depth_panel`, shared `_model_card` / `_model_download`.
- Code: GitHub `microsoft/MoGe` at `CODE_SHA` 74fbce0, keeps `moge/model/**`, `moge/utils/{__init__,geometry_torch,geometry_numpy,tools}.py`, LICENSE. Weights from HF `model.pt` (config in the checkpoint). `utils3d` (MoGe's point-map helper, git-only install) is replaced by a stand-in during import when missing — normals never call it. Needs huggingface_hub, scipy, torchvision (pip on first run).
- Runs `net.forward(x, num_tokens)` (not `infer`), takes `normal` (OpenCV camera axes), batch 4, fp32 off CUDA. Detail = tokens 1200 / 2400 / 3600 (default 3600 = model default). Steady = ±1 / ±2 frame weighted average then re-normalised (single-frame model). Written as: camera_gl (x right, y up, z to camera, −1..1; default), camera_cv (raw), picture (0..1). EXR RGB half, same names, working-colour sidecar.
- Not verified: real weights (HF blocked in the sandbox; random-weight stand-in `_STAND_IN`, 40 frames 480×270 at 1200 tokens ≈ 40 s CPU). Tests: `TestNormals`.

## Fix Missing Frames: colour legend and clearing markers (28 Nov 2026)
- `FF_KIND_COLORS` / `_ff_kind_color(kind)` is the one table: Detection ticks (text + swatch), Found list rows (`_ff_list_refresh`, `itemconfig`), timeline boxes and the viewer annotation all read it. missing red, black purple, held amber, corrupt orange, colour-space blue.
- Clearing: `_ff_faults_without(faults, lo, hi)` trims/splits spans; `_ff_clear_markers(lo, hi)` applies it, refreshes list + timeline and logs. Buttons on the "Work frames" row: "Clear selected frame" (`_ff_clear_current`, the frame shown) and "Clear all in range" (`_ff_clear_range`, the range slider's span — whole clip when fully open). Right-click / Button-2 / Ctrl-click on a marked timeline box → `_ff_timeline_menu`: "Clear marker (frame N, kind)" and, for a multi-frame span, "Clear whole marker". A cleared frame is simply not repaired. User-facing frame numbers are the timeline's (index + 1), the Found list included. `_ff_redraw` now calls the proxy's `refresh()` (it called a non-existent `redraw()`). Tests: `TestFixFramesMarkers`.

## RIFE weights install themselves (25 Nov 2026)
- The RIFE installer script (`~/RifeApp/_install_rife.py`, written by `_step_install("rife")`) no longer stops at "manual download": step 4 installs the 4.25 `train_log` zip (a) from any zip in `~/Downloads` containing `flownet.pkl`, else (b) with `gdown <RIFE_WEIGHTS_DRIVE_ID>` into the RIFE venv, and only then (c) exits 2. On exit 2 `_rife_show_manual_instructions` opens the Drive page in the browser and says "Download, then click Install again" — the next Install finds the zip in Downloads. No Terminal commands. Google Drive is unreachable from the dev sandbox, so (b) is unverified there; (a) and the script are covered by `TestRifeWeightsInstallThemselves`.

## The Python the app runs with (9 Nov 2026)
- `PYTHON_NEEDS = ("torch","cv2","numpy","PIL","OpenEXR")`; `_python_missing()` checks by spec. `_remember_python()` writes `~/.ai_toolbox/python` ONLY when nothing is missing — a `python ai_toolbox.py` from a bare conda base used to overwrite it, after which the Dock app launched with a Python that could not read EXRs ("Lens Studio does not load EXRs any more"). The studio launcher (`build_dmg.sh`) checks the same five modules.
- A missing OpenEXR is said plainly: `_exr_module_missing(ex)` + `_exr_missing_warn(log_w)` (log line with the pip command every time, one dialog per session, none in pipeline mode); `__main__` warns at startup when OpenEXR is absent; Lens Studio's `_organic_load_linear` fallback uses it. Tests: `TestPythonNeedsOpenEXR`.

## Colour handling

- Every studio has an "Input colour" choice: Auto, display-encoded
  (sRGB / Rec.709), Linear Rec.709, ACES2065-1, HDR PQ / Rec.2020. Auto
  reads the EXR header, a sidecar `_adw_colorspace.json` in the folder, or
  the movie's transfer tag. Shared resolver: `_resolve_input_colour`.
- Internally everything is scene-linear Rec.709 float.
  `_lin709_to_aces` / `_aces_to_lin709` convert at the edges.
- ACES EXRs must be written through `_exr_write_planes(..., aces=True)`,
  which uses the newer `OpenEXR.File` API. The legacy Header API writes
  the chromaticities as zeros.
- Each output folder gets a sidecar via `_adw_write_colorspace` so the
  next module does not have to guess.
- HDR reference white is `HDR_SDR_WHITE = 100` nits.
- ffmpeg zscale wants `tin=iec61966-2-1`, not `tin=srgb`.

## fal

- `_fal_call_with_watchdog(..., alive=)`: the timeout (`VACE_FAL_TIMEOUT_S`,
  30 min) is measured from the last sign of life when the caller passes
  `alive` (a callable returning that time), not from the start — SeedVR2
  renders that kept reporting for 40 min were being killed at 30.
  `VACE_FAL_HARD_CAP_S` (4 h) still ends a job that talks forever.
  `_fal_video_submit` feeds `alive` from every queue update / log line,
  logs the request id and queue moves, and relays phase / queue / req /
  msg to `on_panel`.
- Upscale Studio and Detail Studio have Expansion Studio's standing fal
  panel (`ups_fal_panel` / `det_fal_panel`, under Run): `_ups_fal_upscale`
  takes `panel=(label, state_attr)`, calls `_fal_panel_begin` with the
  `_vace_estimate` for the span, notes every phase/update, records the
  render time (`_vace_record_render`) and ends with ✓ / the failure.

- All calls go through `_fal_call_with_watchdog`. While waiting on fal the
  progress bar freezes with a red/black fal mark, and Preview becomes
  Cancel preview.
- **No real fal call has ever been run from the development sandbox**, only
  mocks. Anything touching fal needs checking on Aron's machine.

## Testing — the routine Aron expects on every change

1. Ground the fix in the code: read what is there before changing it.
2. Run the full suite and compare failure NAMES against the baseline, not
   just the counts:

   ```
   PYTHONPATH=_stub python3.12 test_organic_masks.py > n.log 2>&1
   grep -E "^(FAIL|ERROR):" n.log | sort > n.txt
   comm -13 tests_baseline.txt n.txt     # must print nothing
   ```

   Baseline tail is `FAILED (failures=1, errors=27, skipped=13)`. Those 28
   are sandbox limits (mostly H.264 / codec tests needing an ffmpeg build
   the sandbox lacks), not regressions. The suite takes several minutes.
3. `python3.12 -m pyflakes ai_toolbox.py | wc -l` must stay at **64**.
4. Verify in the real app, not only in unit tests. Headless:

   ```
   PYTHONPATH=_stub xvfb-run -a -s "-screen 0 1600x1000x24" python3.12 drive.py
   ```

   where the script builds `App()`, steps through the UI with `app.after`,
   prints what it sees, and takes screenshots with ImageMagick `import`.
5. Add tests for the change.
6. Summarise in plain prose: what changed, what was tested, and what was
   NOT tested.

### Things that waste time if you do not know them

- A bare `_Stub(App)` without Tk recurses in `__getattr__`. Give `App` a
  class-level default for any new attribute read via `getattr`.
- Stub classes that are not `App` subclasses need `staticmethod(...)`
  around borrowed static/class methods.
- Many tests assert on exact source text. Changing a line can break a test
  whose intent is still met; update the test to the new intent.
- Calling Tk from a worker thread segfaults under Xvfb.
- `_sam_runner_path` now creates `~/RifeApp` if missing, so the
  startup FileNotFoundError noise in the sandbox is gone.
- A `ttk.Combobox` is a `tk.Entry` subclass. Hotkey guards must use
  `_typing_in_field(w)`, not `isinstance(w, tk.Entry)`.
- The sandbox ffmpeg has no `gbrpf16le`, so 16-bit half MOV → EXR is
  untested there.
- The source uses real `·`, `×`, `—`, `→` characters; scripted
  search-and-replace must match those, not `\u` escapes.

## Most recent changes (2–5 October 2026)

- Lens Studio: Input colour setting covering everything Expansion Studio
  writes, plus "Load Movie…" for the HDR10 movie.
- Lens Studio: CANCEL RENDER while rendering; a cancelled render keeps its
  frames, writes no movie and is not handed on.
- Lens Studio: "Expansion adjustment" (Highlights slider, reads
  `BlowMask`) recalculates on mouse release from memory, and only inside
  the ROI when one is set.
- Lens Studio: frames named `Lens_Studio.NNNNN`, keeping the source's
  frame numbers.
- Expansion Studio: Shadows tab left, Highlights right; blow/crunch masks
  available with every model.
- All viewers: resolution and file bit depth shown lower-left.

## Not verified

- Everything above was tested on Linux under Xvfb. None of the recent work
  has been confirmed on macOS by the developer side.
- Real fal calls (see above).
- A real mouse drag on the Highlights slider, and a click on the CANCEL
  RENDER button itself (both were driven programmatically).
- A plain Rec.709 movie through Lens Studio's Load Movie.

## Open offers (suggested, not requested)

- Name Expansion Studio / Upscale Studio frames `Module.NNNNN` too; they
  still write bare `00001.exr`. Paint Studio, CurveLock and AreaLock keep
  the source's name.
- Rename Paint Studio's output folder (`ADW-Paint_vNN`) and its
  "RUN ADW-PAINT" button.
- Rename the EXR → MOV "Linear → Rec.709" style option names.
- ACES reading in CurveLock, AreaLock and Blur.
- Pass the mask channels through Lens Studio's output.
- Keep source highlights when Expansion Studio's input is already HDR.
- Fixed-size aspect-fit in Upscale Studio.

## 2026-12-07 — Expansion Studio: "Add as EXR layer"

- The old "Multi model output" tick is now "Add as EXR layer" (red, bold, same as every other node) in Expansion, Upscale and Detail Studio.
- Expansion Studio: on by default (`usc_multi_var`). Every ticked model is written as its own layer (tonemap / topaz / wan_inpaint); main RGB holds the model being viewed. Off = only the viewed model is written.
- Upscale and Detail Studio: renamed only, still off by default.
- Changed on main (`ai_toolbox.py`, `test_organic_masks.py`) and merged down.

## 2026-12-07 — Viewer opens on the layer a node added

- `CompareView.added()` = layers in the node's result that its source's result has not (3-channel first). On the plain node panel (Z Depth, Normals...) `refresh` sets Show to the first of them when the node is opened or when its layers change (first render, Output setting changed). After that the dropdown is the user's until the node is re-opened. `_added` remembers per node.
- Not applied to SAM 3 (opens on Masked compare) or to nodes with a studio viewer of their own (Lens, Expansion, Upscale, Detail): their RGB already shows the change.

## 2026-12-07 — SAM 3: no Play

- In the graph, SAM 3 and SAM 3 – Shot lose Play, Loop and the speed button (`_sam_no_wipe` hides `sam_play_btn`, `sam_loop_btn`, `sam_speed_btn`). The standalone SAM module on the other branches is untouched.

## 2026-12-07 — SAM 3 compare: Masked or Inverted only

- On SAM 3 and SAM 3 – Shot the vs dropdown holds only `MASKED` and the new `INVERTED` ("Inverted mask over colour": everything but the element, over the Colour). No Previous node / upstream nodes there.
- `_masked(..., invert)` does both; a preview carries its matte (`app._wipe_alpha_base`, set in `ai_toolbox.py` on main) so the inverted view works before a render too.

## 2026-12-07 — SAM 3: no AI-Removal, no Out .MOV

- In the graph `_sam_tools` hides the AI-Removal / Out .MOV row (`app._sam_removal_row`, handle added on main) and holds both variables off. The standalone module keeps them.

## 2026-12-07 — Every node keeps the incoming EXR channels (carry step)

- Problem: SAM 3 → Expansion Studio lost the mattes (the studios write their own EXR: RGB + their layers), and SAM 3's EXR could come out with black RGB.
- `carry_plan(came_in, out)` / `carry_channels(plan)` in `node_graph.py`: when a node lands (`_landed`), channels in the incoming frames that its result lacks are written back into the result (resized if the node changed the size), in a thread, logged as "kept from the stream: …". Not for Output, EXR Merge or the estimators (already additive). Frames must pair up one to one, EXR both sides.
- SAM 3 nodes take only `SAM_EXR` as their result (never the `SAM` cut-out PNGs).
- On main (`_sam_write_multichannel_exr`): the plate's RGB is read with OpenEXR, ffmpeg only as fallback (ffmpeg cannot read DWAA/DWAB → black RGB before); mattes at another size are resized to the picture instead of the picture being blacked out.

## 2026-12-07 — SAM 3: no "Add as EXR layer"

- The tick is gone (main, `ai_toolbox.py`); `sam_exr_var` stays as an unused variable for saved scripts.
- `_sam_write_multichannel_exr`: A = Object 1's matte (no longer the max of all); each further object is a channel named for the object (lower case, letters/digits/_ only, made unique).

## 2026-12-07 — Backspace deletes the selected node

- Backspace / Delete are bound app-wide (`_delete_key`), not on the strip only: opening a node moves the focus to its panel. Ignored while typing in a box (`TYPING`), from another window, and during a run.

## 2026-12-07 — AdjustMotionBlur / Retime on a Mac (MPS)

- Error was "Input type (MPSFloatType) and weight type (torch.FloatTensor)": RIFE's own code only knows CUDA or CPU, so `model.device()` left the weights on the CPU while the worker sent frames to MPS.
- `motionblur_node._worker`: on MPS the model is moved there (`place`: the nets, plus the `device` global and warp grid cache of every module under the RIFE folder), then checked on a small pair against the CPU answer (`probe`). If it fails or differs, it runs on the CPU and says so in the log. Not testable in the sandbox (no MPS, no real RIFE).

## 2026-12-07 — EXR Select node

- `exrselect_node.py`, type `exrselect` (in `ESTIMATORS`, folder `EXR_Select_vNN`, `SETUP_ROW = False`: nothing to install). Setting `settings.exrselect.layer` ("" = the first layer that is not RGB).
- `run`: every frame keeps all its channels; the chosen layer is copied into the main R, G, B (a single channel as grey, its own pixel type kept). A frame without the layer stops the run with what it does hold.
- Panel `_exrselect_panel`: the Layer dropdown lists the layers of the frames that arrive (`_upstream_path`, at the playhead's frame, via `compare_view.layers_of`); empty until the node before it is rendered.
- Use: + Branch → EXR Select → EXR Merge: the layer joins the stream under the Merge's name.

## 2026-12-07 — AdjustMotionBlur / Retime: "Add as EXR layer"

- `settings.motionblur.layer` / `settings.retime.layer`, OFF by default (these nodes exist to change the picture). On: `_write(..., layer)` leaves R, G, B as they came and adds the result as `motionblur.R/G/B` or `retime.R/G/B` (`motionblur_node.LAYER`). Retime: each new frame keeps the picture of the nearest source frame.
- Frames that pass through untouched (nothing to blur) get no layer.

## 2026-12-07 — Render on a movie Input: the few frames, not the clip

- `frame_count()` only knew a movie's length from the viewer (`_view_state`, when the Input was the thing being viewed); otherwise None → `run_window` said "the Input's length is not known" → every frame. It now asks the file (ffprobe, memo per path+mtime in `_movie_len`).
- Still whole-clip by design: SAM 3 – Shot, Retime, Wan inpaint ticked in Expansion (`WHOLE_SHOT_MODELS`), Fix Missing Frames with saved markers in Shot Mode. The log line "Render — every frame: <why>" names which.

## 2026-12-07 — Windows port + installers for both systems

- Code (shared, on main, merged down): `IS_WIN`, `venv_python()`, `RIFE_VENV_PY` (Scripts\python.exe on Windows; 12 hard-coded paths replaced), `console_python()` (python.exe beside pythonw.exe). Setup tab: RIFE installer on the console Python, CUDA torch (cu126) when `nvidia-smi` exists; SAM 3 install = argv lists (no `source venv/bin/activate`); Real-ESRGAN downloads the Windows zip and uses the .exe; ffmpeg via the conda env on Windows (`Library\bin`), `_conda_env_of` finds `Scripts\conda.exe`. RIFE pair runs are argv + cwd. `subprocess.Popen` defaults to CREATE_NO_WINDOW on Windows (the app runs on pythonw). Alt-drag pans. `tk scaling 1.0` on Windows so the Mac layout's text proportions hold; Consolas for monospace. `motionblur_node.RIFE_PY` likewise (nodes branch).
- Not ported: the ADW module shell strings on main only (not on the node branches).
- Windows packaging (`windows/`): `setup_python.ps1` (Miniforge → env studio-toolbox: Python 3.12 + ffmpeg + git, pip torch/opencv/OpenEXR/…, remembers `%USERPROFILE%\.ai_toolbox\python`), `launch.ps1` (Start-menu target: remembered Python → pythonw ai_toolbox.py, logs to `.ai_toolbox\app_errors.log`; offers the setup when none), `installer.iss` (Inno Setup, per-user, no admin, Start menu + optional desktop icon, post-install "Set up Python now"), `READ ME FIRST.txt`, `AppIcon.ico` (from AppIcon.icns).
- Mac: `build_dmg.sh` now copies every non-test .py (it listed four by name, so new nodes were missing from builds); no `open` on CI.
- `.github/workflows/build-installers.yml`: on every push to nodes_optimised (not .md): Windows job (tests, app opens, ISCC build, silent install check), macOS job (tests, app opens, build_dmg.sh, mounts the DMG and checks the files), `windows-first-run` (the real one-time setup + launcher on a clean runner, not blocking), then `release` publishes both files as the `nodes-latest` pre-release.
- Unsigned: SmartScreen ("More info → Run anyway") on Windows, Gatekeeper on Mac (Fix Permissions.command).

## 2026-12-08 — Expansion Studio, Wan inpaint: "Max (nits)"

- Problem: Wan's detail MULTIPLIES the analytic level (`_hdr_ai_merge` modulates by gen/mean), so its brighter strokes go far past the Target peak (3732 nits on a 1000-nit peak in the test plate).
- `usc_ai_max_var` (0.1–1.0, a share of the Target peak; label shows nits) on the Highlights tab. `_hdr_rolloff(scene, max_white)`: identity below 0.6 × max, tanh shoulder above, on luminance (colour ratios kept). `_usc_ai_cap` is applied in `_usc_merge_wan` (preview) and `_usc_ai_apply` (render, only when a Wan generation is in play). Default 1.0 = never past the Target peak.
- Max and Amount redraw the Wan preview from the cache (debounced 60 ms). Saved with the node (usc_ prefix).

## 2026-12-09 — Expansion Studio Softness redone

- Was: Gaussian blur of the gain map → mean-preserving, so thin bright areas near a blown core lost their gain (looked inverted: harder cut-out, darker surround).
- Now `_hdr_soften_gain(gain, soft, y, knee, boost)`: floor = per-pixel gain; glow = sqrt(2 × mean of a wide and a tight (σ/4) blur of the over-knee amount), computed at 384 px wide; edge stop = smoothstep on luminance (0.15×knee → knee) so dark silhouettes are not lifted; result = max(gain, 1 + (boost−1)·glow). After Rempel et al., LDR2HDR (SIGGRAPH 2007).
- `HDR_SOFTS`: Low 0.02, Medium 0.05, High 0.10, new Extra wide 0.20 (fraction of width).

## 2026-12-09 — Compare shows Expansion Studio previews

- `CompareView.studio_preview(n, key)`: with a model preview up in Expansion Studio (`app._usc_view_model`, `_usc_up_float`), Compare uses it as the Selected side (note: "Preview: <model> (not rendered)"), against the chosen other node. RGB only. The `_usc_models_changed` wrapper in `_watch_models` refreshes Compare (debounced) when a preview appears, changes or goes.
- Not done for Upscale / Detail / Lens previews.

## 2026-12-09 — OpenFX plugins as nodes (own host, no Natron)

- `ofx_host.py`: an OpenFX image-effect host in ctypes. Suites: property, image effect, parameter, memory, multi-thread (real threads), message, progress, time line. Offers: filter / general / generator contexts, one input (Source), 32-bit float RGBA (or RGB / Alpha), whole frame, CPU, frames at other times, params Integer/Double/Boolean/Choice/StrChoice/String/Custom/RGB/RGBA/2D/3D + Group/Page (one value each, no animation). Not offered: OpenGL/GPU, overlays, parametric params, tiles, 8/16-bit.
  - Variadic param calls (`paramGetValue(param, ...)`) cannot be declared in ctypes: `variadic()` declares fixed arguments placed where each ABI puts the variable ones (`ABI` = regs / slots (Win64) / stack (Apple Silicon)). `tools/ofx_test/testgain.c` fails its render if any set/get comes back wrong; CI builds and runs it on Windows and macOS (`test_ofx.py`).
  - Always run as a program (`describe <bundle>` → `OFXJSON {...}`; `render job.json` → `P k n` / `L text` / `E error` / `D`), never loaded into the app: a plugin crash cannot take the app down. `OFX_HOST_DEBUG=1` logs unknown properties a plugin asked for.
- `ofx_node.py`: install (copy to `~/.ai_toolbox/ofx/`, in place for the system OFX folder; quarantine flag removed on macOS), `plugins.json` list, remove, and the estimator contract (`run`) → node type `ofx` (`ESTIMATORS`). Settings: `settings.ofx = {bundle, id, label, values{name: [..]}, layer}`.
- `node_graph.py`: + Node → OpenFX sub-menu (`_menu_ofx`), `_ofx_panel` (controls generated from the plugin's parameters), `ofx_install_dialog`, `setup_ofx_card` (Setup → OpenFX plugins).
- Tested with the OpenFX SDK examples built on Linux (Basic, Invert, ChoiceParams, Generator, Retimer, Tester — both the plain-C and the Support-library ones). No commercial plugin has been tried.
