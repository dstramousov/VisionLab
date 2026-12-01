# Versions

## v0.0.0 -> v0.0.1

Initial control and observation panel.

## v0.0.1 -> v0.0.2

- Compact workspace and live generation with collapsed reasoning.
- Persisted generation settings and frame comparison mode.
- Adapt archive and approval utilities; add local run helper.

## v0.0.2 -> v0.0.3

- Camera mirror and vertical flip controls.
- Experimental text-guided localization and snapshot bounding boxes.

## v0.0.3 -> v0.0.4

- Experimental CSRT live tracking with bounded frame replay and automatic reacquisition.
- Separate raw inference frames and annotated live stream; tracking transitions in SQLite.
- Replace opencv-python-headless with opencv-contrib-python-headless (uninstall the former first).
- Tracking and automatic scene analysis are mutually exclusive. Tracker drift and capture slowdown are possible.
- Add ./stop, ./restart and ./status for project-owned backend processes; restart runs in foreground.

## v0.0.4 -> v0.0.5

- Refine frozen bounding boxes with a padded enlarged crop and coordinate remapping.
- Optional periodic Qwen verification against the synchronized CSRT rectangle (IoU threshold 0.2; disabled by default).
- Draw bounded center trajectory; clear it on target changes and loss.
- Attention settings are session-only. Single-target tracking remains in place.

## v0.0.5 -> v0.0.6

- Unified dialogue with validated model-selected visual commands and bounded session context.
- Collapsible engineering controls and direct stop button.
- README is now author-maintained; future patches must not modify it.
- One target only; no autonomous notifications or persistent dialogue context.

## v0.0.6 -> v0.0.7

- Request non-thinking JSON output for dialogue routing; keep regular visual answers unchanged.
- Report completion limits explicitly; reject incomplete or invalid commands.

## v0.0.7 -> v0.0.8

- Register nine local models; enable the four llama.cpp variants only.
- Switch models by stopping the current model and selecting another without restarting backend.
- Load a local JPEG/PNG for still-image experiments without a camera.
- Bypass the command router for explicit scene questions; retain validated model routing for other prompts.
- Fix port preflight reuse-address behavior; use a cancellable asynchronous video stream.
- Display generation speed when provided by llama.cpp; log model identity in inference settings.
- SmolVLM2 grounding, video sequences and other inference engines are not enabled yet.

## v0.0.8 -> v0.0.9

- Route SmolVLM2 prompts directly to image inference, without JSON command routing or dialogue history.
- Show the selected photo filename after successful upload; use Russian file picker label.
- Qwen retains validated command routing. SmolVLM2 does not execute control commands.

## v0.0.9 -> v0.0.10

- Expand observations or dialogue using mutually exclusive panels; keep the latest exchange and composer visible in observation mode.
- Preserve panel preference locally, show unread completed observations, and retain session history when switching.
- Repair the v0.0.9 transition heading and validate release metadata before approval.

## v0.0.10 -> v0.0.11

- Use explicit grid rows for the right-panel accordion and highlight the expanded header.
- Version frontend asset URLs to avoid mixing cached CSS or JavaScript with new HTML.
- Verify actual panel geometry and asset loading over HTTP at desktop and narrow viewport sizes.

## v0.0.11 -> v0.0.12

- Display dialogue as separate user and model bubbles with independent clipboard actions and preserve answer telemetry.
- Collapse settings into a mutually exclusive browser-local accordion; keep Apply settings available.
- Retain existing inference, analysis, and tracking behavior.

## v0.0.12 -> v0.0.13

- Resume dialogue auto-scroll on prompt submission while preserving manual reading position during streaming.
- Make settings sections independently expandable and persist their open states in the browser.
- Leave the right-panel layout and inference behavior unchanged.

## v0.0.13 -> v0.0.14

- Add dialogue copy, jump to latest, and server-side session context reset.
- Persist generation profiles by model and guard against repeated output.
- Send direct image prompts to SmolVLM2 and add experimental isolated native adapters for Moondream and Florence-2.

## v0.0.14 -> v0.0.15

- Use the Moonfile INT8 container for the pinned Moondream 0.5B CPU client; reject the legacy ONNX container before caching.

## v0.0.15 -> v0.0.16

- Narrow the active registry to Qwen, SmolVLM2 500M and YOLOE; migrate retired model selections.
- Remove Moondream and Florence runtime adapters; install only YOLOE dependencies in the existing isolated environment.
- Add explicit multi-object detection with English classes, confidence threshold, counts, snapshot boxes and observation events.
- Keep one active inference engine; preserve the existing camera and CSRT workflow.

## v0.0.16 -> v0.0.17

- Separate photo and video workspaces; persist mode and resizable column widths.
- Restore SmolVLM2 2.2B and run YOLOE independently on port 8085 with periodic snapshot detection.
- Draw clean-frame detection overlays in the browser with dynamically assigned class colors and hover metadata.

## v0.0.17 -> v0.0.18

- Keep photo and camera controls in the left source section; preserve workspace modes and detection/attention actions.
- Show source, autoanalysis, language model and YOLOE status in collapsible section headers.
- Preserve existing model registry, inference, API, and settings behavior.

## v0.0.18 -> v0.0.19

- Bypass routing for common image descriptions; recover recognized visual questions from invalid or incomplete router output using the original image question only.
- Keep strict command validation and reject failed control requests.
- Restore YOLOE in the detector section title and document the dialogue fallback.

## v0.0.19 -> v0.0.20

- Unify photo and MP4 file sources under one workspace tab; keep Live Cam separate.
- Add local frame-based video playback, pause, stop, seeking, frame steps and playback rate.
- Reuse the existing inference and tracking paths; invalidate stale results on media discontinuities and pause automatic sampling while playback is paused.
- Preserve independent detector/model lifecycles, clean snapshot overlays and existing settings; add file API and regression tests.

## v0.0.20 -> v0.0.21

- Keep continuous video and asynchronous YOLOE separate; track multiple boxes with OpenCV sparse optical flow and class-aware IoU matching.
- Deliver clean JPEG and matching track coordinates atomically; preserve SVG overlays, class colors and photo snapshot mode.
- Add session-local track IDs, expiry and source reset guards; expose detector and tracker rates. Lower minimum detection interval to 0.1 seconds.
- Preserve models, existing single-object CSRT and playback controls.

## v0.0.21 -> v0.0.22

- Move existing telemetry to the right side of the header; highlight numeric values in orange and remove the footer.
- Add an independent backend heartbeat with a bounded timeout and green/red status indicator.
- Remove the help button and its dialog; keep all vision and playback functionality unchanged.

## v0.0.22 -> v0.0.23

- Replace the raw camera preview with bounded latest-JPEG requests, source epoch checks and automatic retries; report missing fresh frames.
- Keep the MJPEG endpoint for diagnostics and preserve file playback and detector overlays.

## v0.0.23 -> v0.0.24

- Move operational switches to the workspace header and diagnostics to the sidebar.
- Add independent OpenCV motion sensing and motion transition events for temporal sources.
- Preserve clean source frames and render motion regions in a separate overlay.

## v0.0.24 -> v0.0.25

- Set default desktop column proportions to 21 / 57 / 22; retain custom splitter widths.
- Rename the observation panel to Events and indicate language-model readiness in the dialogue title.
- Preserve source switching, camera settings and inference behavior.

## v0.0.25 -> v0.0.26

- Color event sources, follow the newest entry and replace LIVE with an unread indicator.
- Add non-destructive session journal clearing, copying and paginated SQLite archive browsing.
- Optional local motion start, peak and end JPEG evidence with source-clock duration and separate region overlays.
- Default motion evidence recording to off; preserve existing settings and models.

## v0.0.26 -> v0.0.27

- Organize scene analysis, tracking, storage and diagnostics by subsystem; keep existing controls and APIs available.
- Read model instructions from config/prompts/qwen.txt and smolvlm.txt; preserve legacy instructions locally and retain generation parameters.
- Keep the legacy periodic Analyze switch until the event dispatcher replaces it; remove redundant combined stop control.

## v0.0.27 -> v0.0.28

- Introduce typed visual event delivery; keep raw automatic detector samples out of the journal.
- Confirm per-class counts with three consecutive samples for baseline/increase and five for decrease; reset on source discontinuity. Manual snapshots remain unchanged.
- Move diagnostics to a header Debug dialog. No autonomous model actions yet.

## v0.0.28 -> v0.0.29

- Default to non-thinking Qwen scene requests; expose an optional model-specific Thinking switch. Router and grounding remain non-thinking.
- Use 512/128/256 token defaults for Qwen/SmolVLM 500M/2.2B; migrate matching legacy defaults without replacing customized profiles.
- Bypass the router for common direct scene descriptions in Russian and English. No new engines or event rules.

## v0.0.29 -> v0.0.30

- Add opt-in Motion → YOLOE event scheduling with bounded coalescing, manual priority and source-clock grace period.
- Preserve confirmed counts during idle windows; disarm on source discontinuities and explicit stops. Keep models loaded and manual controls available.
- Add dispatcher controls and status; default new detector intervals to 0.2 seconds. Update README and three-step roadmap.

## v0.0.30 -> v0.0.31

- Show Auto session and cycle detector counters, latest accepted counts, frame age and last confirmed counts independently of the live overlay.
- Summarize each finished or interrupted motion-triggered window in the event journal and SQLite, including zero results, count ranges, failures and discarded jobs.
- Keep confirmation thresholds, model behavior and manual scheduling unchanged; update the three-step roadmap.

## v0.0.31 -> v0.0.32

- Add opt-in Qwen Sensor Fusion with timestamped detector, motion and tracking evidence frozen at request submission. Distinguish missing, nearby and historical evidence; omit stale boxes.
- Show the last request evidence in Debug. No new detector calls or automatic model loading.
- Update README and three-step roadmap.

## v0.0.32 -> v0.0.33

- Add bounded short-term spatial object hypotheses from accepted YOLOE measurements; distinguish missing, stale and lost without claiming physical departure.
- Include scene memory in opt-in Sensor Fusion and expose it in Debug. Preserve hypotheses during Auto idle; reset on detector/source invalidation.
- Add isolated same-frame YOLOE/Qwen comparison with explicit user action and no chat history; keep live capture and detector scheduling independent.
- Update README and three-step roadmap.

## v0.0.33 -> v0.0.34

- Separate structured scene reports from dialogue; compute independent Qwen/YOLOE count discrepancies in Python.
- Add opt-in event-driven Qwen requests, coalescing, expiration and cooldown; retain validated reports as historical observations.
- Move comparison to Debug and periodic analysis settings to the dispatcher; remove duplicate snapshot and prompt-path controls.

## v0.0.34 -> v0.0.35

- Rebuild Debug as a five-tab diagnostic workspace with tables, JSON, copy, freeze and export.
- Move dispatcher telemetry and periodic analysis controls out of the main workspace.
- Expose non-blocking CPU telemetry, current tracking hypotheses and timestamp-checked last frames.
- Preserve perception algorithms, event rules and model settings.

## v0.0.35 -> v0.0.36

- Startup Profiles: запуск и остановка подсистем одной кнопкой.
- Локальные пользовательские профили и добровольный автозапуск backend.

## v0.0.36 -> v0.0.37

- Стабильная однострочная шапка: профиль, Start/Stop, телеметрия и Debug не смещаются при изменении состояния.

## v0.0.37 -> v0.0.38

- Natural-language directed search using isolated YOLOE candidates and validated Qwen selection.
- Follow a fresh selected box; report loss without automatic substitution.
- Expose directed focus diagnostics and preserve existing manual controls.
- Bound displayed diagnostic precision without changing JSON.

## v0.0.38 -> v0.0.39

- Fix live focus display and decouple CSRT from frame capture.
- Preserve explicit find-and-follow intent and prioritize the selected focus overlay.
- Preserve manual journal scroll position while accepting new events.

## v0.0.39 -> v0.0.40

- Prioritize queued directed searches over background YOLOE sampling.
- Support explicit ALL, INCLUDE, EXCLUDE and NONE attention modes; retain background observations.
- Keep exclusion conservative and expose mode and pending job in Debug.
- Accept harmless clear messages without executing generated prose.

## v0.0.40 -> v0.0.41

- Discover V4L2 capture devices with friendly names, persistent aliases and discrete modes.
- Select MJPEG or YUYV automatically; expose negotiated camera settings in Debug.
- Keep the existing stop/select/start workflow; retain source identifiers in new camera events and evidence.
- Recover an empty clarification response without relaxing the command contract.


## v0.0.41 -> v0.0.42

- Unified command input with local multilingual detector class commands and existing model routing.
- Apply detector configuration while sampling; invalidate obsolete results and separate rule cycles.
- Read-only class display, warm command panel and effective configuration diagnostics.

## v0.0.42 -> v0.0.43

- Unified LLM transport and bounded FIFO for user requests; user tasks precede new automatic language analysis.
- Resident Qwen command profile, with YOLOE ready and no automatic inference enabled.
- Frame-independent routing and text dialogue; validated open-vocabulary class updates.
- Reject malformed, conflicting and known unsafe negation responses; preserve explicit local controls.
- Add LLM role/queue diagnostics; preserve existing interface and startup preferences.

## v0.0.43 -> v0.0.44

- Add explicit Motion/OpenCV controls and exclusive motion observation; keep Qwen and YOLOE loaded.
- Expose actual subsystem state and capability descriptions to the semantic router.
- Separate camera, tracking, detector, periodic analysis and motion-triggered rule controls; reuse backend operations from the UI.
- Clarify ambiguous bare toggles and guard explicit Motion requests against cross-engine misrouting. Log proposed and selected actions.
- Preserve the author-maintained README and the existing UI layout.

## v0.0.44 -> v0.0.45

- Compact language model settings with an explicit OFF / loading / IDLE / BUSY indicator and collapsed advanced controls.
- Group YOLOE overlay options under Visualization; label the existing stop-and-clear action explicitly, including its dispatcher side effect.
- Preserve all engine controls, settings semantics, workspace layout and author-maintained README.

## v0.0.45 -> v0.0.46

- Move the existing periodic analysis switch from Debug to the video toolbar as Qwen Auto; retain its settings in Debug.
- Distinguish Tracking and Dispatcher from Qwen Auto; show backend-derived mode and activity indicators, including idle, busy, detector errors and unavailable status.
- Preserve manual controls, engine behavior, upper toolbar and author-maintained README.

## v0.0.46 -> v0.0.47

- Refine dialogue and event feed: safe basic Markdown, short timestamps with full timestamps in tooltips, source filters, follow control and optional resizable two-pane view.
- Hide completed periodic reports that explicitly report no changes; retain raw saved observations in the archive and expose a session counter in Debug. No inference scheduling changes.
- Preserve upper toolbar and author-maintained README.

## v0.0.47 -> v0.0.48

- Use the existing optional frame-difference gate before periodic inference; default to enabled at 1% for new settings, preserve saved preferences.
- Request validated structured Qwen Auto reports with an explicit changed flag and initial baseline; archive raw reports, publish descriptions only for changed reports, expose invalid reports.
- Add process-lifetime scheduling and filtering counters in Debug. Preserve direct queries, existing model instance, author-maintained README and upper toolbar.

## v0.0.48 -> v0.0.49

- Verify backend and owned model workers have exited and port 8090 is bindable before reporting a successful stop or restarting.
- Mark newly launched processes with checkout ownership; retain narrow legacy recognition and bounded graceful shutdown with owned-process-only escalation. Never terminate an unrelated port owner.
- Share the port availability check between run, stop and status; preserve the author-maintained README and UI.

## v0.0.49 -> v0.0.50

- Record the backend PID, start time, UID and checkout before exec; serialize launch and stop, and verify process identity before signaling.
- Recover owned processes independently of cwd visibility; report UNKNOWN instead of OFF for unverified occupied ports.
- Add real cross-process Uvicorn lifecycle and stale PID regression tests. Preserve README and UI layout.

## v0.0.50 -> v0.0.51

- Independent one-shot open-vocabulary search with frozen detector boxes and temporary classes.
- Route generic search separately from continuous detection and directed focus; use configured confidence.
- Read-only Qwen fallback when snapshot detection is empty; never fabricate bounding boxes.
- Search view and diagnostics; no timed tasks or changes to resident model lifecycle.
