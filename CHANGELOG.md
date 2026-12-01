# CHANGELOG

## 0.0.1
- Local web control and observation panel.
- Independent camera, model and interval analysis controls.
- Latest submitted frame, frame questions, SQLite observation storage.

## 0.0.2
- Compact desktop layout, streaming text and collapsed reasoning.
- Generation settings, elapsed timer and persisted local configuration.
- Automatic two-frame comparison and optional grayscale change threshold.
- Adapted a and appr; added run helper with quiet access logging.

## 0.0.3
- Persisted horizontal and vertical camera transforms.
- Experimental text-guided object localization on a captured frame.
- Validated bounding boxes and snapshot/live view switch.

## v0.0.4

- Experimental CSRT live tracking with bounded frame replay and automatic reacquisition.
- Separate raw inference frames and annotated live stream; tracking transitions in SQLite.
- Replace opencv-python-headless with opencv-contrib-python-headless (uninstall the former first).
- Tracking and automatic scene analysis are mutually exclusive. Tracker drift and capture slowdown are possible.
- Add ./stop, ./restart and ./status for project-owned backend processes; restart runs in foreground.

## v0.0.5

- Refine frozen bounding boxes with a padded enlarged crop and coordinate remapping.
- Optional periodic Qwen verification against the synchronized CSRT rectangle (IoU threshold 0.2; disabled by default).
- Draw bounded center trajectory; clear it on target changes and loss.
- Attention settings are session-only. Single-target tracking remains in place.

## v0.0.6

- Unified dialogue with validated model-selected visual commands and bounded session context.
- Collapsible engineering controls and direct stop button.
- README is now author-maintained; future patches must not modify it.
- One target only; no autonomous notifications or persistent dialogue context.

## v0.0.7

- Request non-thinking JSON output for dialogue routing; log incomplete completion diagnostics.

## 0.0.8

- Local model catalog and camera-free image analysis.
- Direct scene-question routing, socket reuse and cancellable video stream.
- Experimental performance telemetry and per-model capabilities.

## v0.0.9

- Route SmolVLM2 prompts directly to image inference, without JSON command routing or dialogue history.
- Show the selected photo filename after successful upload; use Russian file picker label.
- Qwen retains validated command routing. SmolVLM2 does not execute control commands.

## v0.0.10

- Expand observations or dialogue using mutually exclusive panels; keep the latest exchange and composer visible in observation mode.
- Preserve panel preference locally, show unread completed observations, and retain session history when switching.
- Repair the v0.0.9 transition heading and validate release metadata before approval.

## v0.0.11

- Use explicit grid rows for the right-panel accordion and highlight the expanded header.
- Version frontend asset URLs to avoid mixing cached CSS or JavaScript with new HTML.
- Verify actual panel geometry and asset loading over HTTP at desktop and narrow viewport sizes.

## v0.0.12

- Display dialogue as separate user and model bubbles with independent clipboard actions and preserve answer telemetry.
- Collapse settings into a mutually exclusive browser-local accordion; keep Apply settings available.
- Retain existing inference, analysis, and tracking behavior.

## v0.0.13

- Resume dialogue auto-scroll on prompt submission while preserving manual reading position during streaming.
- Make settings sections independently expandable and persist their open states in the browser.
- Leave the right-panel layout and inference behavior unchanged.

## v0.0.14

- Add dialogue copy, jump to latest, and server-side session context reset.
- Persist generation profiles by model and guard against repeated output.
- Send direct image prompts to SmolVLM2 and add experimental isolated native adapters for Moondream and Florence-2.

## v0.0.15

- Use the Moonfile INT8 container for the pinned Moondream 0.5B CPU client; reject the legacy ONNX container before caching.

## v0.0.16

- Narrow the active registry to Qwen, SmolVLM2 500M and YOLOE; migrate retired model selections.
- Remove Moondream and Florence runtime adapters; install only YOLOE dependencies in the existing isolated environment.
- Add explicit multi-object detection with English classes, confidence threshold, counts, snapshot boxes and observation events.
- Keep one active inference engine; preserve the existing camera and CSRT workflow.

## 0.0.17
- Separate photo and video workspaces, with resizable columns and browser-local preferences.
- Restore SmolVLM2 2.2B; independent YOLOE lifecycle, scheduling and metrics on port 8085.
- Clean detection snapshots with browser overlays, class colors, hover metadata and optional labels.

## 0.0.18

- Keep photo and camera controls in the left source section; preserve workspace modes and detection/attention actions.
- Show source, autoanalysis, language model and YOLOE status in collapsible section headers.
- Preserve existing model registry, inference, API, and settings behavior.

## 0.0.19

- Bypass routing for common image descriptions; recover recognized visual questions from invalid or incomplete router output using the original image question only.
- Keep strict command validation and reject failed control requests.
- Restore YOLOE in the detector section title and document the dialogue fallback.

## v0.0.20

- Photo / Video and Live Cam source tabs; MP4 up to 256 MiB via the existing file picker.
- Silent frame-based playback controls and shared current-frame API for detector, language model and tracking.
- Detector snapshots identify their source video frame; seeking clears stale results. No automatic requests on paused video.
- Video timing uses nominal FPS; overlay view shows exact sampled detector frames, not interpolated live boxes.

## 0.0.21

- Keep continuous video and asynchronous YOLOE separate; track multiple boxes with OpenCV sparse optical flow and class-aware IoU matching.
- Deliver clean JPEG and matching track coordinates atomically; preserve SVG overlays, class colors and photo snapshot mode.
- Add session-local track IDs, expiry and source reset guards; expose detector and tracker rates. Lower minimum detection interval to 0.1 seconds.
- Preserve models, existing single-object CSRT and playback controls.

## 0.0.22

- Move existing telemetry to the right side of the header; highlight numeric values in orange and remove the footer.
- Add an independent backend heartbeat with a bounded timeout and green/red status indicator.
- Remove the help button and its dialog; keep all vision and playback functionality unchanged.

## 0.0.23

- Replace the raw camera preview with bounded latest-JPEG requests, source epoch checks and automatic retries; report missing fresh frames.
- Keep the MJPEG endpoint for diagnostics and preserve file playback and detector overlays.

## 0.0.24
- Shared Motion, YOLOE, Track and Analyze controls; relocate existing diagnostic controls.
- CPU motion sensing with noise filtering, local regions and start/end events.
- Preserve photos, models and existing playback controls.

## 0.0.25

- Set default desktop column proportions to 21 / 57 / 22; retain custom splitter widths.
- Rename the observation panel to Events and indicate language-model readiness in the dialogue title.
- Preserve source switching, camera settings and inference behavior.

## 0.0.26

- Color event sources, follow the newest entry and replace LIVE with an unread indicator.
- Add non-destructive session journal clearing, copying and paginated SQLite archive browsing.
- Optional local motion start, peak and end JPEG evidence with source-clock duration and separate region overlays.
- Default motion evidence recording to off; preserve existing settings and models.

## 0.0.27

- Organize scene analysis, tracking, storage and diagnostics by subsystem; keep existing controls and APIs available.
- Read model instructions from config/prompts/qwen.txt and smolvlm.txt; preserve legacy instructions locally and retain generation parameters.
- Keep the legacy periodic Analyze switch until the event dispatcher replaces it; remove redundant combined stop control.

## v0.0.28

- Introduce typed visual event delivery; keep raw automatic detector samples out of the journal.
- Confirm per-class counts with three consecutive samples for baseline/increase and five for decrease; reset on source discontinuity. Manual snapshots remain unchanged.
- Move diagnostics to a header Debug dialog. No autonomous model actions yet.

## 0.0.29

- Default to non-thinking Qwen scene requests; expose an optional model-specific Thinking switch. Router and grounding remain non-thinking.
- Use 512/128/256 token defaults for Qwen/SmolVLM 500M/2.2B; migrate matching legacy defaults without replacing customized profiles.
- Bypass the router for common direct scene descriptions in Russian and English. No new engines or event rules.

## 0.0.30

- Add opt-in Motion → YOLOE event scheduling with bounded coalescing, manual priority and source-clock grace period.
- Preserve confirmed counts during idle windows; disarm on source discontinuities and explicit stops. Keep models loaded and manual controls available.
- Add dispatcher controls and status; default new detector intervals to 0.2 seconds. Update README and three-step roadmap.

## 0.0.31

- Show Auto session and cycle detector counters, latest accepted counts, frame age and last confirmed counts independently of the live overlay.
- Summarize each finished or interrupted motion-triggered window in the event journal and SQLite, including zero results, count ranges, failures and discarded jobs.
- Keep confirmation thresholds, model behavior and manual scheduling unchanged; update the three-step roadmap.

## 0.0.32

- Add opt-in Qwen Sensor Fusion with timestamped detector, motion and tracking evidence frozen at request submission. Distinguish missing, nearby and historical evidence; omit stale boxes.
- Show the last request evidence in Debug. No new detector calls or automatic model loading.
- Update README and three-step roadmap.

## v0.0.33

- Short-term scene memory and timestamped spatial hypotheses; no biometric identity or persistent object database.
- Controlled same-JPEG Qwen/YOLOE comparison and Debug inspection.
- Preserve existing detection, tracking and event rules.

## 0.0.34
- Strict independent visual count reports, dedicated prompt files and deterministic discrepancy calculation.
- Optional automatic Qwen analysis of the same detector frame on confirmed count baseline/change, bounded to one pending job with cooldown.
- Store accepted scene reports separately from spatial object hypotheses; retain automatic reports in the event archive.
- Move comparison to Debug, move periodic Analyze settings to dispatcher and remove the redundant snapshot control and prompt path from the model panel.

## 0.0.35

- Rebuild Debug as a five-tab diagnostic workspace with tables, JSON, copy, freeze and export.
- Move dispatcher telemetry and periodic analysis controls out of the main workspace.
- Expose non-blocking CPU telemetry, current tracking hypotheses and timestamp-checked last frames.
- Preserve perception algorithms, event rules and model settings.

## 0.0.36

- Added backend-owned camera startup profiles, cancellable launch and stop, and explicit startup policy.
- Added three built-in profiles and locally saved user configurations; manual controls remain available.

## 0.0.37

- Fix the header to one row with reserved profile controls and metric slots.
- Hide secondary telemetry according to available width; full values remain in Debug.

## v0.0.38

- Natural-language directed search using isolated YOLOE candidates and validated Qwen selection.
- Follow a fresh selected box; report loss without automatic substitution.
- Expose directed focus diagnostics and preserve existing manual controls.
- Bound displayed diagnostic precision without changing JSON.

## v0.0.39
- Keep live preview running during directed search and isolate the focus overlay from background detection.
- Run single-object CSRT in a bounded latest-frame worker with a 10 Hz update ceiling.
- Preserve explicit find-and-follow commands and expose focus timing in Debug.
- Pause journal auto-follow when reading older events; resume at the bottom.

## v0.0.40

- Prioritize queued directed searches over background YOLOE sampling.
- Support explicit ALL, INCLUDE, EXCLUDE and NONE attention modes; retain background observations.
- Keep exclusion conservative and expose mode and pending job in Debug.
- Accept harmless clear messages without executing generated prose.

## v0.0.41

- Discover V4L2 capture devices with friendly names, persistent aliases and discrete modes.
- Select MJPEG or YUYV automatically; expose negotiated camera settings in Debug.
- Keep the existing stop/select/start workflow; retain source identifiers in new camera events and evidence.
- Recover an empty clarification response without relaxing the command contract.


## v0.0.42

- Unified command input with local multilingual detector class commands and existing model routing.
- Apply detector configuration while sampling; invalidate obsolete results and separate rule cycles.
- Read-only class display, warm command panel and effective configuration diagnostics.

## v0.0.43
- Reuse one resident llama-server for all text and visual requests via LLMManager.
- Add the command-mode launch profile and user request queue (16 pending).
- Route unknown object names and compound detector commands through Qwen; validate class changes before applying them atomically.
- Separate text conversation from visual questions; fail closed on invalid JSON, stale jobs and known negation errors.
- Expose language task role and queue length in /api/status; retain previous startup preferences and UI.

## v0.0.44

- Add explicit Motion/OpenCV controls and exclusive motion observation; keep Qwen and YOLOE loaded.
- Expose actual subsystem state and capability descriptions to the semantic router.
- Separate camera, tracking, detector, periodic analysis and motion-triggered rule controls; reuse backend operations from the UI.
- Clarify ambiguous bare toggles and guard explicit Motion requests against cross-engine misrouting. Log proposed and selected actions.
- Preserve the author-maintained README and the existing UI layout.

## v0.0.45

- Compact language model settings with an explicit OFF / loading / IDLE / BUSY indicator and collapsed advanced controls.
- Group YOLOE overlay options under Visualization; label the existing stop-and-clear action explicitly, including its dispatcher side effect.
- Preserve all engine controls, settings semantics, workspace layout and author-maintained README.

## v0.0.46

- Move the existing periodic analysis switch from Debug to the video toolbar as Qwen Auto; retain its settings in Debug.
- Distinguish Tracking and Dispatcher from Qwen Auto; show backend-derived mode and activity indicators, including idle, busy, detector errors and unavailable status.
- Preserve manual controls, engine behavior, upper toolbar and author-maintained README.

## v0.0.47

- Refine dialogue and event feed: safe basic Markdown, short timestamps with full timestamps in tooltips, source filters, follow control and optional resizable two-pane view.
- Hide completed periodic reports that explicitly report no changes; retain raw saved observations in the archive and expose a session counter in Debug. No inference scheduling changes.
- Preserve upper toolbar and author-maintained README.

## v0.0.48

- Use the existing optional frame-difference gate before periodic inference; default to enabled at 1% for new settings, preserve saved preferences.
- Request validated structured Qwen Auto reports with an explicit changed flag and initial baseline; archive raw reports, publish descriptions only for changed reports, expose invalid reports.
- Add process-lifetime scheduling and filtering counters in Debug. Preserve direct queries, existing model instance, author-maintained README and upper toolbar.

## v0.0.49

- Verify backend and owned model workers have exited and port 8090 is bindable before reporting a successful stop or restarting.
- Mark newly launched processes with checkout ownership; retain narrow legacy recognition and bounded graceful shutdown with owned-process-only escalation. Never terminate an unrelated port owner.
- Share the port availability check between run, stop and status; preserve the author-maintained README and UI.

## v0.0.50

- Record the backend PID, start time, UID and checkout before exec; serialize launch and stop, and verify process identity before signaling.
- Recover owned processes independently of cwd visibility; report UNKNOWN instead of OFF for unverified occupied ports.
- Add real cross-process Uvicorn lifecycle and stale PID regression tests. Preserve README and UI layout.

## v0.0.51

- Independent one-shot open-vocabulary search with frozen detector boxes and temporary classes.
- Route generic search separately from continuous detection and directed focus; use configured confidence.
- Read-only Qwen fallback when snapshot detection is empty; never fabricate bounding boxes.
- Search view and diagnostics; no timed tasks or changes to resident model lifecycle.
