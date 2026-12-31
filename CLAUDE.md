# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Project goals, architecture and commands are in `README.md`. Status, open issues, decisions and physics validation principles are in `md/PROJECT_PROGRESS.md`. This file only holds rules those do not state.

## Working rules
- If anything is uncertain, ask first and change files only after the user confirms.
- Write or update records and docs only when the user explicitly asks (「更新」, 「記錄」). Requests to list or explain (「列出」, 「顯示」, 「說給我聽」) get a text reply with no file changes.
- Keep project docs to `README.md` (goals and architecture) and `md/PROJECT_PROGRESS.md` (everything else). Do not create new md files for progress, issues or decisions.
- Before changing detection, trajectory filtering or contact-frame logic, read the physics validation principles in the appendix of `md/PROJECT_PROGRESS.md`.

## Coding standards

- KISS, YAGNI, DRY, SOLID; Google Python style; pylint with `.pylintrc`.
- Forbidden: magic numbers, hardcoded values, silently ignored exceptions, `from x import *`, commented-out dead code, flag parameters.
- All configuration lives in `config/constants.py`.
- 當需要有測試檔時先寫測試功能確定能成功測試並不產生幻覺的時候再開始寫成正式程式，而測試程式不因後續程式而變動，除非有明確修改。
## Must not get wrong

Breaking these raises no error; results are just silently wrong.

- `Bat-buttom` is a typo baked into the training labels. Do not fix it.
- Only 240fps captures (`constants.VIDEO_FPS`) are in scope; `main.py` rejects other rates. Phone clips drop frames, so Exit Velocity takes each frame's timestamp: never derive elapsed time from `frame_index / fps`.
- Ball physics lives only in `physics/pipeline.py::compute_ball_physics()`. Change it there, never as a copy in a caller.

## Changes that must travel together

- `CloudBallTracker` stages: `diagnostics/cloud_tracker.py` (`--stages`) calls its private functions and repeats the sequence itself.
- Bat trajectory preprocessing: `main.py` and the diagnostics scripts each carry their own copy.
- Model upgrade: `MODEL_PATH` (or an inline model path) is repeated across `main.py`, `tools/`, `diagnostics/` and root scripts.

## Before reporting work as done

- Run `py -3.12 -m pytest` and `py -3.12 -m pylint` on the changed files; report any failure and whether the change caused it.
- For tracking or physics changes, also run a real video and report the result. Unit tests use synthetic data only. If it was not run, say so.

## Where the data is

Model weights are in `Training/` and test videos in `Test_vod/`. Neither is in git, so do not delete or overwrite them.

## Pitfall

`constants.apply_fps_scaling(fps)` rewrites module globals at runtime. Read scaled values as `constants.X` at call time: `from config.constants import X` or using one as a default argument keeps the unscaled value. A new fps-dependent constant must also be registered in `_FRAME_COUNT_BASES` or `_PIXEL_RATE_BASES`, or it is never scaled.
