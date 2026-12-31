import base64
import json
import os
import re
import sys
from dataclasses import asdict, dataclass

import anthropic
import cv2
import numpy as np
from dotenv import load_dotenv

# pylint: disable=import-error
from detector.yolo_tracker import load_model, run_inference
# pylint: enable=import-error

MODEL_PATH = "Training/best_v7.pt"
OUTPUT_DIR = "review_output"

CONFIDENCE_AUTO_ACCEPT      = 0.70
CONFIDENCE_REVIEW_THRESHOLD = 0.65
FRAME_SAMPLE_INTERVAL       = 3
UNCERTAIN_THRESHOLD         = 0.75
REVIEW_CLASSES = frozenset({"Ball", "Bat", "Bat-top", "Bat-buttom"})
AUTO_ACCEPT_CLASSES         = frozenset({"Home-plate"})
_ALL_TARGET_CLASSES         = REVIEW_CLASSES | AUTO_ACCEPT_CLASSES

BBOX_PADDING_RATIO = 0.5
JPEG_QUALITY       = 90

CLAUDE_MODEL = "claude-sonnet-4-6"
MAX_TOKENS   = 256

SYSTEM_PROMPT = """\
You are an expert sports video analysis assistant reviewing YOLO object
detection results for a baseball batting practice tracking system.

Scene context:
- Side-view or slightly overhead video of a batter hitting a baseball
  off a batting tee inside a batting cage
- Background typically contains nets, fences, walls, and cage poles

Target object definitions:
- Ball      : white baseball, round, 25-60 px diameter in frame,
              near the tee or in flight
- Bat       : baseball bat, dark elongated cylindrical object,
              held or swung by the batter
- Bat-top   : the barrel (thick) end of the bat
- Bat-buttom: the grip/handle (thin) end of the bat

Common false positives:
- Ball  -> round light fixtures, circular floor/wall markers,
           white blur spots (bokeh), round holes in netting
- Bat   -> vertical cage poles, fence rails, batter's forearm,
           dark shadows on floor or wall

Your task:
Determine whether the detection marked by the RED RECTANGLE in the image
is a genuine object or a false positive.
Respond ONLY with a single valid JSON object. No extra text.\
"""

USER_PROMPT_TEMPLATE = """\
Video : {video_name}
Frame : {frame_index:05d}
YOLO detected : {class_name}  (confidence {confidence:.2f})

The RED RECTANGLE marks the detected region in the image.
Is this detection correct?

Respond with ONLY this JSON (no markdown, no explanation outside JSON):
{{
  "is_correct"         : true | false,
  "confirmed_class"    : "Ball" | "Bat" | "Bat-top" | "Bat-buttom" | "none",
  "review_confidence"  : 0.0 to 1.0,
  "false_positive_type": "background_light" | "pole_or_fence" | "shadow" |
                         "body_part" | "other_round_object" | "other" | null,
  "reason"             : "max 20 words in English"
}}\
"""


@dataclass
class ReviewDecision:  # pylint: disable=too-many-instance-attributes
    frame_index:    int
    det_index:      int
    class_name:     str
    yolo_conf:      float
    bbox:           tuple[float, float, float, float]
    is_correct:     bool | None
    confirmed_class: str
    review_conf:    float
    fp_type:        str | None
    reason:         str
    source:         str


@dataclass
class _ReviewCtx:
    client:       anthropic.Anthropic
    video_name:   str
    frame_w:      int
    frame_h:      int
    class_id_map: dict[str, int]
    output_dir:   str


def _setup_output_dirs(output_dir: str) -> None:
    for sub in (
        "images", "labels",
        os.path.join("crops", "certain"),
        os.path.join("crops", "uncertain"),
    ):
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)


def _get_class_id_map(model) -> dict[str, int]:
    return {
        name: cid
        for cid, name in model.names.items()
        if name in _ALL_TARGET_CLASSES
    }


def _prepare_crop(frame: np.ndarray, bbox: tuple) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
    pad_x, pad_y = int(bw * BBOX_PADDING_RATIO), int(bh * BBOX_PADDING_RATIO)
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    crop = frame[cy1:cy2, cx1:cx2].copy()
    cv2.rectangle(
        crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), (0, 0, 255), 2
    )
    return crop


def _encode_image(crop: np.ndarray) -> str:
    _, buf = cv2.imencode(
        ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )
    return base64.standard_b64encode(buf).decode("utf-8")


def _parse_response(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {
        "is_correct": None,
        "confirmed_class": "none",
        "review_confidence": 0.0,
        "false_positive_type": None,
        "reason": "parse_error",
    }


def _error_result(reason: str) -> dict:
    return {
        "is_correct": None,
        "confirmed_class": "none",
        "review_confidence": 0.0,
        "false_positive_type": None,
        "reason": f"api_error: {reason[:60]}",
    }


def _call_claude(
    client: anthropic.Anthropic,
    image_b64: str,
    video_name: str,
    frame_idx: int,
    class_name: str,
    conf: float,
) -> dict:
    user_text = USER_PROMPT_TEMPLATE.format(
        video_name=video_name,
        frame_index=frame_idx,
        class_name=class_name,
        confidence=conf,
    )
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": image_b64,
                }},
                {"type": "text", "text": user_text},
            ],
        }],
    )
    return _parse_response(resp.content[0].text)


def _make_auto_decision(det, frame_idx: int, det_idx: int) -> ReviewDecision:
    return ReviewDecision(
        frame_index=frame_idx, det_index=det_idx,
        class_name=det.class_name, yolo_conf=det.confidence,
        bbox=det.bbox, is_correct=True,
        confirmed_class=det.class_name, review_conf=1.0,
        fp_type=None, reason="auto_accepted", source="auto_accept",
    )


def _make_claude_decision(
    det, frame_idx: int, det_idx: int, result: dict,
) -> ReviewDecision:
    is_correct = result.get("is_correct")
    return ReviewDecision(
        frame_index=frame_idx, det_index=det_idx,
        class_name=det.class_name, yolo_conf=det.confidence,
        bbox=det.bbox, is_correct=is_correct,
        confirmed_class=result.get("confirmed_class", "none"),
        review_conf=float(result.get("review_confidence", 0.0)),
        fp_type=result.get("false_positive_type"),
        reason=result.get("reason", ""),
        source="error" if is_correct is None else "claude",
    )


def _save_crop(
    crop: np.ndarray,
    frame_idx: int,
    det_idx: int,
    class_name: str,
    decision: ReviewDecision,
    output_dir: str,
) -> None:
    if decision.source == "auto_accept":
        return
    uncertain = (
        decision.source == "error"
        or decision.review_conf < UNCERTAIN_THRESHOLD
    )
    subdir = "uncertain" if uncertain else "certain"
    if uncertain:
        label = "UNCERTAIN"
    elif decision.is_correct:
        label = "TP"
    else:
        label = "FP"
    fname = f"frame_{frame_idx:05d}_det{det_idx}_{class_name}_{label}.jpg"
    cv2.imwrite(
        os.path.join(output_dir, "crops", subdir, fname),
        crop,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
    )


def _review_single(
    det,
    det_idx: int,
    frame_idx: int,
    frame: np.ndarray,
    ctx: _ReviewCtx,
) -> ReviewDecision:
    if (det.class_name in AUTO_ACCEPT_CLASSES
            or det.confidence >= CONFIDENCE_AUTO_ACCEPT):
        return _make_auto_decision(det, frame_idx, det_idx)

    crop = _prepare_crop(frame, det.bbox)
    image_b64 = _encode_image(crop)
    try:
        result = _call_claude(
            ctx.client, image_b64, ctx.video_name,
            frame_idx, det.class_name, det.confidence,
        )
    except Exception as exc:  # pylint: disable=broad-except
        print(f"  [ERR] f{frame_idx:05d} det{det_idx}: {exc}")
        result = _error_result(str(exc))

    decision = _make_claude_decision(det, frame_idx, det_idx, result)
    _save_crop(
        crop, frame_idx, det_idx, det.class_name, decision, ctx.output_dir
    )

    if decision.is_correct is True:
        tag = "TP"
    elif decision.is_correct is False:
        tag = "FP"
    else:
        tag = "ERR"
    print(
        f"  [{tag}] {det.class_name} yolo={det.confidence:.2f}"
        f" → {decision.confirmed_class}"
        f" rc={decision.review_conf:.2f} — {decision.reason}"
    )
    return decision


def _bbox_to_yolo(
    bbox: tuple, frame_w: int, frame_h: int,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    return (
        (x1 + x2) / 2.0 / frame_w,
        (y1 + y2) / 2.0 / frame_h,
        (x2 - x1) / frame_w,
        (y2 - y1) / frame_h,
    )


def _save_frame_outputs(
    frame: np.ndarray,
    frame_idx: int,
    decisions: list[ReviewDecision],
    ctx: _ReviewCtx,
) -> None:
    cv2.imwrite(
        os.path.join(ctx.output_dir, "images", f"frame_{frame_idx:05d}.jpg"),
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
    )
    yolo_lines = []
    for dec in decisions:
        if dec.is_correct is True and dec.confirmed_class in ctx.class_id_map:
            cid = ctx.class_id_map[dec.confirmed_class]
            cx, cy, bw, bh = _bbox_to_yolo(dec.bbox, ctx.frame_w, ctx.frame_h)
            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    with open(
        os.path.join(ctx.output_dir, "labels", f"frame_{frame_idx:05d}.txt"),
        "w", encoding="utf-8",
    ) as f:
        f.write("\n".join(yolo_lines))


def _process_frame(
    model,
    frame: np.ndarray,
    frame_idx: int,
    ctx: _ReviewCtx,
) -> list[ReviewDecision]:
    frame_dets = run_inference(model, frame, frame_idx, None)
    decisions = []
    for det_idx, det in enumerate(frame_dets.detections):
        if det.class_name not in _ALL_TARGET_CLASSES:
            continue
        decisions.append(_review_single(det, det_idx, frame_idx, frame, ctx))
    if decisions:
        _save_frame_outputs(frame, frame_idx, decisions, ctx)
    return decisions


def _write_review_log(decisions: list[ReviewDecision], output_dir: str) -> None:
    path = os.path.join(output_dir, "review_log.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            [asdict(d) for d in decisions], f, indent=2, ensure_ascii=False,
        )
    print(f"[reviewer] Log saved: {path}")


def _fp_breakdown(decisions: list[ReviewDecision]) -> dict[str, int]:
    breakdown: dict[str, int] = {}
    for dec in decisions:
        if dec.is_correct is False:
            key = dec.fp_type or "unknown"
            breakdown[key] = breakdown.get(key, 0) + 1
    return breakdown


def _write_summary(
    decisions: list[ReviewDecision],
    video_name: str,
    n_processed: int,
    output_dir: str,
) -> None:
    auto    = [d for d in decisions if d.source == "auto_accept"]
    claude  = [d for d in decisions if d.source == "claude"]
    errors  = [d for d in decisions if d.source == "error"]
    tp      = [d for d in claude if d.is_correct is True]
    fp      = [d for d in claude if d.is_correct is False]
    uncertain = errors + [
        d for d in claude if d.review_conf < UNCERTAIN_THRESHOLD
    ]
    lines = [
        "=== Claude Reviewer Summary ===",
        f"Video      : {video_name}",
        f"Processed  : {n_processed} frames",
        f"Detections : {len(decisions)} total",
        "",
        f"Auto-accepted (conf >= {CONFIDENCE_AUTO_ACCEPT:.2f}) : {len(auto)}",
        f"Claude reviewed : {len(claude) + len(errors)}",
        f"  True positive  : {len(tp)}",
        f"  False positive : {len(fp)}",
        f"  Uncertain/Error: {len(uncertain)}",
        "",
        "False positive breakdown:",
    ]
    for fp_type, count in sorted(
        _fp_breakdown(decisions).items(), key=lambda x: -x[1],
    ):
        lines.append(f"  {fp_type:<25}: {count}")
    report = "\n".join(lines)
    with open(
        os.path.join(output_dir, "summary.txt"), "w", encoding="utf-8",
    ) as f:
        f.write(report + "\n")
    print(f"\n{report}")


def main(video_path: str) -> None:
    load_dotenv()
    client       = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    model        = load_model(MODEL_PATH)
    class_id_map = _get_class_id_map(model)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total      = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_name = os.path.basename(video_path)

    _setup_output_dirs(OUTPUT_DIR)
    ctx = _ReviewCtx(
        client=client, video_name=video_name,
        frame_w=frame_w, frame_h=frame_h,
        class_id_map=class_id_map, output_dir=OUTPUT_DIR,
    )

    all_decisions: list[ReviewDecision] = []
    n_processed = 0
    frame_idx   = 0

    fps_str = f"{cap.get(cv2.CAP_PROP_FPS):.0f}fps"
    print(
        f"[reviewer] {video_name}  {frame_w}x{frame_h} {fps_str}"
        f"  {total} frames → ~{total // FRAME_SAMPLE_INTERVAL} sampled"
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % FRAME_SAMPLE_INTERVAL == 0:
            decisions = _process_frame(model, frame, frame_idx, ctx)
            all_decisions.extend(decisions)
            n_processed += 1
            if decisions:
                n_claude = sum(
                    1 for d in decisions if d.source != "auto_accept"
                )
                print(
                    f"[f{frame_idx:05d}/{total}]"
                    f" {len(decisions)} det(s), {n_claude} reviewed"
                )
        frame_idx += 1

    cap.release()
    _write_review_log(all_decisions, OUTPUT_DIR)
    _write_summary(all_decisions, video_name, n_processed, OUTPUT_DIR)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: py -3.12 tools/claude_reviewer.py <video_path>")
        print(
            "Example: py -3.12 tools/claude_reviewer.py"
            " Test_vod/IMG_2840.MOV"
        )
        sys.exit(1)
    main(sys.argv[1])
