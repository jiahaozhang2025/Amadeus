"""Local patch tool: export gesture clips for the puppet (render/web/puppet/puppet_gestures.js,
also used by render/web/puppet_gesture_demo.html).

The puppet hands off to SpriteForge gesture clips and back
(puppet -> entry clip -> gesture loop -> entry clip reversed -> puppet).
Frames are placed on the puppet's 764x1028 canvas (bottom-centred, as the
renderer does) and only the sharp frames from sharp_frame_remap.json are kept.

Usage: python tools/local/build_puppet_gestures.py <decoded frames dir>
       python tools/local/build_puppet_gestures.py --handoffs   (redo entry spans + bridges only,
       e.g. after rebuilding the puppet's base.png)
(decode with the ffmpeg command in sharp_frame_remap.py; files <clip>_NNNN.png)
Output: assets/puppet/kurisu/gestures/<clip>/NNN.webp + gestures.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from build_puppet import place  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "assets/spriteforge/runtime/kurisu"
OUT = ROOT / "assets/puppet/kurisu/gestures"

# name: (entry clip, loop clip, label). The app starts a gesture when the
# backend sends its entry clip label (thinking/work intents route to
# thinking_trans or speaking_trans); "aside" is an occasional idle gesture.
GESTURES = {
    "thinking": ("thinking_trans", "thinking_speaking1", "Thinking (hand to chin)"),
    "serious": ("speaking_trans", "speaking_loop1", "Serious (arms crossed)"),
    "aside": ("trans_standby", "idle_side_soft_wind", "Look aside (wind)"),
}


def export_clip(frames: Path, clip: str, manifest: dict, remap: dict) -> dict:
    count = len(list(frames.glob(f"{clip}_[0-9][0-9][0-9][0-9].png")))
    seq = remap.get(clip, list(range(count)))[:count]
    unique = sorted(set(seq))
    folder = OUT / clip
    folder.mkdir(parents=True, exist_ok=True)
    for n, index in enumerate(unique):
        rgba = place(frames / f"{clip}_{index + 1:04d}.png").astype(np.uint8)
        Image.fromarray(rgba).save(folder / f"{n:03d}.webp", quality=92, method=4)
    lookup = {index: n for n, index in enumerate(unique)}
    return {
        "frameMs": manifest[clip]["frameIntervalMs"],
        "files": len(unique),
        "seq": [lookup[i] for i in seq],
    }


def _pct(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = a[..., :3] * a[..., 3:] / 255, b[..., :3] * b[..., 3:] / 255
    mask = (a[..., 3] > 8) | (b[..., 3] > 8)
    return float((np.abs(pa - pb).max(-1)[mask] > 40).mean() * 100)


def exit_scores(frames: Path, entry: str, loop: str, seq: list, remap: dict) -> list:
    """Per loop position: % of pixels unlike the entry clip's last frame (low = good place to reverse)."""
    count = len(list(frames.glob(f"{entry}_[0-9][0-9][0-9][0-9].png")))
    end = place(frames / f"{entry}_{remap.get(entry, list(range(count)))[count - 1] + 1:04d}.png")
    loop_seq = remap.get(loop) or list(range(len(seq)))
    scores = [round(_pct(place(frames / f"{loop}_{loop_seq[p] + 1:04d}.png"), end), 2) for p in range(len(seq))]
    print(loop, "exit score min %.1f max %.1f" % (min(scores), max(scores)))
    return scores


def motion_span(clip: str, seq: list, still: float = 0.005) -> list:
    """Seq positions [first, last] where the clip moves. Entry clips hold still for
    up to 1.4 s at their ends; playing those holds froze her before and after a gesture."""
    files = sorted(set(seq))
    def premul(n):
        a = np.asarray(Image.open(OUT / clip / f"{n:03d}.webp").convert("RGBA"), np.float32)[::2, ::2]
        return a[..., :3] * a[..., 3:] / 255
    frames = [premul(n) for n in files]
    energy = np.array([0.0] + [(np.abs(b - a).max(-1) > 40).mean() for a, b in zip(frames, frames[1:])])
    cumulative = np.cumsum(energy) / energy.sum()
    first = files[max(0, int(np.searchsorted(cumulative, still)) - 1)]
    last = files[int(np.searchsorted(cumulative, 1 - still))]
    return [seq.index(first), len(seq) - 1 - seq[::-1].index(last)]


BRIDGE_FRAMES = 10
BRIDGE_MS = 25


def bridge(name: str, entry: str, start_file: int) -> dict:
    """Morph frames from the puppet's base drawing to the entry clip's first moving frame.
    The clips were drawn separately from the base (eyes, face shape and lines differ
    by 2-9% of face pixels), so a crossfade flickers between two drawings; this warps
    one into the other along optical flow. Frame 0 is the base, the last is the clip frame."""
    import cv2
    a = np.asarray(Image.open(OUT.parent / "base.png").convert("RGBA"), np.float32)
    b = np.asarray(Image.open(OUT / entry / f"{start_file:03d}.webp").convert("RGBA"), np.float32)
    def premul(x):
        return np.concatenate([x[..., :3] * x[..., 3:] / 255, x[..., 3:]], -1)
    def gray(x):
        return cv2.cvtColor(np.clip(x[..., :3], 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    pa, pb = premul(a), premul(b)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST + 2)
    f_ab = dis.calc(gray(pa), gray(pb), None)  # a(p) ~ b(p + f_ab(p))
    f_ba = dis.calc(gray(pb), gray(pa), None)
    h, w = a.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    def warp(img, flow, s):
        return cv2.remap(img, gx - s * flow[..., 0], gy - s * flow[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    folder = OUT / f"bridge_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(BRIDGE_FRAMES):
        s = i / (BRIDGE_FRAMES - 1)
        k = s * s * (3 - 2 * s)
        if i in (0, BRIDGE_FRAMES - 1):  # the exact end drawings, so both handoffs are pixel-identical
            out = (a if i == 0 else b).astype(np.uint8)
        else:
            m = (1 - k) * warp(pa, f_ab, s) + k * warp(pb, f_ba, 1 - s)
            alpha = np.clip(m[..., 3:], 0, 255)
            rgb = np.where(alpha > 0, m[..., :3] * 255 / np.maximum(alpha, 1e-3), 0)
            out = np.concatenate([np.clip(np.round(rgb), 0, 255), np.round(alpha)], -1).astype(np.uint8)
        Image.fromarray(out).save(folder / f"{i:03d}.webp", lossless=True, method=4)
    return {"frameMs": BRIDGE_MS, "files": BRIDGE_FRAMES, "seq": list(range(BRIDGE_FRAMES))}


def handoffs(data: dict) -> None:
    """Entry spans and puppet<->clip morph bridges, from the exported frames."""
    for name, g in data["gestures"].items():
        seq = data["clips"][g["entry"]]["seq"]
        g["span"] = motion_span(g["entry"], seq)
        g["bridge"] = f"bridge_{name}"
        data["clips"][g["bridge"]] = bridge(name, g["entry"], seq[g["span"][0]])
        print(name, "entry moves", g["span"], "of", len(seq), "+ bridge")


def closed_run(loop: str, count: int, limit: float = 0.1) -> list:
    """Longest run of loop positions with the mouth drawn shut (held while she is silent)."""
    profiles = json.loads((PACK / "spriteforge_mouth_config.json").read_text(encoding="utf-8"))["profiles"]
    openness = (profiles.get(loop) or {}).get("openness")
    if not openness:
        return [0, count - 1]  # not a speaking loop: play it all
    best, start = (0, 0), None
    for p in range(min(count, len(openness)) + 1):
        shut = p < min(count, len(openness)) and openness[p] < limit
        if shut and start is None:
            start = p
        elif not shut and start is not None:
            if p - start > best[1] - best[0] + 1 or best == (0, 0):
                best = (start, p - 1)
            start = None
    return list(best)


def main() -> int:
    if sys.argv[1] == "--handoffs":
        data = json.loads((OUT / "gestures.json").read_text(encoding="utf-8"))
        handoffs(data)
        (OUT / "gestures.json").write_text(json.dumps(data), encoding="utf-8")
        return 0
    frames = Path(sys.argv[1])
    manifest = json.loads((PACK / "runtime_manifest.json").read_text(encoding="utf-8"))["clips"]
    remap = json.loads((PACK / "sharp_frame_remap.json").read_text(encoding="utf-8"))["clips"]
    clips, gestures = {}, {}
    for name, (entry, loop, label) in GESTURES.items():
        for clip in (entry, loop):
            if clip not in clips:
                clips[clip] = export_clip(frames, clip, manifest, remap)
                print(clip, clips[clip]["files"], "frames")
        gestures[name] = {"entry": entry, "loop": loop, "label": label,
                          "exitScores": exit_scores(frames, entry, loop, clips[loop]["seq"], remap),
                          "silentRun": closed_run(loop, len(clips[loop]["seq"]))}
        print(name, "silent run", gestures[name]["silentRun"])
    data = {"clips": clips, "gestures": gestures}
    handoffs(data)
    (OUT / "gestures.json").write_text(json.dumps(data), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
