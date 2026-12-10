"""Local patch tool: build the in-app Kurisu puppet from the desktop SpriteForge art.

Inputs are decoded clip frames (<clip>_NNNN.png, 1-based) from the runtime video
pack; see sharp_frame_remap.py for the ffmpeg decode command. All clips share one
canvas, so parts cut from other clips line up with the base after a small
per-part alignment.

Output (assets/puppet/kurisu/):
  base.png            sharp idle frame, 764x1028 RGBA
  parts.png           atlas of eye/mouth patches (alpha = feathered mask)
  weights.png         R = head follow, G = hair swing, B = torso breath
  puppet.json         part rectangles, atlas positions, pivots
  compare/            the current idle clip (sharp frames) for the demo page

Usage: python tools/local/build_puppet.py <frames dir> [<out dir>]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

W, H = 764, 1028

# Source frames (0-based indices into each clip), chosen by eye from filmstrips.
BASE = ("idle", 0)
EYE_STATES = {
    "half": ("closed_eye_trans", 22),
    "closed": ("closed_eye_trans", 24),
    "smile": ("smile", 0),
}
# Expression faces: eyes, brows and cheeks (and the mouth, where the expression
# holds one) from the held end of each transition, where the head is in the base pose.
FACE_STATES = {  # name: (clip, frame, includes mouth)
    "angry": ("angry_trans", 58, False),
    "sad": ("sad", 0, False),
    "shy": ("shy_trans", 58, False),
    "surprise": ("surprise_speaking", 0, True),
}
MOUTH_STATES = [  # (openness, clip, frame)
    (0.0, "speaking_long", 0),
    (0.25, "speaking_long", 144),
    (0.5, "speaking_long", 294),
    (0.66, "speaking_long", 112),
    (0.86, "speaking_long", 172),
    (1.0, "speaking_long", 240),
]

# Part regions on the base canvas: (x0, y0, x1, y1) and ellipses for the masks.
EYES_RECT = (286, 196, 484, 270)
EYE_ELLIPSES = [((328, 236), (40, 25)), ((440, 236), (40, 25))]
MOUTH_RECT = (340, 292, 432, 350)
MOUTH_ELLIPSE = ((386, 320), (34, 20))
FACE_RECT = (274, 176, 498, 352)
FACE_ELLIPSES = [((328, 228), (56, 40)), ((440, 228), (56, 40)),   # eyes and brows
                 ((318, 284), (32, 18)), ((452, 284), (32, 18))]   # cheeks (blush)
# Windows used to align a source frame to the base (structure around the part).
EYES_ALIGN = (250, 120, 520, 300)
MOUTH_ALIGN = (290, 250, 480, 380)

NECK_PIVOT = (384, 372)
HEAD_FULL_Y, HEAD_ZERO_Y = 330, 392
HAIR_SWING_Y0, HAIR_SWING_Y1 = 330, 640


def place(path: Path) -> np.ndarray:
    """Bottom-centre a frame on the shared canvas, as the renderer does."""
    img = Image.open(path).convert("RGBA")
    canvas = Image.new("RGBA", (max(W, img.width), H), (0, 0, 0, 0))
    canvas.alpha_composite(img, ((canvas.width - img.width) // 2, H - img.height))
    if canvas.width > W:
        x0 = (canvas.width - W) // 2
        canvas = canvas.crop((x0, 0, x0 + W, H))
    return np.asarray(canvas, dtype=np.float32)


def frame(frames: Path, clip: str, index: int) -> np.ndarray:
    return place(frames / f"{clip}_{index + 1:04d}.png")


def luminance(a: np.ndarray) -> np.ndarray:
    return a[..., :3].mean(-1) * (a[..., 3] / 255.0)


def align_shift(base: np.ndarray, src: np.ndarray, box) -> tuple[int, int]:
    x0, y0, x1, y1 = box
    a, b = luminance(base[y0:y1, x0:x1]), luminance(src[y0:y1, x0:x1])
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    r = fa * np.conj(fb)
    r /= np.abs(r) + 1e-9
    corr = np.abs(np.fft.ifft2(r))
    dy, dx = np.unravel_index(int(corr.argmax()), corr.shape)
    h, w = corr.shape
    dy = dy - h if dy > h // 2 else dy
    dx = dx - w if dx > w // 2 else dx
    return int(dx), int(dy)  # shift to apply to src so it matches base


def shifted(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    return np.roll(np.roll(a, dy, axis=0), dx, axis=1)


def ellipse_mask(rect, ellipses, feather: float) -> np.ndarray:
    x0, y0, x1, y1 = rect
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    for (cx, cy), (rx, ry) in ellipses:
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        # 1 inside, smooth falloff over the outer `feather` fraction of the radius
        m = np.maximum(m, np.clip((1.0 - d) / feather + 1.0, 0.0, 1.0))
    return m * m * (3 - 2 * m)


def _skin(a: np.ndarray) -> np.ndarray:
    rgb = a[..., :3] / 255.0
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    return (rgb[..., 0] > 0.72) & (rgb[..., 1] > 0.58) & (rgb[..., 2] > 0.48) & (sat < 0.38) & (a[..., 3] > 200)


def color_match(patch: np.ndarray, base_patch: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Match the patch's skin tone to the base, so the blended oval does not show.
    Only pixels that are skin in both images count (lids and eye whites differ)."""
    sample = (mask > 0.02) & _skin(patch) & _skin(base_patch)
    if sample.sum() < 50:
        sample = (mask > 0.05) & (mask < 0.6)
    out = patch.copy()
    for c in range(3):
        p, b = patch[..., c][sample], base_patch[..., c][sample]
        if p.size and p.mean() > 1:
            out[..., c] = np.clip(patch[..., c] * (b.mean() / p.mean()), 0, 255)
    return out


def cut_part(frames, base, clip, index, rect, ellipses, align_box):
    src = frame(frames, clip, index)
    dx, dy = align_shift(base, src, align_box)
    src = shifted(src, dx, dy)
    x0, y0, x1, y1 = rect
    mask = ellipse_mask(rect, ellipses, 0.35)
    patch = color_match(src[y0:y1, x0:x1], base[y0:y1, x0:x1], mask)
    rgba = patch.copy()
    rgba[..., 3] = 255 * mask
    return rgba, (dx, dy)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def build_weights(base: np.ndarray) -> np.ndarray:
    rgb = base[..., :3] / 255.0
    alpha = base[..., 3] / 255.0
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # Hair: saturated orange/red-brown (red dominant, green between red and blue).
    hair = (alpha > 0.5) & (sat > 0.45) & (r > g) & (g >= b * 0.9) & (r > 0.18) & (g / np.maximum(r, 1e-6) > 0.18)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tie_column = (xx > 352) & (xx < 418) & (yy > 340)
    hair &= ~tie_column
    # Keep only hair connected to the head (drops the belt buckle and hand).
    from scipy import ndimage

    labels, _ = ndimage.label(hair)
    attached = np.unique(labels[: HEAD_FULL_Y][hair[: HEAD_FULL_Y]])
    hair = np.isin(labels, attached[attached > 0])
    hair_img = Image.fromarray((hair * 255).astype(np.uint8))
    hair_img = hair_img.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(5))
    hair_w = np.asarray(hair_img, dtype=np.float32) / 255.0

    head_band = 1.0 - smoothstep(HEAD_FULL_Y, HEAD_ZERO_Y, yy)
    head = np.maximum(head_band, hair_w * (yy > HEAD_FULL_Y))
    swing = hair_w * smoothstep(HAIR_SWING_Y0, HAIR_SWING_Y1, yy)
    breath = np.clip((H - yy) / (H - HEAD_FULL_Y), 0, 1)
    out = np.stack([head, swing, breath, np.ones_like(head)], -1)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8), hair


def main() -> None:
    frames = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("assets/puppet/kurisu")
    out.mkdir(parents=True, exist_ok=True)
    base = frame(frames, *BASE)
    Image.fromarray(base.astype(np.uint8)).save(out / "base.png", optimize=True)

    parts, layout = [], {"eyes": {}, "mouth": [], "faces": {}}
    ew, eh = EYES_RECT[2] - EYES_RECT[0], EYES_RECT[3] - EYES_RECT[1]
    mw, mh = MOUTH_RECT[2] - MOUTH_RECT[0], MOUTH_RECT[3] - MOUTH_RECT[1]
    fw, fh = FACE_RECT[2] - FACE_RECT[0], FACE_RECT[3] - FACE_RECT[1]
    atlas_w = max(ew, mw, fw)
    y = 0
    for name, (clip, index) in EYE_STATES.items():
        rgba, shift = cut_part(frames, base, clip, index, EYES_RECT, EYE_ELLIPSES, EYES_ALIGN)
        parts.append((rgba, y))
        layout["eyes"][name] = {"atlasY": y, "source": f"{clip}#{index}", "shift": shift}
        y += eh
    for openness, clip, index in MOUTH_STATES:
        rgba, shift = cut_part(frames, base, clip, index, MOUTH_RECT, [MOUTH_ELLIPSE], MOUTH_ALIGN)
        parts.append((rgba, y))
        layout["mouth"].append({"openness": openness, "atlasY": y, "source": f"{clip}#{index}", "shift": shift})
        y += mh
    for name, (clip, index, with_mouth) in FACE_STATES.items():
        ellipses = FACE_ELLIPSES + ([MOUTH_ELLIPSE] if with_mouth else [])
        rgba, shift = cut_part(frames, base, clip, index, FACE_RECT, ellipses, EYES_ALIGN)
        parts.append((rgba, y))
        layout["faces"][name] = {"atlasY": y, "source": f"{clip}#{index}", "shift": shift}
        y += fh
    atlas = np.zeros((y, atlas_w, 4), np.float32)
    for rgba, ay in parts:
        atlas[ay:ay + rgba.shape[0], : rgba.shape[1]] = rgba
    Image.fromarray(atlas.astype(np.uint8)).save(out / "parts.png", optimize=True)

    weights, hair = build_weights(base)
    Image.fromarray(weights).save(out / "weights.png", optimize=True)

    compare = out / "compare"
    compare.mkdir(exist_ok=True)
    count = 0
    for i in range(0, 120, 2):  # sharp frames of the current idle clip
        Image.open(frames / f"idle_{i + 1:04d}.png").save(compare / f"idle_{count:03d}.webp", quality=92)
        count += 1

    import hashlib

    digest = hashlib.sha256(b"".join((out / name).read_bytes() for name in ("base.png", "parts.png", "weights.png")))
    meta = {
        "schema": "amadeus.local.puppet.v1",
        "version": digest.hexdigest()[:12],  # cache key for the images
        "canvas": [W, H],
        "atlas": [atlas_w, y],
        "eyesRect": EYES_RECT,
        "mouthRect": MOUTH_RECT,
        "faceRect": FACE_RECT,
        "faces": layout["faces"],
        "neckPivot": NECK_PIVOT,
        "eyes": layout["eyes"],
        "mouth": layout["mouth"],
        "compare": {"frames": count, "frameMs": 42},
    }
    (out / "puppet.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("eyes", "mouth", "faces")}, indent=1))
    print("hair pixels", int(hair.sum()))


if __name__ == "__main__":
    main()
