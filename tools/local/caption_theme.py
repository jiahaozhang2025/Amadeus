"""Local patch (2026-12-01): re-tint the teal desktop/wallpaper UI to the caption art.

The user picked the subtitle caption look (weathered black-brown frame, gold
rule, cream text) for all UI. This rewrites every teal/cyan colour literal in
the UI files to the same lightness and alpha in the caption's warm gold hue.
Green "success" colours (hue < 160) and other hues are left alone.

Originals are kept in tools/local/caption_theme_originals/ on the first run, so
after an app update you can run this again (it is idempotent: gold is not teal).

    python tools/local/caption_theme.py          # apply
    python tools/local/caption_theme.py --dry    # list changes only
    python tools/local/caption_theme.py --restore
"""
from __future__ import annotations

import colorsys
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    "electron/src/renderer/styles/index.css",
    "electron/src/renderer/styles/workSurface.css",
    "electron/src/renderer/styles/workPreview.css",
    "electron/src/renderer/components/work/CrtWorkWidget.tsx",
    "electron/src/main/index.ts",
    "render/web/crt_canvas_surface.js",
    "render/web/electron_slice.html",
    "render/web/wallpaper_engine_bridge.js",
]
BACKUP = ROOT / "tools/local/caption_theme_originals"
GOLD_HUE = 40 / 360
TEAL = (160 / 360, 205 / 360)

RGB = re.compile(r"rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(\s*,\s*[\d.]+%?)?\s*\)", re.I)
HEX = re.compile(r"(?<![\w&#-])#([0-9a-fA-F]{6}|[0-9a-fA-F]{8}|[0-9a-fA-F]{3}|[0-9a-fA-F]{4})(?![\w-])")


def retint(r: int, g: int, b: int) -> tuple[int, int, int] | None:
    h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
    if not (TEAL[0] <= h <= TEAL[1]) or s < 0.12 or max(r, g, b) - min(r, g, b) < 6:
        return None
    # Light tints become cream (like the caption text), mid tones gold, darks brown-black.
    if l > 0.72:
        s = min(s, 0.55)
    elif l > 0.25:
        s = min(max(s, 0.55), 0.72)
    else:
        s = min(s, 0.45)
    nr, ng, nb = colorsys.hls_to_rgb(GOLD_HUE, l, s)
    return round(nr * 255), round(ng * 255), round(nb * 255)


def _sub_rgb(match: re.Match, log: list) -> str:
    r, g, b = (int(match.group(i)) for i in (1, 2, 3))
    new = retint(r, g, b)
    if new is None:
        return match.group(0)
    alpha = match.group(4)
    out = f"rgba({new[0]}, {new[1]}, {new[2]}{alpha})" if alpha else f"rgb({new[0]}, {new[1]}, {new[2]})"
    log.append((match.group(0), out))
    return out


def _sub_hex(match: re.Match, log: list) -> str:
    digits = match.group(1)
    if len(digits) in (3, 4):
        digits = "".join(c * 2 for c in digits)
    r, g, b = (int(digits[i:i + 2], 16) for i in (0, 2, 4))
    new = retint(r, g, b)
    if new is None:
        return match.group(0)
    out = "#%02X%02X%02X" % new + (digits[6:8] if len(digits) == 8 else "")
    log.append((match.group(0), out))
    return out


def main() -> int:
    dry, restore = "--dry" in sys.argv, "--restore" in sys.argv
    for rel in FILES:
        path, backup = ROOT / rel, BACKUP / rel
        if restore:
            if backup.exists():
                shutil.copy2(backup, path)
                print("restored", rel)
            continue
        raw = path.read_bytes()
        bom = raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig")
        log: list = []
        text = RGB.sub(lambda m: _sub_rgb(m, log), text)
        text = HEX.sub(lambda m: _sub_hex(m, log), text)
        print(f"{rel}: {len(log)} colours")
        if dry:
            for old, new in log[:400]:
                print(f"   {old} -> {new}")
            continue
        if log:
            if not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, backup)
            path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
