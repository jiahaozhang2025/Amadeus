"""Register the Android app's Kurisu Live2D rig as a Code-Amadeus visual profile.

Local-only helper (not upstream). Emotion map is copied from the Android app's
live2d.js EMOTION_MAP, plus Code-Amadeus's default semantic labels.
"""
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from render.visual_profile import VisualProfileStore, draft_profile  # noqa: E402

MODEL = ROOT / "runtime/android-live2d/kurisu/kurisu.model3.json"
CORE = ROOT / "runtime/android-live2d/live2dcubismcore.min.js"
STORE = ROOT / ".electron-user-data/visual_profiles.json"

ANDROID_MAP = {
    "angry": "anger", "annoyed": "anger", "arms_crossed": "neutral", "blush": "shy",
    "calm": "neutral", "checking_device": "neutral", "chin_rest": "neutral",
    "disappointed": "sadness", "disgusted": "anger", "excited": "smile2",
    "explaining": "smile1", "flustered": "shy2", "forehead_palm": "unhappy",
    "hands_on_hips": "smile2", "happy": "joy", "helpless": "unhappy", "joyful": "joy",
    "neutral": "neutral", "pissed": "anger", "sad": "sadness", "serious": "neutral",
    "shy": "shy", "sleepy": "unhappy", "smile": "joy", "smug": "smile2",
    "stretching": "smile1", "surprise": "surprise", "surprised": "surprise",
    "tea_cup": "smile1", "thinking": "neutral", "tired": "unhappy", "tsundere": "shy2",
    "waving": "joy", "winking": "joy", "working": "neutral", "breeze": "unhappy",
    "butterfly": "smile1", "closed_eye": "neutral", "confident": "smile1",
    "determined": "neutral", "dozing": "neutral", "focused": "neutral", "fond": "smile1",
    "gentle": "smile1", "key_point": "smile1", "lecturing": "smile1",
    "melancholy": "sadness", "mic_wind": "smile1", "presenting": "smile1",
    "resting": "neutral", "side_wind": "unhappy", "sided_surprised": "surprise",
    "sided_thinking": "neutral", "speech": "smile1", "sweet": "smile1",
    "tender": "smile1", "wistful": "sadness",
}
EXTRA = {"work": "neutral", "serious_speaking": "neutral", "normal": "neutral"}

store = VisualProfileStore(STORE, project_root=ROOT)
config = store.config
profile, caps = draft_profile(str(MODEL))
existing = next((p for p in config["profiles"] if p["name"] == "kurisu-android"), None)
if existing:
    profile["profile_id"] = existing["profile_id"]
    profile["layouts"] = existing["layouts"]
profile["name"] = "kurisu-android"
profile["emotion_map"] = {**profile["emotion_map"], **ANDROID_MAP, **EXTRA}
config["profiles"] = [p for p in config["profiles"] if p["profile_id"] != profile["profile_id"]] + [profile]
config.update(backend="live2d", selected_profile_id=profile["profile_id"], core_path=str(CORE))
saved = store.save(config)
print("expressions:", caps["expressions"])
print("lip sync ids:", caps["lip_sync_ids"], "warnings:", caps["warnings"][:5])
print("saved", STORE, "backend", saved["backend"], "profiles", len(saved["profiles"]))
