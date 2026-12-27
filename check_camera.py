"""Measure an active Sentinel stream without acquiring the webcam twice."""
import json
import time
from pathlib import Path

stats = Path(__file__).resolve().parent / ".cache/live_stats.json"
first = None
deadline = time.monotonic() + 16
while time.monotonic() < deadline:
    time.sleep(.25)
    if not stats.exists():
        continue
    current = json.loads(stats.read_text())
    if time.time() - current["timestamp"] > 3:
        continue
    if first is None or current["seq"] < first["seq"]:
        first = current
    frames = current["seq"] - first["seq"]
    if frames >= 240:
        seconds = current["elapsed"] - first["elapsed"]
        if seconds <= 0:
            first = current
            continue
        print(current["device"], "Stream FPS", round(frames/seconds, 2))
        analyzed = current["analyzed"] - first["analyzed"]
        assert abs(analyzed - frames / 5) <= 1, (analyzed, frames)
        assert (current["source"] - 1) % 5 == 0, current["source"]
        for name in ("Uniform", "Weapon", "Vehicle"):
            count = current["runs"][name] - first["runs"][name]
            assert current["gpu_events"][name] and count == analyzed, name
            print(name, count, "frames", round(count/seconds, 2), "FPS")
        break
else:
    raise SystemExit("No sustained stream. Start Local camera in Sentinel and retry.")
