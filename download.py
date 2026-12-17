"""Fetch missing base ONNX weights with the owner's Roboflow credentials."""
import getpass
import json
import os
import shutil
import urllib.request as http
from concurrent.futures import ThreadPoolExecutor

import onnx
from app import IDS, cache


def download(name, token):
    path = cache / (name + ".onnx")
    temp = path.with_suffix(".part")
    req = http.Request(
        f"https://api.roboflow.com/ort/{IDS[name]}?device=windows&dynamic=true",
    )
    req.add_unredirected_header("Authorization", "Bearer " + token)
    try:
        with http.urlopen(req, timeout=25) as response:
            url = json.load(response)["ort"]["model"]
        if not url.startswith("https://"):
            raise ValueError("Invalid model URL")
        with http.urlopen(url, timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        onnx.checker.check_model(str(temp))
        temp.replace(path)
        print(name, "installed")
        return True
    except Exception as exc:
        print(name, "download failed", type(exc).__name__, getattr(exc, "code", ""))
        return False
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    cache.mkdir(exist_ok=True)
    missing = [n for n in IDS if not (cache / (n + ".onnx")).exists()]
    if not missing:
        raise SystemExit(0)
    key = os.getenv("ROBOFLOW_API_KEY") or getpass.getpass("Roboflow API key: ")
    if not key.strip():
        raise SystemExit("No API key supplied.")
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda n: download(n, key.strip()), missing))
    if not all(results):
        raise SystemExit("Check Roboflow access and retry for missing weights.")
