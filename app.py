from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def use_project_python():
    """VS Code's Run Python File can use a previously selected system interpreter."""
    env = ROOT / ".gpu"
    if Path(sys.prefix).resolve() == env.resolve():
        return
    python = env / "Scripts" / "python.exe"
    if not python.is_file():
        raise SystemExit("Sentinel environment missing. Run .\\setup.cmd in the project folder first.")

    import subprocess
    print(f"Starting Sentinel with {python}", flush=True)
    try:
        result = subprocess.run([str(python), "-u", str(ROOT / "app.py"), *sys.argv[1:]], cwd=ROOT)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    use_project_python()


import json
import threading
import time
from collections import deque
timings=deque(maxlen=500)
thresholds = {"Uniform": .90, "Vehicle": .70, "Weapon": .85}
MIN_HITS = 5
raw_frames = dict.fromkeys(thresholds, 0)
confirmed_frames = dict.fromkeys(thresholds, 0)
lock = threading.Lock()

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

IDS = {
    "Uniform": "military-soldier/1",
    "Weapon": "security-and-weapon-detection-d4ya2-yyieq-nuyqk-v1n7e/1",
    
    "Vehicle": "toofan-llvuy/1",
}
models, trackers = {}, {}
status = "GPU models offline"


import ast
import cv2
import numpy as np
import onnxruntime as ort
from adapter import nvidia
from tracking import MultiObjectTracker

cache = ROOT / ".cache"
runs = dict.fromkeys(IDS, 0)
proof = {}
vehicles = ["civilian aircraft", "civilian car", "drone", "military aircraft",
            "military helicopter", "military tank", "military truck"]


def load_models():
    global status
    index, gpu = nvidia()
    cv2.setNumThreads(2)
    fast = {"Review":"hadi17", "Weapon":"Weapon_half", "Vehicle":"Vehicle_half"}
    missing = [n for n in IDS if not any((cache / (k + ".onnx")).is_file()
                                        for k in (n, fast.get(n, n)))]
    if missing:
        raise SystemExit("Missing ONNX weights for " + ", ".join(missing)
                         + ". Restore the private .cache folder or run download.py as described in README.md.")
    for name in (*IDS, "Review"):
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False
        opts.enable_profiling = True
        opts.intra_op_num_threads = 1
        opts.profile_file_prefix = str(cache / name)
        opts.log_severity_level = 3
        file = cache / (fast.get(name,name) + ".onnx")
        if not file.exists():
            if name=="Review": continue
            file=cache/(name+".onnx")
        session = ort.InferenceSession(str(file), opts,
                    providers=[("DmlExecutionProvider", {"device_id": index})])
        session.disable_fallback()
        input_name = session.get_inputs()[0].name
        y = session.run(None, {input_name: np.zeros((1,3,640,640), np.float32)})
        profile = Path(session.end_profiling())
        events = json.loads(profile.read_text())
        proof[name] = sum(e.get("args", {}).get("provider") == "DmlExecutionProvider" for e in events)
        print(name, [a.shape for a in y], proof[name], flush=True)
        if not proof[name]:
            raise RuntimeError("GPU execution unverified")
        labels = vehicles if name == "Vehicle" else ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
        models[name] = session, input_name, labels
    status = gpu + " / DirectML"


bundle = None

def load_bundle():
    global bundle
    path = cache / "combined.onnx"
    if not path.exists() or list(models) != [*IDS,"Review"]:
        return
    opts=ort.SessionOptions()
    opts.enable_mem_pattern=False
    opts.enable_profiling=True
    opts.profile_file_prefix=str(cache/"bundle")
    opts.log_severity_level=3
    session=ort.InferenceSession(str(path),opts,providers=[("DmlExecutionProvider",{"device_id":nvidia()[0]})])
    session.disable_fallback()
    key=session.get_inputs()[0].name
    outputs=session.run(None,{key:np.zeros((1,3,640,640),np.float32)})
    profile=json.loads(Path(session.end_profiling()).read_text())
    proof["combined"]=sum(e.get("args",{}).get("provider")=="DmlExecutionProvider" for e in profile)
    if not proof["combined"] or [o.shape for o in outputs]!=[(1,5,8400),(1,46,8400),(1,25200,12),(1,6,8400)]:
        raise RuntimeError("Combined GPU verification failed")
    bundle=session,key


def forward(blob):
    if bundle is None:
        return {}
    session,key=bundle
    return dict(zip(models,session.run(None,{key:blob}),strict=True))


def predict(name, blob, width, height, output=None):
    session, key, labels = models[name]
    out = output[0] if output is not None else session.run(None, {key: blob})[0][0]
    if name == "Vehicle":
        out=out[out[:,4]>=.25]
        scores = out[:,5:] * out[:,4:5]
    else:
        out = out.T
        scores = out[:,4:4+len(labels)]
    conf = scores.max(axis=1)
    eligible=conf>=.25
    out=out[eligible]
    conf=conf[eligible]
    ids=scores[eligible].argmax(axis=1)
    keep = conf >= .25
    if name == "Review":
        keep &= ids == 0
    if name == "Weapon":
        keep &= np.isin(ids, [2,3,5,6,8,9])
    raw_frames[name] = raw_frames.get(name,0) + int(keep.any())
    keep &= conf >= thresholds.get(name,.65)
    rects = out[keep,:4].copy()
    rects[:,:2] -= rects[:,2:] / 2
    rects *= np.array([width,height,width,height]) / 640
    ids, conf = ids[keep], conf[keep]
    results = []
    if len(rects):
        for i in cv2.dnn.NMSBoxesBatched(rects.tolist(),conf.tolist(),ids.tolist(),.249,.45):
            x,y,w,h = rects[i].tolist()
            results.append({"class":labels[int(ids[i])],"confidence":float(conf[i]),"bbox":[x,y,x+w,y+h]})
    runs[name] = runs.get(name,0)+1
    return results


def update_tracks(tracker, detections):
    tracker.predict()
    tracker.update(detections)
    for t in tracker.tracks:
        t.streak = 0 if t.lost else getattr(t, "streak", 0) + 1
    return [t for t in tracker.tracks if t.streak]


def detect(data, reset):
    start=time.perf_counter()
    frame = data if isinstance(data,np.ndarray) else cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError()
    if reset:
        trackers.clear()
    blob = cv2.dnn.blobFromImage(frame,1/255,(640,640),swapRB=True)
    boxes = []
    t1=time.perf_counter()
    outputs=forward(blob)
    t2=time.perf_counter()
    for name in IDS:
        if name not in trackers:
            trackers[name] = MultiObjectTracker(name)
        tracker = trackers[name]
        visible = update_tracks(tracker, predict(name, blob, frame.shape[1], frame.shape[0],outputs.get(name)))
        before = len(boxes)
        for t in visible:
            if t.streak >= MIN_HITS and t.confidence >= thresholds[name]:
                boxes.append([name, t.track_id, name, float(t.confidence), *t.bbox.tolist()])
        confirmed_frames[name] = confirmed_frames.get(name,0)+int(len(boxes)>before)
    timings.append([1000*(t1-start),1000*(t2-t1),1000*(time.perf_counter()-t2)])
    return dict(boxes=boxes, runs=runs.copy())



camera_lock = threading.Lock()


ANALYSIS_STRIDE = 5

def capture_frames(frames, stop):
    """Only this thread touches DirectShow, including release after a blocked read."""
    import queue
    camera = None
    try:
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            return
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
        while not stop.is_set():
            ok, frame = camera.read()
            if not ok:
                break
            try:
                frames.put_nowait(frame)
            except queue.Full:
                # Drop stale frames instead of building up video latency.
                try:
                    frames.get_nowait()
                except queue.Empty:
                    pass
                frames.put_nowait(frame)
    finally:
        if camera is not None:
            camera.release()
        camera_lock.release()
        if not frames.full():
            frames.put_nowait(None)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def reply(self, value, code=200):
        html = isinstance(value, bytes)
        body = value if html else json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply((ROOT / "index.html").read_bytes())
        elif self.path == "/status":
            self.reply(dict(ms=np.mean(list(timings),axis=0).tolist() if timings else [],status=status, ready=IDS.keys()<=models.keys(),min_hits=MIN_HITS,runs=runs,thresholds=thresholds,gpu_events=proof,raw=raw_frames,confirmed=confirmed_frames))
        else:
            self.send_error(404)

    def log_request(self, code="-", size="-"):
        if code != 200:
            super().log_request(code,size)

    def stream(self):
        import struct, queue
        from concurrent.futures import ThreadPoolExecutor
        if not lock.acquire(timeout=1):
            return self.send_error(409)
        pool = ThreadPoolExecutor(max_workers=1)
        frames = queue.Queue(maxsize=1)
        stop = threading.Event()
        worker = threading.Thread(target=capture_frames, args=(frames, stop), daemon=True)
        try:
            if not camera_lock.acquire(timeout=1):
                return self.send_error(409)
            worker.start()
            try:
                frame = frames.get(timeout=8)
            except queue.Empty:
                return self.send_error(504)
            if frame is None:
                return self.send_error(503)
            self.send_response(200)
            self.send_header("Content-Type","application/octet-stream")
            self.send_header("Cache-Control","no-store")
            self.send_header("Connection","close")
            self.end_headers()
            self.close_connection = True
            self.connection.settimeout(3)
            start=time.perf_counter()
            i = analyzed = source = 0
            pending = None
            latest = dict(boxes=[], runs=runs.copy())
            while frame is not None:
                i += 1
                if pending is not None and pending.done():
                    latest = pending.result()
                    analyzed += 1
                    source = submitted
                    pending = None
                # Never queue work behind a slow inference.
                if pending is None and (i-1) % ANALYSIS_STRIDE == 0:
                    submitted = i
                    pending = pool.submit(detect, frame, analyzed == 0)
                result = dict(latest, analyzed=analyzed, source=source)
                if i-source > 15:
                    result["boxes"] = []
                result["elapsed"]=time.perf_counter()-start
                result["seq"]=i
                meta=json.dumps(result).encode()
                ok,jpg=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,85])
                if not ok:break
                self.wfile.write(struct.pack("<II",len(meta),jpg.size)+meta+jpg.tobytes())
                if i % 60 == 0:
                    stats = dict(seq=i, analyzed=analyzed, source=source, elapsed=result["elapsed"], runs=result["runs"],
                                 gpu_events=proof, device=status, timestamp=time.time())
                    try:
                        tmp = cache / "live_stats.tmp"
                        tmp.write_text(json.dumps(stats))
                        tmp.replace(cache / "live_stats.json")
                    except OSError:
                        pass
                try:
                    frame = frames.get(timeout=3)
                except queue.Empty:
                    break
        except (ConnectionError,TimeoutError):
            pass
        finally:
            stop.set()
            pool.shutdown(wait=True)
            if worker.ident is not None:
                worker.join(timeout=.4)
            lock.release()

    def do_POST(self):
        if (self.path=="/live" and self.headers.get("Origin")=="http://127.0.0.1:8765"
                and self.headers.get("Host")=="127.0.0.1:8765" and self.headers.get("X-Camera")=="start"):
            return self.stream()
        if self.path != "/detect" or self.headers.get("Origin") != "http://127.0.0.1:8765":
            return self.send_error(403)
        if not IDS.keys()<=models.keys():
            return self.reply([], 503)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 2000000:
                return self.send_error(413)
            data = self.rfile.read(size)
            with lock:
                self.reply(detect(data, self.headers.get("X-Reset") == "1"))
        except Exception as exc:
            self.reply({"error": type(exc).__name__}, 500)


class SentinelServer(ThreadingHTTPServer):
    # Windows can otherwise let two HTTP servers bind the same port.
    allow_reuse_address = False


if __name__ == "__main__":
    try:
        server = SentinelServer(("127.0.0.1", 8765), Handler)
    except OSError as exc:
        raise SystemExit(f"Cannot use port 8765 ({exc}). If Sentinel is already running, open http://127.0.0.1:8765/ or stop it before restarting.")
    with server:
        load_models()
        load_bundle()
        print(status, "http://127.0.0.1:8765", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

