"""Check local GPU execution without opening a webcam or a network socket."""
import numpy as np
import app


def main():
    app.load_models()
    app.load_bundle()
    assert all(app.proof.get(name, 0) > 0 for name in app.IDS)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(app.MIN_HITS):
        result = app.detect(frame, reset=(i == 0))
    assert result["runs"] == dict.fromkeys(app.IDS, app.MIN_HITS)
    assert all(box[0] in app.IDS for box in result["boxes"])
    print(app.status, "combined" if app.bundle else "individual graphs", result["runs"])


if __name__ == "__main__":
    main()
