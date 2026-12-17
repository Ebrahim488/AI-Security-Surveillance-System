import cv2
import json
import urllib.request as http

base = "http://127.0.0.1:8765"
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
try:
    for i in range(8):
        ok, frame = camera.read()
        assert ok, "No camera frame"
        if i < 5:
            continue
        data = cv2.imencode(".jpg",frame)[1].tobytes()
        req = http.Request(base+"/detect",data,{"Origin":base,"Content-Type":"image/jpeg","X-Reset":str(int(i==5))})
        with http.urlopen(req, timeout=30) as response:
            result=json.load(response)
            print(frame.shape, result["runs"],len(result["boxes"]))
finally:
    camera.release()
