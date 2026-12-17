from app import *
import time
opts=ort.SessionOptions()
opts.enable_mem_pattern=False
opts.log_severity_level=3
s=ort.InferenceSession('.cache/combined.onnx',opts,providers=[('DmlExecutionProvider',{'device_id':nvidia()[0]})])
key=s.get_inputs()[0].name
blob=np.random.default_rng(5).random((1,3,640,640),dtype=np.float32)
times=[]
for i in range(100):
 t=time.perf_counter()
 out=s.run(None,{key:blob})
 times.append((time.perf_counter()-t)*1000)
print(np.percentile(times,[10,50,90]))
for n,arr in zip(['Uniform','Weapon','Vehicle','hadi17'],out):
 ref=ort.InferenceSession('.cache/'+n+'.onnx',providers=['CPUExecutionProvider'])
 y=ref.run(None,{ref.get_inputs()[0].name:blob})[0]
 print(n,arr.shape,np.isfinite(arr).all(),np.max(np.abs(y-arr)),np.mean(np.abs(y-arr)))
