from app import *
import onnx,time
m=onnx.load('.cache/hadi.onnx')
for node in m.graph.node:
 if node.op_type=='Split':
  for attr in list(node.attribute):
   if attr.name=='num_outputs':node.attribute.remove(attr)
m.opset_import[0].version=17
onnx.checker.check_model(m)
onnx.save(m,'.cache/hadi17.onnx')
a=np.random.default_rng(1).random((1,3,640,640),dtype=np.float32)
for name in ['hadi17','Uniform_half','Vehicle_half','Weapon_half','Vehicle_trim','Weapon_trim']:
 try:
  opts=ort.SessionOptions()
  opts.enable_mem_pattern=False
  opts.log_severity_level=3
  s=ort.InferenceSession('.cache/'+name+'.onnx',opts,providers=[('DmlExecutionProvider',{'device_id':nvidia()[0]})])
  times=[]
  for i in range(35):
   start=time.perf_counter()
   out=s.run(None,{s.get_inputs()[0].name:a})[0]
   times.append(1000*(time.perf_counter()-start))
  print(name,np.median(times),np.isfinite(out).all(),flush=True)
 except Exception as e:print(name,str(e)[:180],flush=True)
