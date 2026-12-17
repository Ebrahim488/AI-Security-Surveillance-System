from pathlib import Path
import onnx
from onnxconverter_common import float16
for name in ['hadi','Uniform','Weapon','Vehicle']:
 p=Path('.cache')/(name+'.onnx')
 m=onnx.load(p)
 print(name,m.opset_import[0].version,flush=True)
 if len(m.graph.output)>1:
  del m.graph.output[1:]
  required={m.graph.output[0].name}
  for node in list(m.graph.node)[::-1]:
   if required.intersection(node.output):required.update(node.input)
   else:m.graph.node.remove(node)
  for t in list(m.graph.initializer):
   if t.name not in required:m.graph.initializer.remove(t)
  onnx.save(m,p.with_stem(name+'_trim'))
 try:
  half=float16.convert_float_to_float16(m,keep_io_types=True,disable_shape_infer=True)
  onnx.checker.check_model(half)
  onnx.save(half,p.with_stem(name+'_half'))
 except Exception as e:print(str(e)[:160])
