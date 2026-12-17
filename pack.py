import onnx
from onnxconverter_common import float16
from pathlib import Path
import copy
root=Path('.cache')
for n in ['Uniform','hadi17']:
 m=onnx.load(root/(n+'.onnx'))
 m=onnx.shape_inference.infer_shapes(m)
 m=float16.convert_float_to_float16(m,keep_io_types=True)
 onnx.save(m,root/(n+'_half.onnx'))
def pack(paths):
 nodes=[];inits=[];outs=[];inputs=None
 for i,name in enumerate(paths):
  m=onnx.load(root/(name+'.onnx'))
  if m.opset_import[0].version<17:
   m=onnx.version_converter.convert_version(m,17)
  m.graph.output[0].type.tensor_type.elem_type=1
  m.graph.input[0].type.tensor_type.elem_type=1
  del m.graph.value_info[:]
  m=onnx.compose.add_prefix(m,'m'+str(i)+'_')
  key=m.graph.input[0].name
  if inputs is None:inputs=list(m.graph.input)
  for node in m.graph.node:
   for j,arg in enumerate(node.input):
    if arg==key:node.input[j]=inputs[0].name
  nodes.extend(m.graph.node);inits.extend(m.graph.initializer);outs.extend(m.graph.output)
 graph=onnx.helper.make_graph(nodes,'combined',inputs,outs,inits)
 model=onnx.helper.make_model(graph,opset_imports=[onnx.helper.make_opsetid('',17)],ir_version=9)
 onnx.checker.check_model(model)
 onnx.save(model,root/'combined.onnx')
pack(['Uniform_half','Weapon_half','Vehicle_half','hadi17_half'])
