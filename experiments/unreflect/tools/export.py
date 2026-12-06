"""Export DSRNet-S + VGG19 features to one ONNX file with float16-stored weights.
Weights are stored as float16 and cast back to float32 at load, so the download is
half the size but the graph still computes in float32 (no shader-f16 needed)."""
import sys, numpy as np, torch, onnx
from onnx import numpy_helper, helper, TensorProto
sys.path.insert(0, sys.argv[1])
from dsr import Separator

weights, variant, out = sys.argv[2], sys.argv[3], sys.argv[4]
m = Separator(weights, variant).eval()
x = torch.rand(1, 3, 256, 320)
tmp = out + '.fp32.onnx'
torch.onnx.export(m, (x,), tmp, input_names=['image'], output_names=['scene', 'reflection'],
                  dynamic_axes={'image': {2: 'h', 3: 'w'}, 'scene': {2: 'h', 3: 'w'}, 'reflection': {2: 'h', 3: 'w'}},
                  opset_version=17, do_constant_folding=True, dynamo=False)
model = onnx.load(tmp)
g = model.graph
new_nodes = []
n = 0
for init in g.initializer:
    if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 64:
        arr = numpy_helper.to_array(init).astype(np.float16)
        name = init.name
        init.CopyFrom(numpy_helper.from_array(arr, name + '_f16'))
        new_nodes.append(helper.make_node('Cast', [name + '_f16'], [name], to=TensorProto.FLOAT, name='cast_' + str(n)))
        n += 1
for node in reversed(new_nodes):
    g.node.insert(0, node)
onnx.checker.check_model(model)
onnx.save(model, out)
import collections
print('ops', dict(collections.Counter(nd.op_type for nd in g.node)))
print('casts', n)
