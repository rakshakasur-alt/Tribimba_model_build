"""Make models/depth_anything_3_small_392_8bit.onnx from the published weights (only to update it; the app downloads the result, see cutout.fetch).

    python tools/export_depth.py <Depth-Anything-3 code> <folder with config.json and model.safetensors> <output folder>

Needs its own environment: torch 2.6, torchvision, onnx, onnxruntime, omegaconf, safetensors, einops. Made with commit
3d835ec1a5802d64a8b8b15f817a1ab54809bfe4 of github.com/ByteDance-Seed/Depth-Anything-3 and huggingface.co/depth-anything/DA3-SMALL.

Its weights are stored in 8 bits: a quarter faster on two cores, half the size, and models as true as before.
"""

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from slices import attention  # next to this file

code, weights, out = map(Path, sys.argv[1:4])
sys.path.insert(0, str(code / "src"))
for name in ("moviepy", "moviepy.editor", "evo", "evo.core", "evo.core.trajectory", "pycolmap", "e3nn", "e3nn.o3", "gsplat"):  # not used by this model
    sys.modules.setdefault(name, types.ModuleType(name))

import depth_anything_3.model.dualdpt as dualdpt  # noqa: E402
from depth_anything_3.cfg import create_object  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

# what ONNX can't express: position tables become constants, cartesian_prod its equivalent
table = dualdpt.position_grid_to_embed
dualdpt.position_grid_to_embed = lambda pe, c: torch.from_numpy(table(torch.from_numpy(pe.numpy().copy()), c).numpy().copy())
torch.cartesian_prod = lambda a, b: torch.stack([a[:, None].expand(-1, len(b)).reshape(-1), b[None].expand(len(a), -1).reshape(-1)], 1)

net = create_object(OmegaConf.create(json.loads((weights / "config.json").read_text())["config"])).eval()
state = {k.removeprefix("model."): v for k, v in load_file(weights / "model.safetensors").items()}
print("not in the file:", net.load_state_dict(state, strict=False).missing_keys)


class Known(torch.nn.Module):
    """Photos and their cameras in, depths and confidences out."""

    def __init__(self, side):
        super().__init__()
        self.net, self.side = net, side

    def forward(self, photos, pose):
        e = self.net.cam_enc
        token = e.trunk_norm(e.trunk(e.token_norm(e.pose_branch(pose))))
        seen, _ = self.net.backbone(photos, cam_token=token, export_feat_layers=[], ref_view_strategy="first")
        found = self.net.head(seen, self.side, self.side, patch_start_idx=0, chunk_size=None)
        return found["depth"], found["depth_conf"]


SIDE = 392  # depth.LOOKS
ACROSS = 5, 7, 9, 11  # the layers that compare all 4 photos; the others look at one at a time
out.mkdir(exist_ok=True)
file, whole = out / f"depth_anything_3_small_{SIDE}_8bit.onnx", out / "whole.onnx"
torch.manual_seed(0)
x, pose = torch.randn(1, 4, 3, SIDE, SIDE), torch.randn(1, 4, 9) * 0.3
with torch.no_grad():
    want = Known(SIDE)(x, pose)[0].numpy()
    torch.onnx.export(Known(SIDE), (x, pose), str(whole), input_names=["photos", "pose"], output_names=["depth", "conf"], opset_version=17, dynamo=False)
model = onnx.load(whole)
g = model.graph
for node in [n for n in g.node if n.op_type == "Constant" and n.attribute[0].name == "value" and np.prod(n.attribute[0].t.dims) >= 1024]:
    g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(node.attribute[0].t), node.output[0]))
    g.node.remove(node)
for name in [n.name for n in g.node if n.op_type == "Softmax" and n.name.startswith("/backbone")]:
    attention(g, name, ((SIDE // 14) ** 2 + 1) * (4 if int(name.split(".")[1].split("/")[0]) in ACROSS else 1))
onnx.save(model, whole)
# reduce_range: 7 bits, or processors without VNNI (most cheap ones) lose the largest sums
quantize_dynamic(whole, file, op_types_to_quantize=["MatMul"], per_channel=True, reduce_range=True, weight_type=QuantType.QInt8,
                 extra_options={"MatMulConstBOnly": True, "DefaultTensorType": 1})
whole.unlink()
model = onnx.load(file)
g = model.graph
kept, casts = [], []
for t in g.initializer:  # the other large ones in 16 bits, turned back when the model is loaded
    a = numpy_helper.to_array(t)
    if a.dtype == np.float32 and a.size >= 1024:
        kept.append(numpy_helper.from_array(a.astype(np.float16), t.name + "_h"))
        casts.append(helper.make_node("Cast", [t.name + "_h"], [t.name], to=TensorProto.FLOAT))
    else:
        kept.append(t)
nodes = list(g.node)
del g.initializer[:], g.node[:]
g.initializer.extend(kept)
g.node.extend(casts + nodes)
onnx.save(model, file)
got = onnxruntime.InferenceSession(str(file), providers=["CPUExecutionProvider"]).run(["depth"], {"photos": x.numpy(), "pose": pose.numpy()})[0]
print("middle difference, as a share:", round(float(np.median(np.abs(got / want - 1))), 4))
print(file.name, file.stat().st_size // 10**6, "MB", hashlib.sha256(file.read_bytes()).hexdigest())
