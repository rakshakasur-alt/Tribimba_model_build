"""Make models/depth_anything_3_small* from the published weights (only to update them; the app downloads the result, see cutout.fetch).

    python tools/export_depth.py <Depth-Anything-3 code> <folder with config.json and model.safetensors> <output folder>

Needs its own environment: torch 2.6, torchvision, onnx, onnxruntime, omegaconf, safetensors, einops. Made with commit
3d835ec1a5802d64a8b8b15f817a1ab54809bfe4 of github.com/ByteDance-Seed/Depth-Anything-3 and huggingface.co/depth-anything/DA3-SMALL.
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


out.mkdir(exist_ok=True)
blob, places, data = bytearray(), {}, "depth_anything_3_small.onnx_data"
checks = []
for side in (504, 392):
    torch.manual_seed(0)
    x, pose = torch.randn(1, 4, 3, side, side), torch.randn(1, 4, 9) * 0.3
    file = out / f"depth_anything_3_small_{side}.onnx"
    with torch.no_grad():
        want = Known(side)(x, pose)[0].numpy()
        torch.onnx.export(Known(side), (x, pose), str(file), input_names=["photos", "pose"], output_names=["depth", "conf"], opset_version=17, dynamo=False)
    checks.append((file, x.numpy(), pose.numpy(), want))
    model = onnx.load(file)
    g, casts, kept = model.graph, [], []
    for node in [n for n in g.node if n.op_type == "Constant" and n.attribute[0].name == "value" and np.prod(n.attribute[0].t.dims) >= 1024]:
        t = TensorProto()
        t.CopyFrom(node.attribute[0].t)
        t.name = node.output[0]
        g.initializer.append(t)
        g.node.remove(node)
    for t in g.initializer:  # large ones go into the shared file in 16 bits, and are turned back when the model is loaded
        a = numpy_helper.to_array(t)
        if a.dtype != np.float32 or a.size < 1024:
            kept.append(t)
            continue
        raw = a.astype(np.float16).tobytes()
        key = hashlib.sha256(raw).digest()
        if key not in places:
            blob += bytes(-len(blob) % 64)
            places[key] = len(blob)
            blob += raw
        small = TensorProto(name=t.name + "_h", data_type=TensorProto.FLOAT16, dims=a.shape, data_location=TensorProto.EXTERNAL)
        for k, v in (("location", data), ("offset", places[key]), ("length", len(raw))):
            small.external_data.add(key=k, value=str(v))
        kept.append(small)
        casts.append(helper.make_node("Cast", [small.name], [t.name], to=TensorProto.FLOAT))
    nodes = list(g.node)
    del g.initializer[:], g.node[:]
    g.initializer.extend(kept)
    g.node.extend(casts + nodes)
    file.write_bytes(model.SerializeToString())
(out / data).write_bytes(blob)
for file, x, pose, want in checks:
    got = onnxruntime.InferenceSession(str(file), providers=["CPUExecutionProvider"]).run(["depth"], {"photos": x, "pose": pose})[0]
    print(file.name, "largest relative difference", float(np.abs(got / want - 1).max()), hashlib.sha256(file.read_bytes()).hexdigest())
print(data, len(blob) // 10**6, "MB", hashlib.sha256(blob).hexdigest())
