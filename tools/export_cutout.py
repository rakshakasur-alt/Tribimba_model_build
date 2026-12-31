"""Make models/sam21_tiny_896_* from the published weights (only to update them; the app downloads the result, see cutout.fetch).

    python tools/export_cutout.py <folder with config.json and model.safetensors> <output folder>

Needs its own environment: torch 2.6, transformers 4.57.1, onnx, onnxruntime. Made with huggingface.co/facebook/sam2.1-hiera-tiny,
commit de431c4043854a71d8101e17995dfe596bf101a5.

It looks at 896 pixels, not at the 1024 it was trained with: its windows of 14 x 14 spots then fit without any filling. That and weights of
8 bits take 1.6 seconds per photo on two cores instead of 3.9; its outlines agree with those of the original to 98 to 99.5 %.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import Sam2Config, Sam2Model

SIDE = 896  # cutout.SIDE
weights, out = map(Path, sys.argv[1:3])
c = Sam2Config.from_pretrained(weights)
c.vision_config.backbone_config.image_size = [SIDE, SIDE]
c.vision_config.backbone_feature_sizes = [[SIDE // s, SIDE // s] for s in (4, 8, 16)]
c.prompt_encoder_config.image_size = SIDE
net = Sam2Model.from_pretrained(weights, config=c, attn_implementation="eager").eval()


def without_ifs(file: Path, given: dict) -> None:
    """Put the answers of the model's fixed "if" questions into the file: ONNX Runtime 1.24.4 works them out at every start and goes on
    reading memory it gave back. On Linux, one start in four gave garbage (tests/test_cutout.py: ..._reads_no_memory_it_gave_back)."""
    m = onnx.load(file)
    g = m.graph
    ifs = [n for n in g.node if n.op_type == "If"]
    names = [n.output[0] for n in ifs]
    asks = onnx.load(file)
    asks.graph.output.extend(onnx.ValueInfoProto(name=n) for n in names)
    o = onnxruntime.SessionOptions()
    o.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL  # the fault is in the others
    answers = onnxruntime.InferenceSession(asks.SerializeToString(), o, providers=["CPUExecutionProvider"]).run(names, given)
    for n, name, a in zip(ifs, names, answers):
        g.node.remove(n)
        g.initializer.append(onnx.numpy_helper.from_array(a, name))
    shapes = [v for v in g.value_info if v.name not in names]
    del g.value_info[:]
    g.value_info.extend(shapes)
    onnx.checker.check_model(m)
    onnx.save(m, file)


class Look(torch.nn.Module):
    """The slow part, once per photo."""

    def __init__(self):
        super().__init__()
        self.net = net

    def forward(self, photo):
        return tuple(self.net.get_image_embeddings(photo))


class Cut(torch.nn.Module):
    """Where is the item with this box and these points?"""

    def __init__(self):
        super().__init__()
        self.net = net

    def forward(self, points, labels, boxes, *seen):
        found = self.net(input_points=points, input_labels=labels, input_boxes=boxes, image_embeddings=list(seen), multimask_output=True)
        return found.iou_scores, found.pred_masks


out.mkdir(exist_ok=True)
encoder, decoder, whole = out / f"sam21_tiny_{SIDE}_encoder_2.onnx", out / f"sam21_tiny_{SIDE}_decoder.onnx", out / "whole.onnx"
torch.manual_seed(0)
photo, points, labels, boxes = torch.randn(1, 3, SIDE, SIDE), torch.rand(1, 1, 4, 2) * SIDE, torch.ones(1, 1, 4, dtype=torch.long), torch.tensor([[[0.1, 0.2, 0.8, 0.9]]]) * SIDE
seen = [f"image_embeddings.{i}" for i in range(3)]
with torch.no_grad():
    want = Look()(photo)
    torch.onnx.export(Look(), (photo,), str(whole), input_names=["pixel_values"], output_names=seen, opset_version=17, dynamo=False)
    torch.onnx.export(Cut(), (points, labels, boxes, *want), str(decoder), input_names=["input_points", "input_labels", "input_boxes", *seen],
                      output_names=["iou_scores", "pred_masks"], opset_version=17, dynamo=False, dynamic_axes={"input_points": {2: "n"}, "input_labels": {2: "n"}})
# reduce_range: 7 bits, or processors without VNNI (most cheap ones) lose the largest sums
quantize_dynamic(whole, encoder, op_types_to_quantize=["MatMul"], per_channel=True, reduce_range=True, weight_type=QuantType.QInt8,
                 extra_options={"MatMulConstBOnly": True, "DefaultTensorType": 1})
whole.unlink()
without_ifs(encoder, {"pixel_values": photo.numpy()})
got = onnxruntime.InferenceSession(str(encoder), providers=["CPUExecutionProvider"]).run(None, {"pixel_values": photo.numpy()})
print("middle difference, as a share of the usual value:", [round(float(np.abs(a - b.numpy()).mean() / b.abs().mean()), 3) for a, b in zip(got, want)])
for f in (encoder, decoder):
    print(f.name, f.stat().st_size // 10**6, "MB", hashlib.sha256(f.read_bytes()).hexdigest())
