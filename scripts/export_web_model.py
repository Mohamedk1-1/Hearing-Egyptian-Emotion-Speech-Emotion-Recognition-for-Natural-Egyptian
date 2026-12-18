"""Export the model bundle for the browser version of the demo (GitHub Pages).

    python scripts/export_web_model.py --out frontend/build/web/model

Writes a quantised ONNX copy of model.pt, split into parts, plus manifest.json. The page downloads
the parts once, joins them and runs the model with onnxruntime-web, so no server is needed.

The graph takes one normalised waveform (1, samples) and returns the arousal and category
probabilities. Windows are scored one at a time, so no padding mask is needed.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch.nn.utils import parametrize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.inference import EmotionModel, egyptian_test_score

PART_BYTES = 40 * 1024 * 1024


class Web(torch.nn.Module):
    """P1 for a single unpadded window, with probabilities as output."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        net = self.net
        out = net.enc(x, output_hidden_states=net.layer_weights is not None)
        if net.layer_weights is None:
            h = out.last_hidden_state
        else:
            w = net.layer_weights.softmax(0)
            h = sum(w[i] * s for i, s in enumerate(out.hidden_states))
        z = h.mean(1)
        a = net.arousal(z).softmax(-1)
        return a, net.category(torch.cat([z, a], 1)).softmax(-1)


def export_onnx(net, path):
    net = net.eval()
    net.enc.config._attn_implementation = "eager"
    for m in net.modules():
        if parametrize.is_parametrized(m):
            for name in list(m.parametrizations):
                parametrize.remove_parametrizations(m, name)
    with torch.inference_mode():
        torch.onnx.export(
            Web(net), (torch.randn(1, 32000),), path, input_names=["x"], output_names=["arousal", "category"],
            dynamic_axes={"x": {1: "samples"}}, opset_version=17, dynamo=False,
        )


def quantise(src, dst, bits):
    """Quantise the linear layers to `bits` and store the remaining large weights as float16."""
    if bits == 8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(src, dst, op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8, per_channel=True)
        model = onnx.load(dst)
    else:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        q = MatMulNBitsQuantizer(onnx.load(src), block_size=32, is_symmetric=True, accuracy_level=4)
        q.process()
        model = q.model.model
    casts, kept = [], []
    for t in model.graph.initializer:
        if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 100_000:
            half = numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "_f16")
            casts.append(helper.make_node("Cast", [half.name], [t.name], to=TensorProto.FLOAT, name=t.name + "_cast"))
            t = half
        kept.append(t)
    nodes = casts + list(model.graph.node)
    del model.graph.initializer[:], model.graph.node[:]
    model.graph.initializer.extend(kept)
    model.graph.node.extend(nodes)
    onnx.save(model, dst)


def write_parts(path, model, out):
    os.makedirs(out, exist_ok=True)
    data = open(path, "rb").read()
    digest = hashlib.sha256(data).hexdigest()
    parts = []
    for i in range(0, len(data), PART_BYTES):
        name = f"{digest[:12]}.{i // PART_BYTES:02d}.bin"
        with open(os.path.join(out, name), "wb") as f:
            f.write(data[i : i + PART_BYTES])
        parts.append(name)
    info = {**model.info(), "max_seconds": 300, "device": "browser", "text_branch": False,
            "download_mb": round(len(data) / 1e6)}
    manifest = {
        "parts": parts, "bytes": len(data), "sha256": digest, "sample_rate": model.sr,
        "max_sec": model.config["max_sec"], "has_category": model.config["has_category"], "info": info,
    }
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default="models/emotion_bundle")
    ap.add_argument("--out", default="frontend/build/web/model")
    ap.add_argument("--bits", type=int, choices=[4, 8], default=8)
    args = ap.parse_args()
    model = EmotionModel(args.bundle, device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        full, small = os.path.join(tmp, "full.onnx"), os.path.join(tmp, "small.onnx")
        export_onnx(model.net, full)
        quantise(full, small, args.bits)
        m = write_parts(small, model, args.out)
    print(f"{args.out}: {m['bytes'] / 2**20:.0f} MB in {len(m['parts'])} parts")


if __name__ == "__main__":
    main()
