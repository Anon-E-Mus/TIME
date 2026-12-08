"""Diagnostic: does tsfm_public's TinyTimeMixerForPrediction load every weight of ibm-research/ttm-r3?
Prints the parameter counts (model vs checkpoint file) and the missing / unexpected state-dict keys that
from_pretrained reports.  Missing keys = randomly initialised weights = garbage forecasts.
"""
import json
import os
import sys

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

REPO = sys.argv[1] if len(sys.argv) > 1 else "ibm-research/ttm-r3"

model, info = TinyTimeMixerForPrediction.from_pretrained(REPO, output_loading_info=True)
n_model = sum(p.numel() for p in model.parameters())

path = hf_hub_download(REPO, "model.safetensors")
n_ckpt = 0
ckpt_keys = []
with safe_open(path, framework="pt") as f:
    for k in f.keys():
        ckpt_keys.append(k)
        n_ckpt += f.get_tensor(k).numel()

print(f"repo                         : {REPO}")
print(f"parameters in instantiated model : {n_model:,}")
print(f"parameters in checkpoint file    : {n_ckpt:,}   ({len(ckpt_keys)} tensors)")
for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
    v = info.get(name, [])
    print(f"\n{name}: {len(v)}")
    for item in list(v)[:25]:
        print("   ", item)
    if len(v) > 25:
        print(f"    ... (+{len(v) - 25} more)")
print("\nconfig.json keys that differ in meaning from the code are listed in the checkpoint's config; first 12 checkpoint tensor names:")
for k in ckpt_keys[:12]:
    print("   ", k)
