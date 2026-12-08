"""Diagnostic: does the TTM-R3 checkpoint contain any cross-channel (channel-mixing) weights, and does the model behave
channel-independently when it is given 10 channels?

1. lists checkpoint tensors whose name mentions channel mixing / fcm / exogenous
2. loads the decomposed model with num_input_channels=1 and with 10, and checks that the forecast of channel 0 does not
   change when the other 9 channels are replaced by random data (channel-independence test)
"""
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from tsfm_public.models.tinytimemixer import TinyTimeMixerConfig, TinyTimeMixerForDecomposedPrediction

REPO = sys.argv[1] if len(sys.argv) > 1 else "ibm-research/ttm-r3"
path = hf_hub_download(REPO, "model.safetensors")
with safe_open(path, framework="pt") as f:
    keys = list(f.keys())
hits = [k for k in keys if any(s in k.lower() for s in ("fcm", "channel", "exog", "mix_channel"))]
print(f"checkpoint tensors: {len(keys)}; names mentioning fcm / channel / exog: {len(hits)}")
for k in hits[:15]:
    print("   ", k)

cfg = TinyTimeMixerConfig.from_pretrained(REPO)
print(f"\nconfig: mode={cfg.mode} decoder_mode={cfg.decoder_mode} enable_forecast_channel_mixing={cfg.enable_forecast_channel_mixing} "
      f"exogenous_channel_indices={cfg.exogenous_channel_indices} num_input_channels={cfg.num_input_channels}")

torch.manual_seed(0)
L = cfg.context_length
m10, info = TinyTimeMixerForDecomposedPrediction.from_pretrained(REPO, num_input_channels=10, output_loading_info=True)
m10.eval()
print(f"\nloaded with num_input_channels=10: missing={len(info.get('missing_keys', []))} unexpected={len(info.get('unexpected_keys', []))}")
x = torch.randn(2, L, 10).cumsum(1)
x2 = x.clone()
x2[:, :, 1:] = torch.randn(2, L, 9).cumsum(1)       # replace the other 9 channels
with torch.no_grad():
    a = m10(past_values=x, return_loss=False).quantile_outputs[:, 4, :, 0]
    b = m10(past_values=x2, return_loss=False).quantile_outputs[:, 4, :, 0]
print(f"channel-0 median forecast, other channels changed: max abs diff = {float((a - b).abs().max()):.3e}  (0 => channels do not interact)")
