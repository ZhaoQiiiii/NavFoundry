"""Use ViPE's official CLI; disable incompatible optional FlashAttention only.

The shared base environment contains a CUDA-13 FlashAttention binary, while
this isolated ViPE environment uses torch/CUDA 12.8. PyTorch SDPA remains enabled.
No inference outputs or geometry code are replaced.
"""
import runpy
import sys
from pathlib import Path

# The adapter named vipe.py must not shadow the installed official vipe package.
_adapter_dir=Path(__file__).resolve().parent
sys.path[:]=[entry for entry in sys.path if Path(entry or '.').resolve()!=_adapter_dir]
import os
import socket

sys.modules["flash_attn"] = None
sys.modules["flash_attn_2_cuda"] = None
socket.setdefaulttimeout(30)
if os.environ.get("HF_HUB_OFFLINE") == "1":
    import torch.hub
    import gdown
    def offline_download(*args, **kwargs):
        raise RuntimeError("required_weight_not_staged_offline")
    torch.hub.download_url_to_file = offline_download
    gdown.download = offline_download
runpy.run_module("vipe.cli.main", run_name="__main__")
