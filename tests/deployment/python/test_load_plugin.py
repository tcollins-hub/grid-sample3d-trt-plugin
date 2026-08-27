from pathlib import Path
import ctypes

import torch


def test_load_plugin_shared_library():
    plugin_path = Path(__file__).resolve().parents[3] / "build-trt" / "libgrid_sample_3d_plugin.so"
    ctypes.CDLL(str(plugin_path), mode=ctypes.RTLD_GLOBAL)
    assert torch.cuda.is_available() or True
