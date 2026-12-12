"""float64 reference audio must reach every tensor.to(device) call as float32.

MPS rejects float64 at the transfer itself, so engine.py has to cast before
upstream moves the data. This runs on CPU: it records the dtype of every
floating tensor moved with .to(device) while the s3 tokenizer and voice
encoder process float64 input.

Run: python -m pytest tests/test_float32_cast.py   (or python tests/test_float32_cast.py)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import engine  # noqa: E402,F401  (applies the float32 patches)
from chatterbox.models.s3tokenizer import S3Tokenizer  # noqa: E402
from chatterbox.models.voice_encoder import VoiceEncoder  # noqa: E402


def _device_transfer_dtypes(fn):
    seen = []
    upstream_to = torch.Tensor.to

    def spy_to(self, *args, **kwargs):
        device = kwargs.get("device")
        dtype = kwargs.get("dtype")
        for arg in args:
            if isinstance(arg, (str, torch.device)):
                device = arg
            elif isinstance(arg, torch.dtype):
                dtype = arg
        if device is not None and self.is_floating_point():
            seen.append(dtype or self.dtype)
        return upstream_to(self, *args, **kwargs)

    torch.Tensor.to = spy_to
    try:
        fn()
    finally:
        torch.Tensor.to = upstream_to
    return set(seen)


def _float64_wav():
    rng = np.random.default_rng(0)
    return rng.standard_normal(16000 * 3) * 0.1


def test_s3_tokenizer_moves_float32():
    tokenizer = S3Tokenizer().eval()
    dtypes = _device_transfer_dtypes(lambda: tokenizer.forward([_float64_wav()]))
    assert dtypes == {torch.float32}


def test_voice_encoder_moves_float32():
    encoder = VoiceEncoder().eval()
    dtypes = _device_transfer_dtypes(
        lambda: encoder.embeds_from_wavs([_float64_wav()], sample_rate=16000)
    )
    assert dtypes == {torch.float32}


if __name__ == "__main__":
    test_s3_tokenizer_moves_float32()
    test_voice_encoder_moves_float32()
    print("OK: float64 input reaches every .to(device) call as float32")
