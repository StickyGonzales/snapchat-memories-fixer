"""Pixel work for photos and sticker layers, on the CPU (numpy + Pillow) or the GPU (torch CUDA).

Images are float arrays shaped (height, width, channels) with values 0..1.
Both backends expose the same small set of operations, so the compositing code
in ``stickers.py`` is written once and runs on either.
"""
import io

import numpy as np
from PIL import Image


class CpuBackend:
    name = "cpu"

    # --- reading -----------------------------------------------------------------
    def decode_rgb(self, data):
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB")
            return np.asarray(im, dtype=np.float32) / 255.0

    def decode_rgba(self, data):
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGBA")
            return np.asarray(im, dtype=np.float32) / 255.0

    # --- geometry ----------------------------------------------------------------
    def resize(self, a, h, w):
        """Bilinear resize with anti-aliasing (Pillow's resampler, per channel)."""
        if a.shape[0] == h and a.shape[1] == w:
            return a
        chans = [np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c], dtype=np.float32)).resize((w, h), Image.BILINEAR))
                 for c in range(a.shape[2])]
        return np.stack(chans, axis=2)

    def rot90(self, a, k):
        return np.ascontiguousarray(np.rot90(a, k, axes=(0, 1))) if k % 4 else a

    def flip_lr(self, a):
        return np.ascontiguousarray(a[:, ::-1])

    def flip_ud(self, a):
        return np.ascontiguousarray(a[::-1])

    def transpose(self, a):
        return np.ascontiguousarray(a.swapaxes(0, 1))

    # --- arrays --------------------------------------------------------------------
    def zeros(self, h, w, c):
        return np.zeros((h, w, c), dtype=np.float32)

    def clamp01(self, a):
        return np.clip(a, 0.0, 1.0)

    def where_positive(self, a, num):
        """num / a where a > 0, else 0 (used to undo premultiplied alpha)."""
        out = np.zeros_like(num)
        np.divide(num, a, out=out, where=a > 1e-6)
        return out

    def to_uint8(self, a):
        return np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)

    def to_numpy(self, a):
        return np.asarray(a)

    # --- writing -------------------------------------------------------------------
    def encode_jpeg(self, u8, quality=95):
        buf = io.BytesIO()
        Image.fromarray(self.to_numpy(u8)).save(buf, "JPEG", quality=quality, subsampling="4:2:0")
        return buf.getvalue()


class GpuBackend(CpuBackend):
    name = "gpu"

    def __init__(self):
        try:
            import torch
            import torch.nn.functional as F
            import torchvision.io as tvio
        except ImportError as e:  # pragma: no cover - depends on the machine
            raise RuntimeError("--gpu needs PyTorch and torchvision with CUDA (see the README).") from e
        if not torch.cuda.is_available():  # pragma: no cover
            raise RuntimeError("--gpu: PyTorch cannot see a CUDA GPU.")
        self.torch, self.F, self.tvio = torch, F, tvio
        self.dev = torch.device("cuda")

    def _bytes(self, data):
        return self.torch.frombuffer(bytearray(data), dtype=self.torch.uint8)

    def _hwc(self, chw):
        t = chw.to(self.dev)
        if t.dtype == self.torch.uint16:
            t = t.float() / 65535.0
        else:
            t = t.float() / 255.0
        return t.permute(1, 2, 0).contiguous()

    def decode_rgb(self, data):
        tvio, mode = self.tvio, self.tvio.ImageReadMode.RGB
        if data[:2] == b"\xff\xd8":
            try:
                return self._hwc(tvio.decode_jpeg(self._bytes(data), mode=mode, device=self.dev))
            except RuntimeError:
                pass  # e.g. CMYK JPEG: decode below, then move to the GPU
        return self._hwc(tvio.decode_image(self._bytes(data), mode=mode))

    def decode_rgba(self, data):
        return self._hwc(self.tvio.decode_image(self._bytes(data), mode=self.tvio.ImageReadMode.RGB_ALPHA))

    def resize(self, a, h, w):
        if a.shape[0] == h and a.shape[1] == w:
            return a
        x = a.permute(2, 0, 1)[None]
        y = self.F.interpolate(x, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
        return y[0].permute(1, 2, 0).contiguous()

    def rot90(self, a, k):
        return self.torch.rot90(a, k, (0, 1)).contiguous() if k % 4 else a

    def flip_lr(self, a):
        return self.torch.flip(a, [1])

    def flip_ud(self, a):
        return self.torch.flip(a, [0])

    def transpose(self, a):
        return a.transpose(0, 1).contiguous()

    def zeros(self, h, w, c):
        return self.torch.zeros((h, w, c), dtype=self.torch.float32, device=self.dev)

    def clamp01(self, a):
        return a.clamp(0.0, 1.0)

    def where_positive(self, a, num):
        safe = self.torch.where(a > 1e-6, a, self.torch.ones_like(a))
        return self.torch.where(a > 1e-6, num / safe, self.torch.zeros_like(num))

    def to_uint8(self, a):
        return (a * 255.0).round().clamp(0, 255).to(self.torch.uint8)

    def to_numpy(self, a):
        if isinstance(a, np.ndarray):
            return a
        return a.cpu().numpy()

    def encode_jpeg(self, u8, quality=95):
        chw = u8.permute(2, 0, 1).contiguous()
        try:
            out = self.tvio.encode_jpeg(chw, quality=quality)  # runs on the GPU for CUDA tensors
        except RuntimeError:  # pragma: no cover - older torchvision without GPU encoding
            out = self.tvio.encode_jpeg(chw.cpu(), quality=quality)
        return bytes(out.cpu().numpy().tobytes())


def make_backend(gpu):
    return GpuBackend() if gpu else CpuBackend()


def apply_exif_orientation(bk, a, orientation):
    """Turn a decoded picture the way its EXIF Orientation tag says (values 1-8)."""
    o = orientation or 1
    if o == 2:
        return bk.flip_lr(a)
    if o == 3:
        return bk.rot90(a, 2)
    if o == 4:
        return bk.flip_ud(a)
    if o == 5:
        return bk.transpose(a)
    if o == 6:
        return bk.rot90(a, 3)
    if o == 7:
        return bk.rot90(bk.transpose(a), 2)
    if o == 8:
        return bk.rot90(a, 1)
    return a
