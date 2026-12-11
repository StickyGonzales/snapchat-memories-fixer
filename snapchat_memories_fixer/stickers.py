"""Burning a sticker layer (``-overlay.png``) onto its photo or video."""
import io
import os

import numpy as np
from PIL import Image

from . import meta
from .backend import apply_exif_orientation
from .geometry import plan, rotation_quarter_turns
from .video import encode_video, ensure_rotation, probe

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".gif", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".3gp", ".webm", ".mkv"}


def premultiply(bk, layer):
    a = layer[..., 3:4]
    rgb = layer[..., :3] * a
    if isinstance(layer, np.ndarray):
        return np.concatenate([rgb, a], axis=2)
    return bk.torch.cat([rgb, a], dim=2)


def layer_on_canvas(bk, layer, placement):
    """Stretch a straight-alpha RGBA layer over the canvas, resampling in premultiplied alpha
    (no dark fringes around the stickers). Returns the premultiplied layer."""
    return bk.resize(premultiply(bk, layer), placement.canvas_h, placement.canvas_w)


def composite(bk, base, layer, placement):
    """Picture (h, w, 3) + straight-alpha layer (any size, 4 channels) -> result on the canvas."""
    lp = layer_on_canvas(bk, layer, placement)
    if placement.mode == "bars":
        canvas = bk.zeros(placement.canvas_h, placement.canvas_w, 3)
        canvas[placement.y:placement.y + placement.h, placement.x:placement.x + placement.w] = base
    else:
        canvas = base
    a = lp[..., 3:4]
    return bk.clamp01(canvas * (1.0 - a) + lp[..., :3])


def image_header(path):
    """(width, height, exif orientation, format) without decoding the pixels."""
    with Image.open(path) as im:
        try:
            orientation = int(im.getexif().get(0x0112, 1) or 1)
        except Exception:
            orientation = 1
        return im.size[0], im.size[1], orientation, im.format


def displayed_size(w, h, orientation):
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


def plan_photo(main, overlay, limit):
    w, h, orientation, _ = image_header(main)
    w, h = displayed_size(w, h, orientation)
    lw, lh = image_header(overlay)[:2]
    return plan(w, h, lw, lh, limit)


def plan_video(info, overlay, limit):
    lw, lh = image_header(overlay)[:2]
    if rotation_quarter_turns(info.rotation) % 2:
        lw, lh = lh, lw
    return plan(info.width, info.height, lw, lh, limit, even=True)


def merge_photo(bk, main, overlay, dst, limit, workdir, exiftool=None):
    data = open(main, "rb").read()
    _, _, orientation, fmt = image_header(main)
    base = apply_exif_orientation(bk, bk.decode_rgb(data), orientation)
    layer = bk.decode_rgba(open(overlay, "rb").read())
    h, w = base.shape[0], base.shape[1]
    pl = plan(w, h, layer.shape[1], layer.shape[0], limit)
    out = bk.to_uint8(composite(bk, base, layer, pl))
    turned = orientation not in (None, 1)
    size = (pl.canvas_w, pl.canvas_h) if pl.changes_size else (None, None)
    if fmt == "PNG" or os.path.splitext(dst)[1].lower() == ".png":
        with Image.open(main) as src_im:
            info = {k: v for k, v in src_im.info.items() if k in ("icc_profile", "exif", "dpi")}
        buf = io.BytesIO()
        Image.fromarray(bk.to_numpy(out), "RGB").save(buf, "PNG", **info)
        new = buf.getvalue()
    else:
        new = bk.encode_jpeg(out, quality=95)
        new = meta.carry_jpeg_metadata(data, new, orientation=1 if turned else None, width=size[0], height=size[1])
    with open(dst, "wb") as f:
        f.write(new)
    note = ""
    if exiftool:
        exclude = ["ThumbnailImage", "PreviewImage"]
        if turned:
            exclude.append("Orientation")
        if pl.changes_size:
            exclude += ["ExifImageWidth", "ExifImageHeight"]
        ok, err = meta.exiftool_copy(exiftool, main, dst, workdir, exclude=exclude)
        if not ok:
            note = "exiftool: " + err[:150]
    meta.copy_file_times(main, dst)
    return pl, note


def write_layer_png(bk, layer, placement, quarter_turns, path):
    """Layer turned into the stored orientation and stretched over the canvas, saved as
    a straight-alpha PNG (ffmpeg's overlay blends straight alpha)."""
    if quarter_turns:
        layer = bk.rot90(layer, quarter_turns)
    lp = layer_on_canvas(bk, layer, placement)
    a = lp[..., 3:4]
    rgb = bk.where_positive(a, lp[..., :3])
    straight = rgb, a
    if isinstance(lp, np.ndarray):
        rgba = np.concatenate(straight, axis=2)
    else:
        rgba = bk.torch.cat(straight, dim=2)
    Image.fromarray(bk.to_numpy(bk.to_uint8(bk.clamp01(rgba))), "RGBA").save(path)


def merge_video(bk, tools, main, overlay, dst, limit, workdir, gpu, exiftool=None, info=None):
    info = info or probe(tools, main)
    pl = plan_video(info, overlay, limit)
    layer = bk.decode_rgba(open(overlay, "rb").read())
    png = os.path.join(str(workdir), "layer.png")
    write_layer_png(bk, layer, pl, rotation_quarter_turns(info.rotation), png)
    try:
        encode_video(tools, info, dst, gpu, placement=pl, layer_png=png)
    finally:
        os.remove(png)
    note = finish_video(tools, main, dst, info.rotation, workdir, exiftool)
    return pl, note


def reencode_plain(tools, info, dst, workdir, gpu):
    """Re-encode a piece without a layer, with the same settings as merge_video (for joining)."""
    encode_video(tools, info, dst, gpu)
    ensure_rotation(tools, dst, info.rotation, workdir)


def finish_video(tools, src, dst, rotation, workdir, exiftool=None):
    """Restore the rotation tag, copy metadata and file dates. Returns a note ('' when all fine)."""
    notes = []
    if exiftool:
        ok, err = meta.exiftool_copy(exiftool, src, dst, workdir, exclude=["Rotation"])
        if not ok:
            notes.append("exiftool: " + err[:150])
    if not ensure_rotation(tools, dst, rotation, workdir, exiftool):
        notes.append("could not restore rotation %d" % rotation)
    meta.copy_file_times(src, dst)
    return "; ".join(notes)
