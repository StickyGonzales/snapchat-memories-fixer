"""Synthetic test data. Nothing here comes from a real export.

Set SMF_TEST_BACKEND=gpu to run every test through the GPU path (needs CUDA).
"""
import hashlib
import io
import os
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from snapchat_memories_fixer.backend import make_backend
from snapchat_memories_fixer.cli import main as cli_main

GPU = os.environ.get("SMF_TEST_BACKEND", "cpu").lower() == "gpu"
FLAGS = 0x08000000 if os.name == "nt" else 0

if not shutil.which("ffmpeg"):  # pragma: no cover
    pytest.skip("ffmpeg is required for the tests", allow_module_level=True)


def sh(args):
    r = subprocess.run([str(a) for a in args], stdin=subprocess.DEVNULL, capture_output=True, creationflags=FLAGS)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-800:]
    return r.stdout


@pytest.fixture(scope="session")
def bk():
    return make_backend(GPU)


# ------------------------------------------------------------------------- images

def gradient(w, h):
    x = np.linspace(0.1, 0.9, w, dtype=np.float32)[None, :].repeat(h, 0)
    y = np.linspace(0.1, 0.9, h, dtype=np.float32)[:, None].repeat(w, 1)
    return np.stack([x, y, np.full_like(x, 0.5)], axis=2)


def exif_app1(date="2020:05:01 12:34:56"):
    ex = Image.Exif()
    ex[0x0132] = date  # DateTime
    data = ex.tobytes()
    if not data.startswith(b"Exif"):
        data = b"Exif\x00\x00" + data
    return b"\xff\xe1" + (len(data) + 2).to_bytes(2, "big") + data


def write_jpeg(bk, path, arr, with_exif=True):
    u8 = np.clip(np.rint(arr * 255), 0, 255).astype(np.uint8)
    if GPU:
        import torch
        data = bk.encode_jpeg(torch.from_numpy(u8).cuda())
    else:
        buf = io.BytesIO()
        Image.fromarray(u8, "RGB").save(buf, "JPEG", quality=95)
        data = buf.getvalue()
    if with_exif:
        data = data[:2] + exif_app1() + data[2:]
    with open(path, "wb") as f:
        f.write(data)


def write_layer(path, w, h, boxes):
    """Transparent RGBA layer with boxes: (x0, y0, x1, y1) as fractions, (r, g, b, a) 0..1."""
    a = np.zeros((h, w, 4), dtype=np.float32)
    for (x0, y0, x1, y1), rgba in boxes:
        a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = rgba
    Image.fromarray(np.clip(np.rint(a * 255), 0, 255).astype(np.uint8), "RGBA").save(path)


def read_rgb(bk, path):
    return bk.to_numpy(bk.decode_rgb(open(path, "rb").read())).astype(np.float32)


# ------------------------------------------------------------------------- videos

def video_encoder():
    return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"] if GPU else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]


def make_video(path, source, start_frame, end_frame, fps=15, size="180x320", audio=True, rotation=None, vfr=False):
    """Encode frames [start_frame, end_frame) of a lavfi test source into a small MP4.
    vfr=True gives uneven frame times, like many phone videos."""
    t0, t1 = start_frame / fps, end_frame / fps
    args = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "%s=size=%s:rate=%d" % (source, size, fps)]
    if audio:
        args += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100"]
    setpts = "(N/%d+0.02*mod(N\\,3))/TB" % fps if vfr else "PTS-STARTPTS"
    args += ["-vf", "trim=start_frame=%d:end_frame=%d,setpts=%s" % (start_frame, end_frame, setpts)]
    if audio:
        args += ["-af", "atrim=start=%f:end=%f,asetpts=PTS-STARTPTS" % (t0, t1), "-c:a", "aac", "-b:a", "96k"]
    args += video_encoder() + ["-pix_fmt", "yuv420p", "-g", "30", "-movflags", "+faststart"]
    if vfr:
        args += ["-fps_mode", "passthrough", "-enc_time_base:v", "-1", "-video_track_timescale", "90000"]
    if not audio:
        args += ["-an"]
    tmp = path + ".tmp.mp4" if rotation else path
    sh(args + [tmp])
    if rotation:
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-display_rotation:v:0", str(rotation), "-i", tmp,
                            "-c", "copy", path], capture_output=True, creationflags=FLAGS)
        if r.returncode != 0:  # older ffmpeg: rotate tag counts clockwise
            sh(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", tmp, "-c", "copy",
                "-metadata:s:v:0", "rotate=%d" % ((-rotation) % 360), path])
        os.remove(tmp)


def frame_at(path, t, w, h, autorotate=True):
    """One decoded frame as float RGB (h, w, 3)."""
    args = ["ffmpeg", "-nostdin", "-v", "error"] + (["-hwaccel", "cuda"] if GPU else [])
    if not autorotate:
        args += ["-noautorotate"]
    args += ["-ss", str(t), "-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = sh(args)
    return np.frombuffer(raw[:w * h * 3], dtype=np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0


def ffprobe_json(path):
    import json
    return json.loads(sh(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration:stream=codec_type,width,height,time_base,nb_read_packets:stream_side_data=rotation",
                          "-count_packets", "-of", "json", path]))


# ------------------------------------------------------------------------- running the tool

def run_tool(export, out, *extra):
    args = [str(export), str(out)] + list(extra)
    if GPU:
        args.append("--gpu")
    return cli_main(args)


def read_report(out):
    import csv
    with open(os.path.join(str(out), "report.csv"), encoding="utf-8-sig") as f:
        return {r["input_file"]: r for r in csv.DictReader(f)}


def tree_hash(root):
    h = {}
    for dp, _, fs in os.walk(str(root)):
        for f in fs:
            p = os.path.join(dp, f)
            st = os.stat(p)
            h[os.path.relpath(p, str(root))] = (hashlib.sha256(open(p, "rb").read()).hexdigest(), st.st_mtime_ns)
    return h
