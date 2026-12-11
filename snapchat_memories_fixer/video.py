"""Video helpers: probing, seam fingerprints, burning a layer in, joining pieces."""
import json
import os
from dataclasses import dataclass

import numpy as np

from .geometry import normalize_rotation
from .proc import run

# Fingerprint: the frame is scaled to 64x128 gray, then averaged down to 32x32.
FP_W, FP_H = 64, 128
#: A seam frame whose 32x32 fingerprint varies less than this (0-255 scale) is
#: treated as flat or black and never used to join.
FLAT_STD = 4.0


@dataclass
class VideoInfo:
    path: str
    duration: float
    vcodec: str
    width: int
    height: int
    pix_fmt: str
    rotation: int
    color_space: str
    has_audio: bool
    color_range: str = ""
    acodec: str = ""
    sample_rate: str = ""
    channels: int = 0

    def join_key(self):
        """Pieces of one video share all of these."""
        return (self.vcodec, self.width, self.height, self.pix_fmt, self.rotation,
                self.has_audio, self.acodec, self.sample_rate, self.channels)


class ProbeError(RuntimeError):
    pass


def probe(tools, path):
    r = run([tools.ffprobe, "-v", "error", "-show_entries",
             "format=duration:stream=index,codec_type,codec_name,width,height,pix_fmt,color_space,color_range,"
             "sample_rate,channels,duration:stream_side_data=rotation:stream_tags=rotate",
             "-of", "json", path], text=True)
    try:
        data = json.loads(r.stdout or "{}")
    except ValueError:
        data = {}
    streams = data.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise ProbeError("no video stream (%s)" % (r.stderr or "").strip()[:200])
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    rotation = 0
    for sd in v.get("side_data_list") or []:
        if "rotation" in sd:
            rotation = normalize_rotation(sd["rotation"])
    if not rotation and (v.get("tags") or {}).get("rotate"):
        rotation = normalize_rotation(-float(v["tags"]["rotate"]))  # old ffmpeg: clockwise
    dur = (data.get("format") or {}).get("duration") or v.get("duration") or 0
    return VideoInfo(
        path=str(path), duration=float(dur), vcodec=v.get("codec_name", ""),
        width=int(v.get("width") or 0), height=int(v.get("height") or 0), pix_fmt=v.get("pix_fmt", ""),
        rotation=rotation, color_space=v.get("color_space", "") or "", has_audio=a is not None,
        color_range=v.get("color_range", "") or "",
        acodec=(a or {}).get("codec_name", ""), sample_rate=str((a or {}).get("sample_rate", "")),
        channels=int((a or {}).get("channels") or 0))


def count_packets(tools, path):
    """Packets per stream type, e.g. {'video': 300, 'audio': 470}."""
    r = run([tools.ffprobe, "-v", "error", "-count_packets", "-show_entries",
             "stream=codec_type,nb_read_packets", "-of", "json", path], text=True)
    out = {}
    try:
        for s in json.loads(r.stdout).get("streams", []):
            t = s.get("codec_type")
            out[t] = out.get(t, 0) + int(s.get("nb_read_packets") or 0)
    except (ValueError, TypeError):
        pass
    return out


# ----------------------------------------------------------------------------------- fingerprints


def _gpu_scale_chain(w, h):
    """scale_cuda steps that roughly halve the frame each time, so bilinear sampling
    averages neighbouring pixels instead of skipping them."""
    steps = []
    while True:
        nw = max(2, (w // 2) // 2 * 2) if w // 2 >= FP_W * 1.5 else w
        nh = max(2, (h // 2) // 2 * 2) if h // 2 >= FP_H * 1.5 else h
        if (nw, nh) == (w, h):
            break
        steps.append("scale_cuda=w=%d:h=%d:interp_algo=bilinear" % (nw, nh))
        w, h = nw, nh
    steps.append("scale_cuda=w=%d:h=%d:interp_algo=bilinear:format=nv12" % (FP_W, FP_H))
    return steps


def fingerprint_from_gray(gray):
    """64x128 gray frame (uint8, 128 rows) -> (unit vector or None if flat, spread)."""
    g = gray.astype(np.float32).reshape(FP_H // 4, 4, FP_W // 2, 2).mean(axis=(1, 3))  # 32x32
    v = g.flatten()
    spread = float(v.std())
    if spread < FLAT_STD:
        return None, spread
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-9), spread


def edge_fingerprint(tools, info, last, gpu):
    """Fingerprint of the first (last=False) or the last (last=True) frame, in stored orientation.

    Returns a unit vector, or a short reason why the frame cannot be used.
    The last frame is found by decoding the whole piece: seeking close to the end
    can start on a frame that does not decode cleanly and give a wrong picture.
    """
    args = [tools.ffmpeg, "-nostdin", "-v", "error"]
    if gpu:
        args += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    args += ["-noautorotate", "-i", info.path, "-map", "0:v:0", "-an", "-sn", "-dn"]
    if not last:
        args += ["-frames:v", "1"]
    if gpu:
        vf = ",".join(_gpu_scale_chain(info.width, info.height) + ["hwdownload", "format=nv12"])
        fsize = FP_W * FP_H * 3 // 2
    else:
        vf = "scale=%d:%d:flags=area,format=gray" % (FP_W, FP_H)
        fsize = FP_W * FP_H
    args += ["-vf", vf, "-f", "rawvideo", "-"]
    out = run(args).stdout
    if len(out) < fsize:
        return "%s frame unreadable" % ("last" if last else "first")
    start = (len(out) // fsize - 1) * fsize if last else 0
    gray = np.frombuffer(out[start:start + FP_W * FP_H], dtype=np.uint8).reshape(FP_H, FP_W)
    vec, _ = fingerprint_from_gray(gray)
    if vec is None:
        return "%s frame black or flat" % ("last" if last else "first")
    return vec


# ----------------------------------------------------------------------------------- encoding


def _color_matrix(info):
    cs = (info.color_space or "").lower()
    if cs in ("bt470bg", "smpte170m", "bt601"):
        return "bt601"
    if cs == "bt709":
        return "bt709"
    return "bt709" if max(info.width, info.height) >= 1280 else "bt601"


def encode_video(tools, info, dst, gpu, placement=None, layer_png=None):
    """Re-encode a video, optionally padding it (bars) and burning a still RGBA layer in.

    Frames are processed as stored (no auto-rotation); the display rotation is
    restored afterwards by :func:`ensure_rotation`. Audio is copied as it is.
    """
    w, h = info.width, info.height
    cw, ch = (placement.canvas_w, placement.canvas_h) if placement else (w, h)
    bars = placement is not None and placement.mode == "bars"
    args = [tools.ffmpeg, "-nostdin", "-v", "error", "-y"]
    if gpu:
        args += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    args += ["-noautorotate", "-i", info.path]
    if layer_png:
        args += ["-i", layer_png]
    # Convert the RGBA layer with the video's own colour matrix and range, and tag it the same way
    # (newer ffmpeg refuses to overlay frames whose colour tags differ).
    full = info.color_range == "pc" or info.pix_fmt.startswith("yuvj")
    layer = ("[1:v]scale=out_color_matrix=%s:out_range=%s,format=yuva420p,setparams=range=%s:colorspace=%s"
             % (_color_matrix(info), "pc" if full else "tv", info.color_range or "unknown", info.color_space or "unknown"))
    if gpu:
        main = "[0:v]scale_cuda=format=yuv420p"
        if bars:
            if tools.has_filter("pad_cuda"):
                main += ",pad_cuda=w=%d:h=%d:x=%d:y=%d" % (cw, ch, placement.x, placement.y)
            else:  # older ffmpeg: pad in system memory, then back to the GPU
                main += ",hwdownload,format=yuv420p,pad=%d:%d:%d:%d:black,hwupload_cuda" % (cw, ch, placement.x, placement.y)
        if layer_png:
            fc = ("%s,hwupload_cuda[o];%s[m];[m][o]overlay_cuda=x=0:y=0:eof_action=repeat,"
                  "hwdownload,format=yuv420p,crop=%d:%d:0:0[v]" % (layer, main, cw, ch))
        else:
            fc = "%s,hwdownload,format=yuv420p,crop=%d:%d:0:0[v]" % (main, cw, ch)
        venc = ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "18", "-b:v", "0",
                "-bf", "0", "-profile:v", "high"]
    else:
        main = "[0:v]format=yuv420p"
        if bars:
            main += ",pad=%d:%d:%d:%d:black" % (cw, ch, placement.x, placement.y)
        if layer_png:
            fc = "%s[o];%s[m];[m][o]overlay=x=0:y=0:eof_action=repeat:format=yuv420[v]" % (layer, main)
        else:
            fc = "%s[v]" % main
        venc = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-bf", "0", "-profile:v", "high"]
    # Keep every frame at its original time (phone videos often have a variable frame rate), and no
    # B-frames, so re-encoded pieces join cleanly.
    args += ["-filter_complex", fc, "-map", "[v]", "-map", "0:a?", "-c:a", "copy", "-fps_mode", "passthrough",
             "-enc_time_base:v", "-1"]
    args += venc + ["-pix_fmt", "yuv420p", "-map_metadata", "0", "-movflags", "+faststart", dst]
    r = run(args, text=True)
    if r.returncode != 0 or not os.path.exists(dst):
        raise RuntimeError("ffmpeg failed: " + (r.stderr or "").strip()[-400:])


def ensure_rotation(tools, path, want, workdir, exiftool=None):
    """Make sure the file carries display rotation ``want``. Returns True when it does."""
    want = normalize_rotation(want)
    try:
        got = probe(tools, path).rotation
    except Exception:
        return False
    if got == want:
        return True
    tmp = os.path.join(str(workdir), "rotation_fix.mp4")
    attempts = [
        # ffmpeg 7 and newer
        ["-display_rotation:v:0", str(want), "-i", path, "-map", "0", "-c", "copy"],
        # older ffmpeg: the "rotate" tag, counted clockwise
        ["-i", path, "-map", "0", "-c", "copy", "-metadata:s:v:0", "rotate=%d" % ((-want) % 360)],
    ]
    for middle in attempts:
        r = run([tools.ffmpeg, "-nostdin", "-v", "error", "-y"] + middle +
                ["-map_metadata", "0", "-movflags", "+faststart", tmp])
        if r.returncode == 0 and os.path.exists(tmp) and probe(tools, tmp).rotation == want:
            os.replace(tmp, path)
            return True
        if os.path.exists(tmp):
            os.remove(tmp)
    if exiftool:  # exiftool counts clockwise
        from .meta import exiftool_set
        exiftool_set(exiftool, path, workdir, ["-Rotation=%d" % ((-want) % 360)])
        return probe(tools, path).rotation == want
    return False


def concat_copy(tools, parts, dst, workdir):
    """Join pieces without re-encoding (ffmpeg concat demuxer, stream copy)."""
    lst = os.path.join(str(workdir), "concat_list.txt")
    with open(lst, "w", encoding="utf-8", newline="\n") as f:
        for p in parts:
            f.write("file '%s'\n" % str(p).replace("\\", "/").replace("'", "'\\''"))
    r = run([tools.ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
             "-map", "0:v:0", "-map", "0:a?", "-c", "copy", "-movflags", "+faststart", dst], text=True)
    os.remove(lst)
    if r.returncode != 0 or not os.path.exists(dst):
        raise RuntimeError("ffmpeg concat failed: " + (r.stderr or "").strip()[-400:])
