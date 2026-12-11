"""Running ffmpeg, ffprobe and exiftool."""
import os
import shutil
import subprocess

# On Windows, start helper programs without opening a console window.
_CREATIONFLAGS = 0x08000000 if os.name == "nt" else 0


def run(args, text=False, timeout=None):
    """Run a program and capture its output. Never raises on a non-zero exit."""
    kwargs = dict(stdin=subprocess.DEVNULL, capture_output=True, creationflags=_CREATIONFLAGS, timeout=timeout)
    if text:
        kwargs.update(text=True, encoding="utf-8", errors="replace")
    return subprocess.run([str(a) for a in args], **kwargs)


class ToolError(RuntimeError):
    pass


class Tools:
    """Paths to the external programs, plus what this ffmpeg build can do."""

    def __init__(self, ffmpeg=None, ffprobe=None, exiftool=None):
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg")
        self.ffprobe = ffprobe or shutil.which("ffprobe")
        if not self.ffmpeg or not self.ffprobe:
            raise ToolError("ffmpeg and ffprobe are required. Install ffmpeg and make sure it is on your PATH.")
        self.exiftool = exiftool
        self._filters = None
        self._encoders = None

    @staticmethod
    def find_exiftool(explicit=None):
        if explicit:
            if not os.path.isfile(explicit):
                raise ToolError("exiftool not found at %s" % explicit)
            return explicit
        env = os.environ.get("EXIFTOOL")
        if env and os.path.isfile(env):
            return env
        return shutil.which("exiftool")

    def has_filter(self, name):
        if self._filters is None:
            out = run([self.ffmpeg, "-hide_banner", "-filters"], text=True).stdout
            self._filters = {line.split()[1] for line in out.splitlines() if len(line.split()) > 2}
        return name in self._filters

    def has_encoder(self, name):
        if self._encoders is None:
            out = run([self.ffmpeg, "-hide_banner", "-encoders"], text=True).stdout
            self._encoders = {line.split()[1] for line in out.splitlines() if len(line.split()) > 2}
        return name in self._encoders

    def check_gpu(self):
        missing = [f for f in ("scale_cuda", "overlay_cuda", "hwupload_cuda") if not self.has_filter(f)]
        if not self.has_encoder("h264_nvenc"):
            missing.append("h264_nvenc")
        if missing:
            raise ToolError("--gpu needs an ffmpeg build with CUDA support. Missing: " + ", ".join(missing))
