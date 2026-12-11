"""Finding the memories, chat media and their sticker layers in an export folder.

Snapchat's "My Data" export names files like this:

* ``memories/2020-05-01_<id>-main.jpg`` (or ``.mp4``) and, when the snap had
  stickers, text or drawings, ``memories/2020-05-01_<id>-overlay.png``.
* ``chat_media/2020-05-01_media~<id>.mp4`` with ``chat_media/2020-05-01_overlay~<id>.png``.

Names carry only the day, never the time.
"""
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

from .stickers import PHOTO_EXT, VIDEO_EXT

MEMORY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(.+)-(main|overlay)\.([A-Za-z0-9]+)$")
CHAT_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(media|overlay)~(.+)\.([A-Za-z0-9]+)$")
DAY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_")
SKIP_EXT = {".html", ".htm", ".json", ".txt", ".csv"}


@dataclass
class Item:
    """One snap: its main file and, if it has one, its sticker layer."""
    folder: str              # "memories" or "chat_media" (or "" for a flat folder)
    style: str               # "memory" or "chat"
    day: str
    ident: str
    main: str
    overlay: Optional[str] = None

    @property
    def ext(self):
        return os.path.splitext(self.main)[1].lower()

    @property
    def kind(self):
        if self.ext in VIDEO_EXT:
            return "video"
        if self.ext in PHOTO_EXT:
            return "photo"
        return "other"

    def output_name(self, tag):
        """File name for a processed version: tag is 'merged' or 'joined'."""
        ext = ".mp4" if self.kind == "video" else (".png" if self.ext == ".png" else ".jpg")
        if self.style == "chat":
            return "%s_%s~%s%s" % (self.day, tag, self.ident, ext)
        return "%s_%s-%s%s" % (self.day, self.ident, tag, ext)


@dataclass
class Export:
    root: str
    items: List[Item] = field(default_factory=list)
    lone_overlays: List[str] = field(default_factory=list)   # layer without its main file
    others: List[str] = field(default_factory=list)          # any other file in those folders


def _day_of(name):
    m = DAY_RE.match(name)
    return m.group(1) if m else ""


def _scan_folder(path, folder, exp):
    mains, overlays = {}, {}
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if not os.path.isfile(full):
            continue
        m = MEMORY_RE.match(name)
        if m:
            day, ident, role, _ = m.groups()
            key = ("memory", day, ident)
        else:
            m = CHAT_RE.match(name)
            if m:
                day, role, ident, _ = m.groups()
                role = "main" if role == "media" else role
                key = ("chat", day, ident)
            else:
                exp.others.append(full)
                continue
        if role == "overlay":
            overlays[key] = full
        elif key in mains:  # same snap twice with different endings: keep both as separate items
            exp.others.append(full)
        else:
            mains[key] = full
    for key, main in mains.items():
        style, day, ident = key
        exp.items.append(Item(folder, style, day, ident, main, overlays.pop(key, None)))
    exp.lone_overlays.extend(overlays.values())


def scan_export(root):
    root = os.path.abspath(root)
    exp = Export(root)
    subs = [s for s in ("memories", "chat_media") if os.path.isdir(os.path.join(root, s))]
    if subs:
        for s in subs:
            _scan_folder(os.path.join(root, s), s, exp)
    else:  # the user pointed at the memories folder itself
        _scan_folder(root, "", exp)
    exp.items.sort(key=lambda it: (it.day, it.main))
    return exp


def day_of_path(path):
    return _day_of(os.path.basename(path))


def is_skippable(path):
    return os.path.splitext(path)[1].lower() in SKIP_EXT
