"""Keeping metadata: EXIF/ICC segments, exiftool copies and file dates."""
import os
import shutil
import struct

from .proc import run

# ----------------------------------------------------------------------------------- JPEG segments


def jpeg_segments(data):
    """(marker, start, end) of every segment before the image data starts."""
    if data[:2] != b"\xff\xd8":
        return []
    out, i, n = [], 2, len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            break
        m = data[i + 1]
        if m == 0xFF:          # fill byte
            i += 1
            continue
        if m in (0xDA, 0xD9):  # start of scan / end of image
            break
        if 0xD0 <= m <= 0xD7 or m == 0x01:
            i += 2
            continue
        length = int.from_bytes(data[i + 2:i + 4], "big")
        out.append((m, i, i + 2 + length))
        i += 2 + length
    return out


def patch_exif_segment(seg, orientation=None, width=None, height=None):
    """Set Orientation and the EXIF pixel size inside an APP1 Exif segment. Returns new bytes."""
    if seg[4:10] != b"Exif\x00\x00":
        return seg
    b = bytearray(seg)
    t = 10
    try:
        e = "<" if b[t:t + 2] == b"II" else ">"

        def u16(off):
            return struct.unpack_from(e + "H", b, t + off)[0]

        def u32(off):
            return struct.unpack_from(e + "I", b, t + off)[0]

        def entries(ifd):
            for k in range(u16(ifd)):
                yield ifd + 2 + 12 * k

        exif_ifd = None
        for ent in entries(u32(4)):
            tag, typ = u16(ent), u16(ent + 2)
            if tag == 0x0112 and orientation is not None and typ == 3:
                struct.pack_into(e + "H", b, t + ent + 8, orientation)
            elif tag == 0x8769:
                exif_ifd = u32(ent + 8)
        if exif_ifd and (width or height):
            for ent in entries(exif_ifd):
                tag, typ = u16(ent), u16(ent + 2)
                val = width if tag == 0xA002 else height if tag == 0xA003 else None
                if val is None:
                    continue
                if typ == 3 and val < 65536:
                    struct.pack_into(e + "H", b, t + ent + 8, val)
                elif typ == 4:
                    struct.pack_into(e + "I", b, t + ent + 8, val)
    except (struct.error, IndexError):
        return seg
    return bytes(b)


def carry_jpeg_metadata(src, new, orientation=None, width=None, height=None):
    """Put the source JPEG's EXIF/XMP (APP1), ICC (APP2) and IPTC (APP13) segments into a new JPEG."""
    keep = []
    for m, s, e in jpeg_segments(src):
        if m in (0xE1, 0xE2, 0xED):
            seg = src[s:e]
            if m == 0xE1 and (orientation is not None or width or height):
                seg = patch_exif_segment(seg, orientation, width, height)
            keep.append(seg)
    if not keep:
        return new
    body, i = [], 2
    for m, s, e in jpeg_segments(new):
        if m in (0xE1, 0xE2, 0xED):  # drop the encoder's own, if any
            body.append(new[i:s])
            i = e
    body.append(new[i:])
    return b"\xff\xd8" + b"".join(keep) + b"".join(body)


# ----------------------------------------------------------------------------------- exiftool


def exiftool_copy(exiftool, src, dst, workdir, exclude=(), extra=()):
    """Copy all metadata from src to dst with exiftool.

    Paths go through a UTF-8 argument file: plain command-line arguments break on
    non-ASCII paths on Windows.
    """
    lines = ["-overwrite_original", "-m", "-q", "-q", "-TagsFromFile", str(src), "-all:all"]
    lines += ["--" + t for t in exclude]
    lines += list(extra)
    lines.append(str(dst))
    argfile = os.path.join(str(workdir), "exiftool_args.txt")
    with open(argfile, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    r = run([exiftool, "-charset", "filename=utf8", "-@", argfile], text=True)
    try:
        os.remove(argfile)
    except OSError:
        pass
    err = (r.stderr or "").strip()
    return r.returncode == 0, err


def exiftool_set(exiftool, dst, workdir, assignments):
    lines = ["-overwrite_original", "-m", "-q", "-q"] + list(assignments) + [str(dst)]
    argfile = os.path.join(str(workdir), "exiftool_args.txt")
    with open(argfile, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    r = run([exiftool, "-charset", "filename=utf8", "-@", argfile], text=True)
    try:
        os.remove(argfile)
    except OSError:
        pass
    return r.returncode == 0


# ----------------------------------------------------------------------------------- file dates


def _set_creation_time_windows(path, timestamp):
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.SetFileTime.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.CreateFileW(str(path), 0x100, 0x7, None, 3, 0x02000000, None)  # FILE_WRITE_ATTRIBUTES, OPEN_EXISTING
    if handle in (None, wintypes.HANDLE(-1).value):
        return False
    try:
        ft = int(timestamp * 10_000_000) + 116444736000000000
        value = wintypes.FILETIME(ft & 0xFFFFFFFF, ft >> 32)
        return bool(k32.SetFileTime(handle, ctypes.byref(value), None, None))
    finally:
        k32.CloseHandle(handle)


def copy_file_times(src, dst):
    """Give dst the modified/accessed (and on Windows, created) dates of src."""
    st = os.stat(src)
    os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    if os.name == "nt":
        created = getattr(st, "st_birthtime", None) or st.st_ctime
        _set_creation_time_windows(dst, created)


def copy_file(src, dst):
    shutil.copy2(src, dst)
    copy_file_times(src, dst)
