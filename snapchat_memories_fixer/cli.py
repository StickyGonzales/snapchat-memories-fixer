"""Command line: snapchat-memories-fixer EXPORT_FOLDER OUTPUT_FOLDER [options]"""
import argparse
import csv
import os
import shutil
import sys
import time

from . import __version__, meta
from .backend import make_backend
from .geometry import STRETCH_LIMIT, rotation_quarter_turns
from .join import MARGIN, MIN_SEAM, PIECE_MAX, PIECE_MIN, chain_lookup, find_chains, seam_score_into
from .proc import ToolError, Tools
from .scan import day_of_path, is_skippable, scan_export
from .stickers import finish_video, merge_photo, merge_video, plan_photo, plan_video, write_layer_png
from .video import ProbeError, concat_copy, count_packets, edge_fingerprint, encode_video, ensure_rotation, probe

COLUMNS = ["input_file", "type", "action", "output_file", "method", "chain", "seam_score", "note"]
TMP_NAME = ".snapchat-memories-fixer-tmp"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="snapchat-memories-fixer",
        description="Rebuild a Snapchat 'My Data' export: burn sticker layers onto their photos and videos, "
                    "and join videos that Snapchat cut into 10 second pieces. The export is only read; "
                    "everything is written to a new folder.")
    p.add_argument("export", help="the unzipped export folder (the one that holds 'memories'), or the memories folder")
    p.add_argument("output", help="new folder for the results (must be outside the export)")
    p.add_argument("--only-fixed", action="store_true",
                   help="write only the files that were changed (default: a full clean copy, every memory once)")
    p.add_argument("--dry-run", action="store_true", help="only plan and write report.csv, no media files")
    p.add_argument("--no-join", action="store_true", help="do not join 10 second pieces")
    p.add_argument("--no-stickers", action="store_true", help="do not burn sticker layers in")
    p.add_argument("--from", dest="date_from", metavar="YYYY-MM-DD", help="only snaps from this day on")
    p.add_argument("--to", dest="date_to", metavar="YYYY-MM-DD", help="only snaps up to this day")
    p.add_argument("--gpu", action="store_true", help="use an NVIDIA GPU (PyTorch CUDA + ffmpeg CUDA/NVENC)")
    p.add_argument("--exiftool", metavar="PATH", help="path to exiftool (default: found on PATH)")
    p.add_argument("--no-exiftool", action="store_true", help="do not use exiftool even if it is installed")
    p.add_argument("--overwrite", action="store_true", help="allow writing into a folder that is not empty")
    adv = p.add_argument_group("advanced")
    adv.add_argument("--piece-min", type=float, default=PIECE_MIN, help="shortest full piece in seconds (%(default)s)")
    adv.add_argument("--piece-max", type=float, default=PIECE_MAX, help="longest full piece in seconds (%(default)s)")
    adv.add_argument("--min-seam", type=float, default=MIN_SEAM, help="seam match needed to join, 0-1 (%(default)s)")
    adv.add_argument("--seam-margin", type=float, default=MARGIN,
                     help="leave pieces apart when two candidates are this close (%(default)s)")
    adv.add_argument("--stretch-limit", type=float, default=STRETCH_LIMIT,
                     help="largest shape difference handled by stretching the layer (%(default)s)")
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    return p.parse_args(argv)


def say(msg):
    print(msg, flush=True)


class Run:
    def __init__(self, args):
        self.a = args
        self.inp = os.path.abspath(args.export)
        self.out = os.path.abspath(args.output)
        self.rows = {}
        self.work = os.path.join(self.out, TMP_NAME)
        self.prefix = "plan: " if args.dry_run else ""

    # ------------------------------------------------------------------ report
    def rel_in(self, p):
        return os.path.relpath(p, self.inp).replace("\\", "/")

    def rel_out(self, p):
        return os.path.relpath(p, self.out).replace("\\", "/") if p else ""

    def row(self, path, **kw):
        r = self.rows.setdefault(path, {c: "" for c in COLUMNS})
        r["input_file"] = self.rel_in(path)
        for k, v in kw.items():
            if k == "note":
                if not v:
                    continue
                if r["note"]:
                    v = r["note"] + "; " + v
            if k == "action" and v:
                v = self.prefix + v
            if k == "output_file":
                v = self.rel_out(v)
            r[k] = v if v is not None else ""

    def write_report(self):
        os.makedirs(self.out, exist_ok=True)
        path = os.path.join(self.out, "report.csv")
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            w.writeheader()
            for k in sorted(self.rows, key=lambda p: self.rows[p]["input_file"]):
                w.writerow(self.rows[k])
        return path

    # ------------------------------------------------------------------ helpers
    def in_range(self, day):
        if not day:
            return True
        if self.a.date_from and day < self.a.date_from:
            return False
        if self.a.date_to and day > self.a.date_to:
            return False
        return True

    def out_dir(self, folder):
        d = os.path.join(self.out, folder) if folder else self.out
        if not self.a.dry_run:
            os.makedirs(d, exist_ok=True)
        return d

    def target(self, folder, name):
        dst = os.path.join(self.out_dir(folder), name)
        if not self.a.dry_run and os.path.exists(dst) and not self.a.overwrite:
            raise FileExistsError("output already exists: " + name)
        return dst

    def copy_plain(self, path, folder, kind, note=""):
        if self.a.only_fixed:
            self.row(path, type=kind, action="not copied", note=note)
            return
        dst = self.target(folder, os.path.basename(path))
        if not self.a.dry_run:
            meta.copy_file(path, dst)
        self.row(path, type=kind, action="copied", output_file=dst, note=note)

    # ------------------------------------------------------------------ main
    def check(self):
        a = self.a
        if not os.path.isdir(self.inp):
            raise ToolError("export folder not found: %s" % self.inp)
        inside = lambda x, y: x == y or x.startswith(y.rstrip(os.sep) + os.sep)
        if inside(self.out, self.inp) or inside(self.inp, self.out):
            raise ToolError("the output folder must be outside the export folder (the export is never changed)")
        if os.path.isdir(self.out) and any(n != TMP_NAME for n in os.listdir(self.out)) and not a.overwrite:
            raise ToolError("the output folder is not empty: %s (use a new folder, or --overwrite)" % self.out)
        if a.no_stickers and a.no_join:
            raise ToolError("--no-stickers and --no-join together leave nothing to do")
        for d in (a.date_from, a.date_to):
            if d and (len(d) != 10 or d[4] != "-" or d[7] != "-"):
                raise ToolError("dates must look like 2020-05-31, got %r" % d)

    def run(self):
        a = self.a
        self.check()
        t0 = time.time()
        exiftool = None if a.no_exiftool else Tools.find_exiftool(a.exiftool)
        tools = self.tools = Tools(exiftool=exiftool)
        if a.gpu:
            tools.check_gpu()
        self.bk = make_backend(a.gpu)
        exp = scan_export(self.inp)
        say("snapchat-memories-fixer %s | %s | exiftool: %s%s" % (
            __version__, "GPU" if a.gpu else "CPU", "yes" if exiftool else "no", " | DRY RUN" if a.dry_run else ""))
        say("found %d snaps (%d with a sticker layer), %d other files"
            % (len(exp.items), sum(1 for i in exp.items if i.overlay), len(exp.others) + len(exp.lone_overlays)))
        if not a.dry_run:
            os.makedirs(self.work, exist_ok=True)
        try:
            self._process(exp)
        finally:
            report = self.write_report()
            if os.path.isdir(self.work):
                shutil.rmtree(self.work, ignore_errors=True)
        counts = {}
        for r in self.rows.values():
            counts[r["action"]] = counts.get(r["action"], 0) + 1
        say("done in %.0f s. report: %s" % (time.time() - t0, report))
        for k in sorted(counts):
            say("  %-28s %d" % (k or "(none)", counts[k]))
        return 1 if any(k.endswith("error") for k in counts) else 0

    def _process(self, exp):
        a = self.a
        items = []
        for it in exp.items:
            if self.in_range(it.day):
                items.append(it)
                continue
            self.row(it.main, type=it.kind, action="skipped", note="outside the date range")
            if it.overlay:
                self.row(it.overlay, type="overlay", action="skipped", note="outside the date range")
        by_main = {it.main: it for it in items}

        # --- probe videos
        videos = [it for it in items if it.kind == "video"]
        to_probe = videos if not a.no_join else [it for it in videos if it.overlay]
        self.infos, bad = {}, {}
        for n, it in enumerate(to_probe, 1):
            try:
                self.infos[it.main] = probe(self.tools, it.main)
            except ProbeError as e:
                bad[it.main] = str(e)
            if n % 200 == 0 or n == len(to_probe):
                say("read video info %d/%d" % (n, len(to_probe)))

        # --- find pieces to join
        chains, notes = [], {}
        if not a.no_join:
            chains, notes = self._find_chains(videos)

        # --- plan joins (a piece that needs black bars blocks its chain)
        joined = set()
        for n, c in enumerate(chains, 1):
            parts = [by_main[p] for p in c.parts]
            if not a.no_stickers:
                barred = [it for it in parts if it.overlay and
                          plan_video(self.infos[it.main], it.overlay, a.stretch_limit).mode == "bars"]
                if barred:
                    for it in parts:
                        notes[it.main] = ("chain %d (%d pieces) not joined: a sticker layer needs black bars"
                                          % (n, len(parts)))
                    continue
            try:
                self._join(n, c, parts)
                joined.update(c.parts)
                for it in parts:
                    if it.main in notes:
                        self.row(it.main, note=notes[it.main])
            except Exception as e:  # keep going: the pieces are handled one by one below
                for it in parts:
                    self.row(it.main, note="join failed: %s" % str(e)[:200])

        # --- everything else, one by one
        for n, it in enumerate(items, 1):
            if it.main in joined:
                continue
            if it.main in notes:
                self.row(it.main, note=notes[it.main])
            if it.main in bad:
                self.row(it.main, note="unreadable video: " + bad[it.main][:150])
            try:
                self._single(it)
            except Exception as e:
                self.row(it.main, type=it.kind, action="error", note=str(e)[:300])
                if it.overlay:
                    self.row(it.overlay, type="overlay", action="error", note="see main file")
                if not a.only_fixed and not a.dry_run:
                    for p in (it.main, it.overlay):
                        if p and not os.path.exists(os.path.join(self.out_dir(it.folder), os.path.basename(p))):
                            meta.copy_file(p, os.path.join(self.out_dir(it.folder), os.path.basename(p)))
                            self.row(p, note="original copied unchanged")
            if n % 100 == 0 or n == len(items):
                say("snaps %d/%d" % (n, len(items)))

        # --- files that are not part of a snap
        for p in exp.lone_overlays:
            if self.in_range(day_of_path(p)):
                self.copy_plain(p, self._folder_of(p), "overlay", note="sticker layer without its photo/video")
            else:
                self.row(p, type="overlay", action="skipped", note="outside the date range")
        for p in exp.others:
            if is_skippable(p):
                self.row(p, type="other", action="skipped", note="not a media file")
            elif not self.in_range(day_of_path(p)):
                self.row(p, type="other", action="skipped", note="outside the date range")
            else:
                self.copy_plain(p, self._folder_of(p), "other")

    def _folder_of(self, path):
        parent = os.path.dirname(path)
        return "" if os.path.normcase(parent) == os.path.normcase(self.inp) else os.path.basename(parent)

    def _find_chains(self, videos):
        a = self.a
        mem = {it.main: (it.day, self.infos[it.main]) for it in videos
               if it.style == "memory" and it.main in self.infos}
        pieces = sum(1 for _, i in mem.values() if a.piece_min <= i.duration <= a.piece_max)
        say("%d memory videos, %d look like full 10 s pieces" % (len(mem), pieces))
        cache = {}
        counter = [0]

        def fp(path, last):
            key = (path, last)
            if key not in cache:
                cache[key] = edge_fingerprint(self.tools, self.infos[path], last, a.gpu)
                counter[0] += 1
                if counter[0] % 200 == 0:
                    say("seam frames read: %d" % counter[0])
            return cache[key]

        res = find_chains(mem, lambda p: fp(p, False), lambda p: fp(p, True),
                          a.piece_min, a.piece_max, a.min_seam, a.seam_margin)
        say("found %d videos in pieces (%d pieces)" % (len(res.chains), sum(len(c.parts) for c in res.chains)))
        return res.chains, dict(res.notes)

    # ------------------------------------------------------------------ joining
    def _join(self, n, chain, parts):
        a = self.a
        first = parts[0]
        info0 = self.infos[first.main]
        dst = self.target(first.folder, first.output_name("joined"))
        sticky = [it for it in parts if it.overlay] if not a.no_stickers else []
        method = "re-encoded with stickers, then joined" if sticky else "joined losslessly (stream copy)"
        note = ""
        if not a.dry_run:
            try:
                if sticky:
                    files = []
                    for k, it in enumerate(parts):
                        info = self.infos[it.main]
                        tmp = os.path.join(self.work, "piece_%03d.mp4" % k)
                        if it.overlay:
                            pl = plan_video(info, it.overlay, a.stretch_limit)
                            png = os.path.join(self.work, "layer.png")
                            layer = self.bk.decode_rgba(open(it.overlay, "rb").read())
                            write_layer_png(self.bk, layer, pl, rotation_quarter_turns(info.rotation), png)
                            encode_video(self.tools, info, tmp, a.gpu, placement=pl, layer_png=png)
                            os.remove(png)
                        else:
                            encode_video(self.tools, info, tmp, a.gpu)
                        ensure_rotation(self.tools, tmp, info.rotation, self.work)
                        files.append(tmp)
                else:
                    files = [it.main for it in parts]
                concat_copy(self.tools, files, dst, self.work)
                note = self._verify_join(files, [self.infos[it.main] for it in parts], dst)
                for f in files:
                    if f.startswith(self.work):
                        os.remove(f)
                extra = finish_video(self.tools, first.main, dst, info0.rotation, self.work, self.tools.exiftool)
                note = "; ".join(x for x in (note, extra) if x)
            except Exception:
                for f in [dst] + [os.path.join(self.work, x) for x in os.listdir(self.work)]:
                    if os.path.isfile(f):
                        os.remove(f)
                raise
        total = sum(self.infos[it.main].duration for it in parts)
        for i, it in enumerate(parts, 1):
            score = seam_score_into(chain, it.main)
            self.row(it.main, type="video", action="merged+joined" if it in sticky else "joined", output_file=dst,
                     method=method, chain="%d (%d/%d)" % (n, i, len(parts)),
                     seam_score="%.3f" % score if score is not None else "",
                     note=("%d pieces, %.1f s in total" % (len(parts), total) + ("; " + note if note else ""))
                     if i == 1 else "")
            if it.overlay:
                if it in sticky:
                    self.row(it.overlay, type="overlay", action="in joined file", output_file=dst, chain=str(n))
                else:
                    self.copy_plain(it.overlay, it.folder, "overlay", note="--no-stickers")

    def _verify_join(self, files, infos, dst):
        out = probe(self.tools, dst)
        want = sum(i.duration for i in infos)
        problems = []
        if abs(out.duration - want) > 0.15 + 0.05 * len(infos):
            problems.append("duration %.2f s, pieces add up to %.2f s" % (out.duration, want))
        got = count_packets(self.tools, dst)
        exp = {}
        for f in files:
            for k, v in count_packets(self.tools, f).items():
                exp[k] = exp.get(k, 0) + v
        if got.get("video") != exp.get("video") or got.get("audio", 0) != exp.get("audio", 0):
            problems.append("packets %s, pieces have %s" % (got, exp))
        if problems:
            raise RuntimeError("check after joining failed: " + "; ".join(problems))
        return ""

    # ------------------------------------------------------------------ single snaps
    def _single(self, it):
        a = self.a
        if it.overlay and not a.no_stickers and it.kind in ("photo", "video"):
            dst = self.target(it.folder, it.output_name("merged"))
            if it.kind == "photo":
                if a.dry_run:
                    pl, note = plan_photo(it.main, it.overlay, a.stretch_limit), ""
                else:
                    pl, note = merge_photo(self.bk, it.main, it.overlay, dst, a.stretch_limit, self.work,
                                           self.tools.exiftool)
                extra = ""
            else:
                info = self.infos.get(it.main) or probe(self.tools, it.main)
                if a.dry_run:
                    pl, note = plan_video(info, it.overlay, a.stretch_limit), ""
                else:
                    pl, note = merge_video(self.bk, self.tools, it.main, it.overlay, dst, a.stretch_limit,
                                           self.work, a.gpu, self.tools.exiftool, info=info)
                extra = ", video turned %d deg" % info.rotation if info.rotation else ""
            if pl.mode == "bars":
                method = "bars: picture centred on a %dx%d canvas, layer stretched over it (shapes differ %.0f%%)" % (
                    pl.canvas_w, pl.canvas_h, pl.shape_diff * 100)
            else:
                method = "stretch: layer stretched to %dx%d (shapes differ %.1f%%)" % (
                    pl.canvas_w, pl.canvas_h, pl.shape_diff * 100)
            self.row(it.main, type=it.kind, action="merged", output_file=dst, method=method + extra, note=note)
            self.row(it.overlay, type="overlay", action="in merged file", output_file=dst)
            return
        self.copy_plain(it.main, it.folder, it.kind)
        if it.overlay:
            self.copy_plain(it.overlay, it.folder, "overlay", note="--no-stickers" if a.no_stickers else "")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:  # pragma: no cover
            pass
    args = parse_args(argv)
    try:
        return Run(args).run()
    except (ToolError, RuntimeError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
