import os

import numpy as np
import pytest

from conftest import ffprobe_json, frame_at, make_video, read_report, run_tool, tree_hash, write_layer

RED = (1.0, 0.0, 0.0, 1.0)


def vstream(info):
    return next(s for s in info["streams"] if s["codec_type"] == "video")


def rotation_of(info):
    for sd in vstream(info).get("side_data_list", []):
        if "rotation" in sd:
            return int(round(float(sd["rotation"])))
    return 0


def test_rotated_video_keeps_rotation_and_marker_lands_in_the_corner(tmp_path):
    mem = tmp_path / "export" / "memories"
    mem.mkdir(parents=True)
    src = str(mem / "2020-02-02_rot-main.mp4")
    # stored sideways (320x180), shown upright (180x320) like a phone video
    make_video(src, "testsrc2", 0, 30, size="320x180", rotation=-90)
    assert rotation_of(ffprobe_json(src)) == -90
    # the layer is drawn on the upright picture: red marker in the top-left corner
    write_layer(str(mem / "2020-02-02_rot-overlay.png"), 180, 320, [((0.0, 0.0, 0.25, 0.2), RED)])

    out = tmp_path / "out"
    assert run_tool(tmp_path / "export", out) == 0
    res = str(out / "memories" / "2020-02-02_rot-merged.mp4")
    info = ffprobe_json(res)
    v = vstream(info)
    assert (v["width"], v["height"]) == (320, 180), "frames stay stored sideways"
    assert rotation_of(info) == -90, "rotation tag kept"
    assert abs(float(info["format"]["duration"]) - 2.0) < 0.15

    shown = frame_at(res, 1.0, 180, 320)  # as a player shows it: upright
    assert np.abs(shown[5:55, 5:40] - [1, 0, 0]).mean() < 0.08, "marker in the top-left corner"
    assert np.abs(shown[270:315, 140:175] - [1, 0, 0]).mean() > 0.3, "and not in the bottom-right one"
    rep = read_report(out)
    assert rep["memories/2020-02-02_rot-main.mp4"]["action"] == "merged"
    assert "turned -90" in rep["memories/2020-02-02_rot-main.mp4"]["method"]


def make_pieces(mem, day="2021-03-04", vfr=False):
    """One 25 s video cut like Snapchat does (10 s + 10 s + 5 s), names in a scrambled order,
    plus one unrelated 10 s video from the same day."""
    names = {"p1": "%s_cccc1111-main.mp4" % day, "p2": "%s_aaaa2222-main.mp4" % day,
             "p3": "%s_bbbb3333-main.mp4" % day, "other": "%s_dddd4444-main.mp4" % day}
    # a zooming fractal: every moment looks different, neighbouring frames look alike
    make_video(str(mem / names["p1"]), "mandelbrot", 0, 150, vfr=vfr)
    make_video(str(mem / names["p2"]), "mandelbrot", 150, 300, vfr=vfr)
    make_video(str(mem / names["p3"]), "mandelbrot", 300, 375, vfr=vfr)
    make_video(str(mem / names["other"]), "testsrc", 0, 150)
    return names


def test_pieces_are_joined_losslessly(tmp_path):
    mem = tmp_path / "export" / "memories"
    mem.mkdir(parents=True)
    n = make_pieces(mem)
    before = tree_hash(tmp_path / "export")
    out = tmp_path / "out"
    assert run_tool(tmp_path / "export", out) == 0
    assert tree_hash(tmp_path / "export") == before, "the export must never change"

    joined = out / "memories" / n["p1"].replace("-main.mp4", "-joined.mp4")
    assert sorted(os.listdir(out / "memories")) == sorted([joined.name, n["other"]])
    info = ffprobe_json(str(joined))
    assert abs(float(info["format"]["duration"]) - 25.0) < 0.2
    packets = {s["codec_type"]: int(s["nb_read_packets"]) for s in info["streams"]}
    assert packets["video"] == 375, "every frame of every piece, nothing re-encoded or lost"
    parts = [ffprobe_json(str(mem / n[k])) for k in ("p1", "p2", "p3")]
    assert packets["audio"] == sum(int(s["nb_read_packets"]) for p in parts for s in p["streams"]
                                   if s["codec_type"] == "audio")

    rep = read_report(out)
    rows = [rep["memories/" + n[k]] for k in ("p1", "p2", "p3")]
    assert [r["action"] for r in rows] == ["joined"] * 3
    assert [r["chain"] for r in rows] == ["1 (1/3)", "1 (2/3)", "1 (3/3)"]
    assert all(float(r["seam_score"]) >= 0.9 for r in rows[1:])
    assert rep["memories/" + n["other"]]["action"] == "copied"
    # the unrelated video is copied byte for byte
    assert open(mem / n["other"], "rb").read() == open(out / "memories" / n["other"], "rb").read()


@pytest.mark.parametrize("vfr", [False, True], ids=["even-frame-rate", "variable-frame-rate"])
def test_piece_with_stickers_is_reencoded_then_joined(tmp_path, vfr):
    mem = tmp_path / "export" / "memories"
    mem.mkdir(parents=True)
    n = make_pieces(mem, vfr=vfr)
    pieces_duration = sum(float(ffprobe_json(str(mem / n[k]))["format"]["duration"]) for k in ("p1", "p2", "p3"))
    write_layer(str(mem / n["p2"].replace("-main.mp4", "-overlay.png")), 1080, 1920,
                [((0.0, 0.0, 0.3, 0.2), RED)])
    out = tmp_path / "out"
    assert run_tool(tmp_path / "export", out, "--only-fixed") == 0
    joined = str(out / "memories" / n["p1"].replace("-main.mp4", "-joined.mp4"))
    info = ffprobe_json(joined)
    assert abs(float(info["format"]["duration"]) - pieces_duration) < 0.15
    assert {s["codec_type"]: int(s["nb_read_packets"]) for s in info["streams"]}["video"] == 375
    # Re-encoded pieces keep the original time scale. Phone pieces often have uneven frame times
    # and odd frame rates; when each re-encoded piece picked its own time scale, the joined video
    # got a gap of over a second at the seam (seen on a real export).
    piece_tb = [s["time_base"] for s in ffprobe_json(str(mem / n["p1"]))["streams"] if s["codec_type"] == "video"]
    joined_tb = [s["time_base"] for s in info["streams"] if s["codec_type"] == "video"]
    assert joined_tb == piece_tb
    corner = lambda t: frame_at(joined, t, 180, 320)[5:55, 5:45]
    assert np.abs(corner(15.0) - [1, 0, 0]).mean() < 0.08, "sticker shown during piece 2"
    assert np.abs(corner(5.0) - [1, 0, 0]).mean() > 0.3, "not during piece 1"
    rep = read_report(out)
    assert rep["memories/" + n["p2"]]["action"] == "merged+joined"
    assert rep["memories/" + n["p1"]]["action"] == "joined"
    assert rep["memories/" + n["other"]]["action"] == "not copied"


def test_chain_is_left_apart_when_a_layer_needs_bars(tmp_path):
    mem = tmp_path / "export" / "memories"
    mem.mkdir(parents=True)
    n = make_pieces(mem)
    # a square layer on a 180x320 piece: shapes far apart -> bars -> do not join
    write_layer(str(mem / n["p2"].replace("-main.mp4", "-overlay.png")), 500, 500, [((0.4, 0.4, 0.6, 0.6), RED)])
    out = tmp_path / "out"
    assert run_tool(tmp_path / "export", out) == 0
    files = sorted(os.listdir(out / "memories"))
    assert not any(f.endswith("-joined.mp4") for f in files)
    assert n["p2"].replace("-main.mp4", "-merged.mp4") in files
    assert n["p1"] in files and n["p3"] in files
    rep = read_report(out)
    assert "needs black bars" in rep["memories/" + n["p1"]]["note"]
    assert rep["memories/" + n["p2"]]["method"].startswith("bars")


def test_no_join_option(tmp_path):
    mem = tmp_path / "export" / "memories"
    mem.mkdir(parents=True)
    n = make_pieces(mem)
    out = tmp_path / "out"
    assert run_tool(tmp_path / "export", out, "--no-join") == 0
    assert sorted(os.listdir(out / "memories")) == sorted(n.values())
