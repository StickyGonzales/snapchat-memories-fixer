"""The chain finder on its own, with made-up fingerprints (no media needed)."""
import numpy as np

from snapchat_memories_fixer.join import find_chains
from snapchat_memories_fixer.video import VideoInfo


def info(dur, w=720):
    return VideoInfo(path="x", duration=dur, vcodec="h264", width=w, height=1280, pix_fmt="yuv420p",
                     rotation=0, color_space="", has_audio=True, acodec="aac", sample_rate="44100", channels=2)


def unit(seed):
    v = np.random.default_rng(seed).normal(size=1024)
    v -= v.mean()
    return v / np.linalg.norm(v)


def near(v, amount, seed):
    w = v + amount * unit(seed)
    w -= w.mean()
    return w / np.linalg.norm(w)


def run(videos, first, last, **kw):
    return find_chains(videos, first.__getitem__, last.__getitem__, **kw)


def test_simple_chain():
    a, b, c = unit(1), unit(2), unit(3)
    videos = {"p1": ("d", info(10.0)), "p2": ("d", info(10.1)), "p3": ("d", info(4.0))}
    first = {"p1": unit(10), "p2": near(a, 0.1, 11), "p3": near(b, 0.1, 12)}
    last = {"p1": a, "p2": b, "p3": c}
    res = run(videos, first, last)
    assert [ch.parts for ch in res.chains] == [["p1", "p2", "p3"]]


def test_other_day_or_other_size_never_joins():
    a = unit(1)
    videos = {"p1": ("d1", info(10.0)), "p2": ("d2", info(5.0)), "p3": ("d1", info(5.0, w=360))}
    first = {"p1": unit(5), "p2": a, "p3": a}
    last = {"p1": a, "p2": unit(6), "p3": unit(7)}
    assert run(videos, first, last).chains == []


def test_two_close_candidates_are_left_apart():
    a = unit(1)
    videos = {"p1": ("d", info(10.0)), "p2": ("d", info(5.0)), "p3": ("d", info(5.0))}
    first = {"p1": unit(5), "p2": near(a, 0.05, 2), "p3": near(a, 0.06, 3)}
    last = {"p1": a, "p2": unit(6), "p3": unit(7)}
    res = run(videos, first, last)
    assert res.chains == [] and "two possible next pieces" in res.notes["p1"]


def test_next_piece_that_fits_two_pieces_goes_to_neither():
    a = unit(1)
    videos = {"p1": ("d", info(10.0)), "p2": ("d", info(10.0)), "p3": ("d", info(5.0))}
    first = {"p1": unit(5), "p2": unit(6), "p3": near(a, 0.05, 2)}
    last = {"p1": a, "p2": near(a, 0.05, 3), "p3": unit(7)}
    res = run(videos, first, last)
    assert res.chains == []
    assert "fits another piece" in res.notes["p1"] and "fits another piece" in res.notes["p2"]


def test_flat_last_frame_is_not_used():
    videos = {"p1": ("d", info(10.0)), "p2": ("d", info(5.0))}
    first = {"p1": unit(5), "p2": unit(6)}
    last = {"p1": "last frame black or flat", "p2": unit(7)}
    res = run(videos, first, last)
    assert res.chains == [] and res.notes["p1"].startswith("last frame black or flat")


def test_piece_length_limits():
    a = unit(1)
    videos = {"p1": ("d", info(7.0)), "p2": ("d", info(5.0))}
    first = {"p1": unit(5), "p2": near(a, 0.05, 2)}
    last = {"p1": a, "p2": unit(7)}
    assert run(videos, first, last).chains == []
    assert len(run(videos, first, last, piece_min=6.5).chains) == 1
