"""Finding videos that Snapchat cut into ~10 second pieces.

A long snap is exported as several files: full pieces of about 10 s and a
shorter last piece. The last frame of one piece continues in the first frame of
the next. Names only carry the day, so pieces are matched by their pictures:

1. Piece A lasts about 10 s (``piece_min`` .. ``piece_max``).
2. Piece B is from the same day and has the same codec, size, rotation and audio.
3. The last frame of A and the first frame of B look alike: their 32x32 gray
   fingerprints have a dot product of at least ``min_seam``.
4. The match must be clear in both directions: no other next piece for A, and
   no other 10 s piece that could end in B, may score within ``margin`` of it.
5. Flat or black seam frames are never trusted.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

PIECE_MIN = 8.9
PIECE_MAX = 12.2
MIN_SEAM = 0.90
MARGIN = 0.03


@dataclass
class Link:
    a: str
    b: str
    score: float


@dataclass
class Chain:
    parts: List[str]
    scores: List[float]

    @property
    def first(self):
        return self.parts[0]


@dataclass
class JoinResult:
    chains: List[Chain] = field(default_factory=list)
    notes: Dict[str, str] = field(default_factory=dict)   # file -> why it was not joined


def _dot(x, y):
    return float(np.dot(x, y))


def find_chains(videos, first_fp, last_fp, piece_min=PIECE_MIN, piece_max=PIECE_MAX,
                min_seam=MIN_SEAM, margin=MARGIN):
    """videos: {path: (day, VideoInfo)}.
    first_fp / last_fp: callables path -> unit vector, or a string saying why there is none."""
    res = JoinResult()
    groups = {}
    for path, (day, info) in videos.items():
        groups.setdefault((day, info.join_key()), []).append(path)

    links: Dict[str, Link] = {}
    for paths in groups.values():
        if len(paths) < 2:
            continue
        ends = {}  # full-length pieces and their last frames
        for a in paths:
            if piece_min <= videos[a][1].duration <= piece_max:
                fa = last_fp(a)
                if isinstance(fa, str):
                    res.notes[a] = fa + ": not used to join"
                else:
                    ends[a] = fa
        if not ends:
            continue
        starts = {}
        for b in paths:
            fb = first_fp(b)
            if not isinstance(fb, str):
                starts[b] = fb
        for a, fa in ends.items():
            scored = sorted(((_dot(fa, fb), b) for b, fb in starts.items() if b != a), reverse=True)
            if not scored or scored[0][0] < min_seam:
                continue
            best, b = scored[0]
            if len(scored) > 1 and best - scored[1][0] < margin:
                res.notes[a] = "two possible next pieces (%.3f / %.3f): left apart" % (best, scored[1][0])
                continue
            rivals = [_dot(f2, starts[b]) for a2, f2 in ends.items() if a2 not in (a, b)]
            if rivals and max(rivals) > best - margin:
                res.notes[a] = "next piece also fits another piece (%.3f / %.3f): left apart" % (best, max(rivals))
                continue
            links[a] = Link(a, b, best)

    nxt = dict(links)
    has_prev = {l.b for l in nxt.values()}
    for start in sorted(a for a in nxt if a not in has_prev):
        parts, scores, seen = [start], [], {start}
        cur = start
        while cur in nxt:
            l = nxt[cur]
            if l.b in seen:  # loop: never join
                parts = []
                break
            parts.append(l.b)
            scores.append(l.score)
            seen.add(l.b)
            cur = l.b
        if len(parts) > 1:
            res.chains.append(Chain(parts, scores))
    in_chain = {p for c in res.chains for p in c.parts}
    for a in nxt:
        if a not in in_chain:
            res.notes[a] = "pieces link in a loop: left apart"
    return res


def duration_histogram(durations, step=0.5, top=15.0):
    """{bin_start: count} for a quick look at how long the videos are."""
    hist = {}
    for d in durations:
        b = min(top, (d // step) * step)
        hist[b] = hist.get(b, 0) + 1
    return dict(sorted(hist.items()))


def chain_lookup(chains):
    """file -> (chain number starting at 1, position starting at 1, chain)."""
    out: Dict[str, tuple] = {}
    for n, c in enumerate(chains, 1):
        for i, p in enumerate(c.parts, 1):
            out[p] = (n, i, c)
    return out


def seam_score_into(chain: Chain, path: str) -> Optional[float]:
    i = chain.parts.index(path)
    return chain.scores[i - 1] if i > 0 else None
