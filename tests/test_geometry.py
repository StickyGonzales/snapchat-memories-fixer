import pytest

from snapchat_memories_fixer.geometry import normalize_rotation, plan, rotation_quarter_turns, shape_difference


def test_same_shape_is_stretched():
    p = plan(1080, 1920, 1080, 1920)
    assert p.mode == "stretch" and (p.canvas_w, p.canvas_h) == (1080, 1920) and not p.changes_size


def test_small_shape_difference_is_still_stretched():
    # 1080x2160 picture, 1080x1920 layer: 12.5 % apart, Snapchat stretches
    assert shape_difference(1080, 2160, 1080, 1920) == pytest.approx(0.125)
    p = plan(1080, 2160, 1080, 1920)
    assert p.mode == "stretch" and (p.canvas_w, p.canvas_h) == (1080, 2160)


def test_wide_picture_gets_bars_above_and_below():
    p = plan(500, 351, 1080, 1920)
    assert p.mode == "bars"
    assert (p.canvas_w, p.canvas_h) == (500, 889)
    assert (p.x, p.y, p.w, p.h) == (0, 269, 500, 351)


def test_square_picture_gets_bars():
    p = plan(1080, 1080, 1080, 1920)
    assert p.mode == "bars" and (p.canvas_w, p.canvas_h) == (1080, 1920) and (p.x, p.y) == (0, 420)


def test_tall_picture_gets_bars_left_and_right():
    p = plan(300, 1000, 1080, 1920)
    assert p.mode == "bars" and p.canvas_h == 1000 and p.canvas_w == 562 and p.x == 131


def test_video_sizes_are_even():
    p = plan(722, 998, 1080, 1920, even=True)  # 22 % apart
    assert p.mode == "bars"
    for v in (p.canvas_w, p.canvas_h, p.x, p.y):
        assert v % 2 == 0
    assert p.canvas_w >= p.w and p.canvas_h >= p.h


def test_limit_is_respected():
    assert plan(1000, 1000, 1100, 1000, limit=0.15).mode == "stretch"
    assert plan(1000, 1000, 1200, 1000, limit=0.15).mode == "bars"


@pytest.mark.parametrize("deg,turns", [(0, 0), (-90, 1), (270, 1), (90, 3), (-270, 3), (180, 2), (-180, 2)])
def test_quarter_turns(deg, turns):
    assert rotation_quarter_turns(deg) == turns


def test_normalize_rotation():
    assert normalize_rotation(-90.0) == -90 and normalize_rotation(270) == -90 and normalize_rotation(-180) == 180
