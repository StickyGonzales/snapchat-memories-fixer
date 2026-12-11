import os

import numpy as np
from PIL import Image

from conftest import gradient, read_report, read_rgb, run_tool, tree_hash, write_jpeg, write_layer

RED = (1.0, 0.0, 0.0, 1.0)
BLUE = (0.0, 0.0, 1.0, 1.0)
HALF_GREEN = (0.0, 1.0, 0.0, 0.5)
OLD = 1588336496  # 2020-05-01


def make_export(tmp_path):
    mem = tmp_path / "export" / "memories"
    mem.mkdir(parents=True)
    return mem


def test_photo_layer_is_stretched(tmp_path, bk):
    mem = make_export(tmp_path)
    base = gradient(600, 1000)
    write_jpeg(bk, str(mem / "2020-05-01_aaaa-main.jpg"), base)
    os.utime(mem / "2020-05-01_aaaa-main.jpg", (OLD, OLD))
    # 1080x1920 screen layer, 6 % different shape from the 600x1000 photo
    write_layer(str(mem / "2020-05-01_aaaa-overlay.png"), 1080, 1920,
                [((0.1, 0.1, 0.3, 0.3), RED), ((0.6, 0.6, 0.8, 0.8), HALF_GREEN)])
    before = tree_hash(tmp_path / "export")
    out = tmp_path / "out"
    assert run_tool(tmp_path / "export", out) == 0
    assert tree_hash(tmp_path / "export") == before, "the export must never change"

    res = out / "memories" / "2020-05-01_aaaa-merged.jpg"
    img = read_rgb(bk, str(res))
    assert img.shape == (1000, 600, 3)
    # opaque red sticker, stretched to the photo: x 60..180, y 100..300
    assert np.abs(img[120:280, 75:165] - [1, 0, 0]).mean() < 0.02
    # half-transparent green: halfway between the photo and green
    want = 0.5 * base[620:780, 375:465] + 0.5 * np.array([0, 1, 0], dtype=np.float32)
    assert np.abs(img[620:780, 375:465] - want).mean() < 0.02
    # everywhere without stickers the photo is unchanged (only JPEG noise)
    assert np.abs(img[350:550, 250:330] - base[350:550, 250:330]).mean() < 0.01
    assert np.abs(img[900:990, 20:580] - base[900:990, 20:580]).mean() < 0.01
    # metadata and file date carried over
    with Image.open(res) as im:
        assert im.getexif().get(0x0132) == "2020:05:01 12:34:56"
    assert int(os.stat(res).st_mtime) == OLD

    rep = read_report(out)
    assert rep["memories/2020-05-01_aaaa-main.jpg"]["action"] == "merged"
    assert rep["memories/2020-05-01_aaaa-main.jpg"]["method"].startswith("stretch")
    assert rep["memories/2020-05-01_aaaa-overlay.png"]["action"] == "in merged file"
    # full clean output: the layer is inside the merged file, not copied again
    assert sorted(os.listdir(out / "memories")) == ["2020-05-01_aaaa-merged.jpg"]


def test_wide_photo_gets_black_bars(tmp_path, bk):
    mem = make_export(tmp_path)
    base = gradient(500, 350)
    write_jpeg(bk, str(mem / "2019-06-11_bbbb-main.jpg"), base)
    write_layer(str(mem / "2019-06-11_bbbb-overlay.png"), 1080, 1920,
                [((0.2, 0.05, 0.8, 0.1), BLUE), ((0.4, 0.45, 0.6, 0.55), RED)])
    out = tmp_path / "out"
    assert run_tool(tmp_path / "export", out) == 0
    img = read_rgb(bk, str(out / "memories" / "2019-06-11_bbbb-merged.jpg"))
    assert img.shape == (889, 500, 3)            # canvas in the layer's shape
    y = (889 - 350) // 2
    # picture unscaled in the middle, unchanged away from stickers
    assert np.abs(img[y + 10:y + 120, 10:150] - base[10:120, 10:150]).mean() < 0.01
    # bars are black
    assert img[20:y - 20, 10:90].max() < 0.03
    assert img[y + 350 + 20:880, 10:490].max() < 0.03
    # stickers stretched over the whole canvas: blue in the top bar, red in the middle
    assert np.abs(img[50:85, 120:380] - [0, 0, 1]).mean() < 0.03
    assert np.abs(img[410:480, 210:290] - [1, 0, 0]).mean() < 0.03
    rep = read_report(out)
    assert rep["memories/2019-06-11_bbbb-main.jpg"]["method"].startswith("bars")


def test_only_fixed_and_dry_run(tmp_path, bk):
    mem = make_export(tmp_path)
    write_jpeg(bk, str(mem / "2020-01-01_cccc-main.jpg"), gradient(300, 500))
    write_layer(str(mem / "2020-01-01_cccc-overlay.png"), 300, 500, [((0.1, 0.1, 0.2, 0.2), RED)])
    write_jpeg(bk, str(mem / "2020-01-02_dddd-main.jpg"), gradient(300, 500))
    write_jpeg(bk, str(mem / "2021-01-01_eeee-main.jpg"), gradient(300, 500))

    dry = tmp_path / "dry"
    assert run_tool(tmp_path / "export", dry, "--dry-run") == 0
    assert os.listdir(dry) == ["report.csv"]
    assert read_report(dry)["memories/2020-01-01_cccc-main.jpg"]["action"] == "plan: merged"

    out = tmp_path / "out"
    assert run_tool(tmp_path / "export", out, "--only-fixed", "--to", "2020-12-31") == 0
    assert sorted(os.listdir(out / "memories")) == ["2020-01-01_cccc-merged.jpg"]
    rep = read_report(out)
    assert rep["memories/2020-01-02_dddd-main.jpg"]["action"] == "not copied"
    assert rep["memories/2021-01-01_eeee-main.jpg"]["action"] == "skipped"

    full = tmp_path / "full"
    assert run_tool(tmp_path / "export", full, "--no-stickers") == 0
    assert sorted(os.listdir(full / "memories")) == [
        "2020-01-01_cccc-main.jpg", "2020-01-01_cccc-overlay.png", "2020-01-02_dddd-main.jpg", "2021-01-01_eeee-main.jpg"]


def test_refuses_output_inside_export(tmp_path, bk):
    mem = make_export(tmp_path)
    write_jpeg(bk, str(mem / "2020-01-01_cccc-main.jpg"), gradient(100, 100))
    assert run_tool(tmp_path / "export", tmp_path / "export" / "out") == 2
    assert not (tmp_path / "export" / "out").exists()
