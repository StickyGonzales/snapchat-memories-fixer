# Snapchat Memories Fixer

Fix your Snapchat "My Data" export:

- **Stickers back on.** Every sticker, text and drawing is put back onto its photo or video.
- **Long videos in one piece.** Videos that Snapchat cut into 10 second pieces are joined back into one video.

Your export is only read. Nothing in it is changed, moved or deleted.
All results go into a new folder, with a `report.csv` that says what happened to every file.

## What is wrong with the export

When you download your data from Snapchat ("My Data"), your Memories come out broken in two ways.

**1. Stickers are a separate file.**
A snap with stickers, text or drawings comes as two files:

```
memories/2020-05-01_<id>-main.jpg      the photo, without stickers
memories/2020-05-01_<id>-overlay.png   everything you added, as one transparent layer
```

Photo apps show only the plain photo. Your stickers and captions seem gone.
Chat media works the same way: `chat_media/<day>_media~<id>.mp4` plus `chat_media/<day>_overlay~<id>.png`.

**2. Long videos are cut into pieces.**
Snapchat stores videos as pieces of about 10 seconds plus a shorter last piece.
A 35 second video becomes four separate files.
The file names hold only the day, not the time, so you cannot even sort the pieces by name.

## Install

You need:

1. **Python 3.9 or newer**
2. **ffmpeg** (with ffprobe), on your PATH. Version 6 or newer.
3. **exiftool** (optional, recommended). It copies all metadata to the new files.

Then install the tool:

```
pip install git+https://github.com/OWNER/snapchat-memories-fixer
```

Or download this folder and run `pip install .` inside it.

### Optional: NVIDIA GPU

With `--gpu`, the pixel work runs on an NVIDIA graphics card. You need:

- PyTorch and torchvision with CUDA (see pytorch.org for the install command)
- an ffmpeg build with CUDA and NVENC (`scale_cuda`, `overlay_cuda`, `h264_nvenc`)

## Use

Unzip your export first. Then:

```
snapchat-memories-fixer "path/to/mydata" "path/to/fixed"
```

`path/to/mydata` is the unzipped export (the folder that holds `memories`), or the `memories` folder itself.
`path/to/fixed` is a new, empty folder.

Try it first without writing any media:

```
snapchat-memories-fixer "path/to/mydata" "path/to/fixed" --dry-run
```

Then open `path/to/fixed/report.csv` to see the plan.

### Options

- `--only-fixed`: write only the files that were changed. Default: a full clean copy, every memory once.
- `--dry-run`: only plan and write `report.csv`.
- `--no-join`: do not join video pieces.
- `--no-stickers`: do not burn stickers in.
- `--from 2020-01-01` / `--to 2020-12-31`: only snaps from these days.
- `--gpu`: use an NVIDIA GPU.
- `--exiftool PATH` / `--no-exiftool`: choose exiftool, or skip it.
- `--overwrite`: allow an output folder that is not empty.

Advanced: `--piece-min`, `--piece-max`, `--min-seam`, `--seam-margin`, `--stretch-limit` (see `--help`).

`python -m snapchat_memories_fixer ...` works too.

### What you get

- Photos and videos with stickers: `<day>_<id>-merged.jpg` / `.mp4` (chat: `<day>_merged~<id>.mp4`).
- Joined videos: `<day>_<id of the first piece>-joined.mp4`.
- Everything else (full mode): copied unchanged, same name.
- `report.csv`: one row per input file. Columns: what happened, the output file, the method, the chain and seam score for joined pieces, and notes.

File dates and metadata are copied from the original file.

## How it works

### Stickers

The layer is a transparent PNG in the shape of the phone screen. Snapchat places it in two ways:

- **Same shape, or close (up to 15 % different):** the layer is stretched to the picture's exact size.
- **Very different shape** (for example a square or a small picture): the picture sits unscaled in the middle of a canvas
  in the layer's shape, with black bars. The layer is stretched over that canvas.

Both rules were checked against copies that the Snapchat app saved itself, with the stickers burned in by the app.
Pixel by pixel in the sticker area, the stretched layer matched the app's own copy best for 41 of 43 snaps.
For a snap with a very different shape, the bars rule matched the app's copy at 0.986.

More details:

- **Rotated videos.** Phones often store a video sideways with a "rotate when playing" tag.
  The layer is turned to match the stored frames, and the tag is kept, so the video plays upright.
- **Clean edges.** The layer is resized and blended in premultiplied alpha, so there are no dark fringes around stickers.
- **Untouched pixels.** Outside the stickers, the picture stays the same (photos are saved as JPEG quality 95;
  videos are re-encoded as H.264 at high quality; audio is copied as it is).

### Joining video pieces

The pieces of one video follow each other: the last frame of one piece continues in the first frame of the next.
Names carry only the day, so pieces are matched by their pictures:

1. Piece A is a full piece: 8.9 to 12.2 s by default. (In a real export, full pieces lasted 9 to 12 s, most of them close to 10 s.)
2. Piece B is from the same day and has the same codec, size, rotation and audio format.
3. The last frame of A and the first frame of B look alike. Each frame is shrunk to a 32x32 gray fingerprint;
   the two fingerprints must match at 0.90 or more.
4. The match must be clear both ways. If A has two possible next pieces that score almost the same, or B would also
   fit the end of another full piece, the pieces stay apart.
5. Black or flat seam frames are never trusted.

The last frame is found by decoding the whole piece. Seeking close to the end can land on a frame that does not decode
cleanly, which gives a wrong picture.

Then the pieces are joined with ffmpeg's concat demuxer and stream copy (`-c copy`): no re-encoding, no quality loss.
After joining, the tool checks that the length is the sum of the pieces and that every video and audio packet is there.

If a piece in a chain has stickers, every piece of that chain is re-encoded with the same settings, then joined.
Every frame keeps its exact time from the piece (phone videos often have an uneven frame rate).
If such a sticker needs black bars, the chain stays unjoined (the bars would change the picture size mid-video).

## Safety

- The export is only read. The tool refuses an output folder inside the export.
- It refuses an output folder that is not empty, unless you pass `--overwrite`.
- When something fails, the row in `report.csv` says why, and (in full mode) the original file is copied unchanged.
- When unsure whether two pieces belong together, it leaves them apart.

## Limits

- A piece whose cut lands on a black or flat frame (for example a covered camera) is not joined.
- Stickers that belong to one piece are burned onto that piece only. That is how the export stores them.
- For very different shapes, the canvas follows the layer's shape. The app sometimes used a slightly different canvas
  (seen once: 500x975 instead of 500x889).
- Chat videos are not joined (in the exports seen so far they are not cut into pieces).
- The tool does not invent times. Names only hold the day.
- Built and tested on one real export (about 2,600 photos and 1,300 videos) and on synthetic test data.
  Exports from other years may differ. Please open an issue if yours looks different.

## Checked on a real export

- **Stickers:** all 154 layers burned in, 0 errors. Compared with a hand-checked result, the average difference was at
  most 1.3 out of 255 per pixel. The exceptions were 6 snaps that had been adjusted by hand on purpose
  (a sticker moved, a different canvas).
- **Joining:** 245 videos in pieces found (599 pieces). Joined samples, from 2 up to 6 pieces each, including a
  sideways-stored one: the decoded frames are identical to the pieces, the sound is bit-identical, the length is
  the sum of the pieces, and the rotation tag is kept.

## Tests

```
pip install -e ".[test]"
pytest
```

The tests build synthetic photos, layers and videos (nothing from a real export): a stretched layer, a picture with
black bars, a rotated video with a corner marker, and a video cut into 10 second pieces that must join back, next to
an unrelated video that must not. Set `SMF_TEST_BACKEND=gpu` to run them through the GPU path.

## License

MIT. See [LICENSE](LICENSE).

This project is not affiliated with Snap Inc.
