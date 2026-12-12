# tweenslop-batek

A 16.74 second remix of the supplied clip, cut to the supplied music.

**The release is [`releases/tweenslop-batek.mp4`](releases/tweenslop-batek.mp4)** -
720x1280, 30 fps, H.264 with a 44.1 kHz stereo AAC track.

## What is in the video

| time | what happens |
| --- | --- |
| 0.00 - 1.55 s | the original clip opens the piece, the title lands on it |
| 1.55 - 3.40 s | Battek is introduced in the curtain room, then Rais on the couch |
| 3.40 - 9.60 s | a montage of seventeen shots, every cut snapped to the beat |
| 9.60 - 12.05 s | the camera rushes down a Baldi school corridor |
| 12.05 - 14.40 s | Rais has given up and is sitting on the carpet |
| 14.40 - 16.74 s | Battek charges the lens, the card closes the video |

The music runs at 160 BPM.  A quarter note is 0.375 s, the first beat lands
at 0.06 s, so every cut of the montage sits on that grid.

## How it was made

Everything is drawn from the five supplied pictures, the supplied video and
the supplied mp3.

* `work/assets.py` cuts the two characters out of their checkerboard
  backdrops.  The checker is neutral grey, R = G = B to within a level, while
  every part of the figure carries a colour cast, so a pixel belongs to the
  backdrop when it is grey, light enough to be a tile, and when there is no
  colour around it.
* `work/corridor.py` draws the school hallway ray by ray.  The screenshot
  that was supplied carries the game interface and its carpet cannot be
  continued towards the viewer without smearing.  The palette was measured
  from the screenshot.
* `work/audio_clean.py` builds the score from the mp3.  The track repeats
  bar by bar, so the repeating part is modelled beat by beat and only what
  is left over is pulled down, inside the vocal band.  The bass is left
  alone.
* `work/render.py` puts the piece together and writes the frames.
* `work/prep.py` makes the backgrounds and the frames of the opening.

To rebuild the release:

```sh
python -m venv .venv
.venv/bin/pip install numpy pillow scipy matplotlib imageio-ffmpeg
.venv/bin/python work/prep.py
.venv/bin/python work/assets.py
.venv/bin/python work/audio_clean.py
.venv/bin/python work/render.py
ffmpeg -y -framerate 30 -i work/frames/f%04d.png -i work/music_clean.wav \
  -c:v libx264 -preset slow -crf 19 -pix_fmt yuv420p -g 60 \
  -c:a aac -b:a 192k -ar 44100 -ac 2 -movflags +faststart -shortest \
  releases/tweenslop-batek.mp4
```
