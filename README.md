# tweenslop-batek

A 16.74 second remix of the supplied clip, cut to the supplied music.

**The release is [`releases/tweenslop-batek-v2.mp4`](releases/tweenslop-batek-v2.mp4)** -
720x1280, 30 fps, 502 frames, H.264 with a 44.1 kHz stereo AAC track.

[`releases/tweenslop-batek.mp4`](releases/tweenslop-batek.mp4) is the first
release.  It was a still picture with a caption bar under it and it is kept
as it was, for comparison.

## What is in the video

Both men are puppets.  Every frame each of them is warped into a pose and
put into the scene, so nothing on the screen is a still picture.

| time | what happens |
| --- | --- |
| 0.00 - 1.87 s | the original clip opens the piece, the title lands on it |
| 1.87 - 3.37 s | Battek walks into the curtain room and talks |
| 3.37 - 9.37 s | sixteen beats of a montage, every cut snapped to the beat |
| 9.37 - 12.37 s | the camera rushes down a Baldi school corridor, Rais runs and Battek follows |
| 12.37 - 14.37 s | Battek goes off to look, Rais has given up and sits down |
| 14.37 - 16.74 s | Battek charges the lens, the card closes the video |

The music runs at 160 BPM.  A quarter note is 0.375 s and the grid starts at
0.3675 s, so every cut of the montage and every flash of light sits on it.

The voice of the original clip is mixed under the music, and the music is
ducked while somebody is talking.

## The words of the dialogue

The words are not captions.  Each word is drawn into the picture next to
the man who says it, in the colour of that man - teal for Battek, orange for
Rais - so it is clear at a glance who is talking.

The speakers come from the clip itself.  The man in the striped shirt is
Battek and the man on the couch is Rais, and each line was checked against
the picture of the original clip, frame by frame.  The picture of the piece
follows the conversation: the shot cuts to whoever is talking, the same way
the original clip does.

## How it was made

Everything is drawn from the supplied pictures, the supplied video and the
supplied mp3.

* `work/assets.py` cuts the two characters out of their checkerboard
  backdrops.  The checker is neutral grey, R = G = B to within a level, while
  every part of the figure carries a colour cast, so a pixel belongs to the
  backdrop when it is grey, light enough to be a tile, and when there is no
  colour around it.
* `work/rig.py` is the puppet rig.  A grid of control points is laid over
  the picture, every point is tied to the bones by a weight, a pose turns
  the bones and the picture is resampled through the deformed grid.
  Nothing is ever cut into pieces and pasted back together, so there is
  never a hole where a limb used to be.
* `work/anim.py` holds the poses and blends between them.
* `work/corridor.py` draws the school hallway ray by ray.  The screenshot
  that was supplied carries the game interface and its carpet cannot be
  continued towards the viewer without smearing.  The palette was measured
  from the screenshot.
* `work/audio_clean.py` builds the score from the mp3.  The track repeats
  bar by bar, so the repeating part is modelled beat by beat and only what
  is left over is pulled down, inside the vocal band.  The bass is left
  alone.
* `work/soundtrack.py` mixes the voice of the original clip under the
  score, and ducks the score while somebody is talking.
* `work/render2.py` puts the piece together and writes the frames.
* `work/prep.py` makes the backgrounds and the frames of the opening.

To rebuild the release:

```sh
python -m venv .venv
.venv/bin/pip install numpy pillow scipy matplotlib imageio-ffmpeg
.venv/bin/python work/prep.py
.venv/bin/python work/assets.py
.venv/bin/python work/audio_clean.py
.venv/bin/python work/soundtrack.py
.venv/bin/python work/render2.py
.venv/bin/python work/encode.py
```

To look at what came out:

```sh
.venv/bin/python work/qc.py            # contact sheets, words against the voice
.venv/bin/python work/check_release.py # the released file, word by word
```
