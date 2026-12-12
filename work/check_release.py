"""Check the finished release.

The release is decoded again and every word is looked for in the
picture.  A word of BATEK is teal and a word of Rais is orange, and the
word is put next to the head of the man who says it.  This looks at
the pixels of the released file, not at the frames that went into it.

    python work/check_release.py [the release]
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "work"))
import render2 as R  # noqa: E402

FF = open(os.path.join(ROOT, ".ffpath")).read().strip()
FRAMES = os.path.join(ROOT, "work", "frames2")

NAMES = {"b": "BATEK", "r": "Rais"}


def decode(path, w=360, h=640):
    """every frame of the release, as an array"""
    cmd = [FF, "-v", "error", "-i", path, "-vf", f"scale={w}:{h}",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw, np.uint8)[:n * w * h * 3].reshape(n, h, w, 3)


def shots(t):
    """the picture of a moment and where the heads are"""
    if t < R.T_INTRO:
        return R.shot_intro(t)
    if t < R.T_ROOM:
        return R.shot_room(t)
    if t < R.T_MONT:
        return R.shot_montage(t)
    if t < R.T_CHARGE:
        return R.shot_chase(t)
    return R.shot_end(t)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.join(ROOT, "releases", "tweenslop-batek-v2.mp4")
    vid = decode(path)
    print(f"{os.path.basename(path)}: {len(vid)} frames decoded")

    bad = 0
    nwords = 0
    for i in range(len(vid)):
        t = i / R.FPS
        _, anchors = shots(t)
        layers = R.word_layers(t)
        if not layers:
            continue
        # the picture of the released file
        pic = vid[i].astype(np.int32)
        sy = pic.shape[0] / float(R.H)
        sx = pic.shape[1] / float(R.W)
        for word, who, col, alpha, img in layers:
            if alpha < 20:
                # the word has already faded away, nothing is drawn
                continue
            nwords += 1
            pos, anchor = R.word_place(who, img, anchors)
            x = int(pos[0] - img.size[0] / 2)
            y = int(pos[1] - img.size[1] / 2)
            problems = []
            # the word has to be inside the frame
            if x < 0 or y < 0 or x + img.size[0] > R.W or y + img.size[1] > R.H:
                problems.append("outside the frame")
            # and next to the head of the man who says it
            if anchor is not None:
                (ax, ay), (tx, ty) = anchor
                if abs(ax - pos[0]) > img.size[0] / 2 + 90:
                    problems.append("not next to his head")
                if pos[1] > ay + 40:
                    problems.append("below his head")
            # the colour of the word in the picture has to be the colour
            # of the man who says it.  teal has more green than red and
            # orange has more red than green, and that holds however
            # bright or dim the word is.
            a = np.asarray(img).astype(np.int32)
            m = (a[..., 3] > 200) & \
                (np.abs(a[..., :3] - np.array(col)).sum(-1) < 120)
            if m.sum() < 50:
                problems.append("no edge in the picture")
            else:
                ys, xs = np.nonzero(m)
                yy = np.clip((ys * sy + y * sy).astype(int), 0, pic.shape[0] - 1)
                xx = np.clip((xs * sx + x * sx).astype(int), 0, pic.shape[1] - 1)
                dg = pic[yy, xx][..., 1] - pic[yy, xx][..., 0]
                teal = int((dg > 6).sum())
                orange = int((dg < -6).sum())
                if who == "b" and orange > teal:
                    problems.append(f"the word looks orange ({teal}/{orange})")
                if who == "r" and teal > orange:
                    problems.append(f"the word looks teal ({teal}/{orange})")
            onscreen = ", ".join(NAMES[k] for k in anchors) or "nobody"
            if problems:
                bad += 1
                print(f"  t={t:6.3f} {NAMES[who]:<5s} {word:<16s} "
                      f"at ({x:4d},{y:4d})  on screen: {onscreen:<12s} "
                      + "; ".join(problems))
    print(f"\n{nwords} words on the screen, {bad} of them wrong")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
