"""Put the frames and the soundtrack together.

    python work/encode.py [out file]
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FF = open(os.path.join(ROOT, ".ffpath")).read().strip()
FRAMES = os.path.join(ROOT, "work", "frames2")
SOUND = os.path.join(ROOT, "work", "soundtrack.wav")

out = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.join(ROOT, "releases", "tweenslop-batek-v2.mp4")
os.makedirs(os.path.dirname(out), exist_ok=True)

cmd = [FF, "-y", "-framerate", "30", "-i", os.path.join(FRAMES, "f%04d.png"),
       "-i", SOUND,
       "-c:v", "libx264", "-preset", "slow", "-crf", "19",
       "-pix_fmt", "yuv420p", "-g", "60",
       "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
       "-movflags", "+faststart", "-shortest", out]
print(" ".join(cmd))
subprocess.run(cmd, check=True)
print("wrote", out, os.path.getsize(out), "bytes")
