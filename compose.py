"""Composite the timed title on the Cycles frames and encode a silent H.264 MP4."""
import argparse
import json
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from motion import END, FPS, STAR_Z, project, smooth

TITLE_START = 11.9


@lru_cache(maxsize=3)
def title_mask(width, height):
    font_path = Path(__file__).with_name("PinyonScript-Regular.ttf")
    font_size = round(width*.115)
    while True:
        font = ImageFont.truetype(str(font_path), font_size)
        if font.getlength("Christmas") < width*.30:
            break
        font_size -= 1
    mask = Image.new("L", (width, height))
    draw = ImageDraw.Draw(mask)
    draw.text((width*.745, height*.237), "Merry", font=font, anchor="mm", fill=255)
    draw.text((width*.745, height*.307), "Christmas", font=font, anchor="mm", fill=255)
    return np.asarray(mask, dtype=np.float32)/255


def trail_layer(width, height, t):
    phase = (t-TITLE_START)/.66
    empty = Image.new("L", (width, height))
    if not 0 <= phase < 1.3:
        return empty
    sx, sy = project((0, 0, STAR_Z), t, width, height)
    start = np.array([sx, sy])
    controls = np.array([[sx+width*.076, sy-height*.052],
                         [width*.535, height*.214], [width*.635, height*.244]])
    p = np.linspace(0, 1, 100)[:,None]
    path = (1-p)**3*start + 3*p*(1-p)**2*controls[0] + 3*p**2*(1-p)*controls[1] + p**3*controls[2]
    draw = ImageDraw.Draw(empty)
    for j, xy in enumerate(path[1:], 1):
        age = phase - j/(len(path)-1)
        if 0 <= age < .31:
            level = round(235*(1-age/.31)**2)
            draw.line([tuple(path[j-1]), tuple(xy)], fill=level, width=max(1,round(width/300)))
    return empty


def composite(frame, source):
    t = (frame-1)/FPS
    source = source.convert("RGB")
    if t < TITLE_START:
        return source
    width, height = source.size
    ink = title_mask(width, height)
    y, x = np.ogrid[:height, :width]
    front1 = .55+.37*smooth((t-12.40)/.98)
    front2 = .55+.37*smooth((t-13.12)/1.10)
    front = np.where(y < height*.264, front1, front2)
    delta = front - x/width
    revealed = ink*smooth(delta/.022)
    head = np.exp(-(delta/.015)**2)*ink
    trail = np.asarray(trail_layer(width,height,t), dtype=np.float32)/255
    light = np.clip(revealed + head*.58 + trail, 0, 1)
    blur = np.asarray(Image.fromarray(np.uint8(light*255)).filter(
        ImageFilter.GaussianBlur(width*.008)), dtype=np.float32)/255
    rgb = np.asarray(source, dtype=np.float32) + light[:,:,None]*[255,221,152] + blur[:,:,None]*[113,73,29]
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))


def verify(movie, size, expected_frames):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,duration,nb_frames",
        "-of", "json", str(movie),
    ], text=True)
    info = json.loads(raw)["streams"][0]
    assert (info["width"], info["height"]) == size, info
    assert info["codec_name"] == "h264" and Fraction(info["avg_frame_rate"]) == FPS, info
    assert int(info["nb_frames"]) == expected_frames, info
    assert abs(Fraction(info["duration"])-Fraction(expected_frames,FPS)) < Fraction(1,10000), info
    print(info, flush=True)


def encode(folder, frames, output):
    paths = [folder/f"{frame:04d}.png" for frame in frames]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} frames, first: {missing[:6]}")
    with Image.open(paths[0]) as source:
        size = source.size
    width, height = size
    if output.exists():
        # Preserve an existing verified release, and refuse to overwrite an ambiguous one.
        verify(output, size, len(frames))
        return
    pending = output.with_suffix(".pending.mp4")
    command = [
        "ffmpeg", "-v", "error", "-xerror", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-maxrate", "8M", "-bufsize", "16M", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(pending),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for frame, path in zip(frames, paths):
                with Image.open(path) as source:
                    if source.size != size:
                        raise ValueError(f"{path.name} is {source.size}, expected {size}")
                    encoder.stdin.write(composite(frame, source).tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed")
    verify(pending, size, len(frames))
    pending.replace(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=END)
    args = parser.parse_args()
    if not 1 <= args.start <= args.end <= END:
        parser.error("frame range must be within 1–480")
    encode(args.folder, list(range(args.start,args.end+1)), args.output)


if __name__ == "__main__":
    main()

