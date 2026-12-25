"""Project 2, step 1: read every video once and save its signals.

    python scripts/extract_veins.py MANIFEST
Writes two files next to the manifest:
    signals.npz   what the training script reads
    preview.png   12 clips with the detected hand outlined. LOOK AT IT: if the
                  outline misses the hand, every later number is meaningless.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from emobio.manifest import load_manifest
from emobio.veins import extract_signals, hand_mask, read_video


def process(path, fps, size, seconds):
    frames, got_fps = read_video(path, fps, size, seconds)
    middle = frames[len(frames) // 2]
    outline, _ = cv2.findContours(hand_mask(frames).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    preview = cv2.drawContours(cv2.cvtColor(middle, cv2.COLOR_GRAY2BGR), outline, -1, (0, 255, 255), 1)
    return extract_signals(frames), got_fps, middle, preview


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("--fps", type=float, default=20, help="frames per second to keep")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--seconds", type=float, default=None, help="use only the first N seconds")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    df = load_manifest(args.manifest)
    work = partial(process, fps=args.fps, size=args.size, seconds=args.seconds)
    with ProcessPoolExecutor(args.workers) as pool:
        done = []
        for i, item in enumerate(pool.map(work, df["path"]), start=1):
            done.append(item)
            if i % 50 == 0 or i == len(df):
                print(f"{i}/{len(df)} videos")
    signals, fps, middle, preview = zip(*done)
    if max(fps) - min(fps) > 0.5:
        sys.exit(f"Videos have different frame rates ({min(fps):.1f}-{max(fps):.1f}). Convert them first.")
    length = min(len(s) for s in signals)
    longest = max(len(s) for s in signals)
    if length < 0.9 * longest:
        print(f"Warning: clips are cut to the shortest one ({length} of up to {longest} frames)")
    out = args.manifest.parent / "signals.npz"
    np.savez_compressed(out, signals=np.stack([s[:length] for s in signals]), fps=np.mean(fps),
                        middle=np.stack(middle), clip=df["file"].to_numpy(str))
    pick = [preview[i] for i in np.linspace(0, len(df) - 1, 12).astype(int)]
    grid = np.vstack([np.hstack(pick[i:i + 6]) for i in (0, 6)])
    cv2.imwrite(str(args.manifest.parent / "preview.png"), cv2.resize(grid, None, fx=2, fy=2))
    print(f"Saved {out}: {len(df)} clips, {length / np.mean(fps):.1f} s at {np.mean(fps):.1f} fps")
