"""Build a manifest for the KDEF face dataset from its file names.

KDEF names look like AF01ANS.JPG: session (A/B), gender (F/M), person (01-35),
emotion (AF AN DI HA NE SA SU), angle (FL HL S HR FR). Request KDEF from its
owners and follow their terms; it is not included here.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

EMOTION = {"AF": "fear", "AN": "anger", "DI": "disgust", "HA": "happiness",
           "NE": "neutral", "SA": "sadness", "SU": "surprise"}
NAME = re.compile(r"([AB])([FM])(\d\d)(AF|AN|DI|HA|NE|SA|SU)(FL|HL|S|HR|FR)", re.I)


def parse(name):
    """(subject_id, emotion, angle), or None if this is not a KDEF file name."""
    m = NAME.fullmatch(Path(name).stem)
    if not m:
        return None
    _, gender, number, emotion, angle = (g.upper() for g in m.groups())
    return gender + number, EMOTION[emotion], angle


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build a manifest for KDEF")
    p.add_argument("kdef_folder", type=Path)
    p.add_argument("--angles", nargs="+", default=["S"], help="S is straight ahead")
    args = p.parse_args()
    rows, skipped = [], 0
    for f in sorted(args.kdef_folder.rglob("*")):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        parsed = parse(f.name)
        if parsed is None:
            skipped += 1
        elif parsed[2] in args.angles:
            rows.append((f.relative_to(args.kdef_folder).as_posix(), *parsed[:2]))
    if not rows:
        sys.exit("No KDEF images found")
    out = args.kdef_folder / "manifest.csv"
    pd.DataFrame(rows, columns=["path", "subject_id", "emotion"]).to_csv(out, index=False)
    print(f"{out}: {len(rows)} images, {len({r[1] for r in rows})} people, {skipped} unrecognized names skipped")
