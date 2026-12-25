"""Make synthetic faces and vein videos for trying out the code."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emobio.synthetic import make_faces, make_veins

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--out", default="data/synthetic")
p.add_argument("--subjects", type=int, default=20)
args = p.parse_args()

print(make_faces(f"{args.out}/faces", args.subjects))
for signal in ("none", "pulse", "order"):
    print(make_veins(f"{args.out}/veins_{signal}", signal, args.subjects))
