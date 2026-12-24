"""Download only the val/test video sequences of Pyronear 'wildfires2025' (Apache-2.0)
from the 9.3 GB zip using HTTP range requests (remotezip). Usage:
  python scripts/03_download_videos.py --out data/videos --splits val test
"""
import argparse
from remotezip import RemoteZip
URL = "https://huggingface.co/datasets/pyronear/wildfires2025/resolve/main/videos/pyronear2025.zip"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--splits", nargs="+", default=["val", "test"])
a = ap.parse_args()
with RemoteZip(URL) as z:
    names = [n for n in z.namelist() if any(n.startswith(f"pyronear2025/data/{s}/") for s in a.splits) and not n.endswith("/")]
    print(len(names), "files")
    for i, n in enumerate(names):
        z.extract(n, a.out)
        if i % 2000 == 0: print(i, flush=True)
