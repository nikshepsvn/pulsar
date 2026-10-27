"""Download a slice of Pick-a-Pic v1 and keep only CLIP embeddings of the two images per choice.

Each parquet shard (~0.45 GB, ~1,500 choices with image bytes) is fetched to a scratch folder,
embedded, saved as a small .npz next to the data, and deleted. Ties are dropped.

Run: .venv/bin/python pickapic_prep.py [n_shards]
"""
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from common import DATA

REPO = "https://huggingface.co/datasets/pickapic-anonymous/pickapic_v1/resolve/main/data"
SCRATCH = Path("/Volumes/SSD/offloaded/pickapic-scratch")
OUT = DATA / "pickapic"
COLS = ["user_id", "ranking_id", "caption", "jpg_0", "jpg_1", "label_0", "label_1", "has_label"]


def shard_names() -> list[str]:
    import json
    import urllib.request
    url = "https://huggingface.co/api/datasets/pickapic-anonymous/pickapic_v1/tree/main/data"
    files = json.load(urllib.request.urlopen(url))
    return sorted(f["path"].split("/")[-1] for f in files if "/train-" in f["path"])


def embed_images(model, proc, blobs: list[bytes], device: str) -> np.ndarray:
    out = []
    for i in range(0, len(blobs), 64):
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in blobs[i:i + 64]]
        with torch.no_grad():
            feats = model.get_image_features(**proc(images=imgs, return_tensors="pt").to(device))
        # transformers 5 wraps the projected 512-d embedding as pooler_output
        feats = getattr(feats, "pooler_output", feats)
        out.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def process(name: str, model, proc, device: str) -> None:
    target = OUT / (name.replace(".parquet", ".npz"))
    if target.exists():
        return
    local = SCRATCH / name
    if not local.exists():  # pickapic_fetch.sh downloads shards in parallel ahead of this
        subprocess.run(["curl", "-sSL", "--retry", "3", "-o", str(local), f"{REPO}/{name}"], check=True)
    t = pq.read_table(local, columns=COLS).to_pandas()
    t = t[t.has_label & (t.label_0 != t.label_1)]
    e0 = embed_images(model, proc, [d["bytes"] if isinstance(d, dict) else d for d in t.jpg_0], device)
    e1 = embed_images(model, proc, [d["bytes"] if isinstance(d, dict) else d for d in t.jpg_1], device)
    np.savez_compressed(target, user=t.user_id.to_numpy(), ranking=t.ranking_id.to_numpy(),
                        caption=t.caption.to_numpy().astype(str), e0=e0, e1=e1, y=(t.label_0 > t.label_1).to_numpy())
    local.unlink()
    print(name, len(t), flush=True)


def chosen(n: int) -> list[str]:
    names = shard_names()
    return names[:: max(1, len(names) // n)][:n]


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    if len(sys.argv) > 2 and sys.argv[2] == "--list":
        print("\n".join(chosen(n)))
        return
    SCRATCH.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    for name in chosen(n):
        process(name, model, proc, device)


if __name__ == "__main__":
    main()
