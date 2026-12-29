"""The engine's image-encoder rows against the torch reference's (tools/mistral5_reference.py, float32 on the CPU).

    mkdir OUT
    build/mistral5_vision_parity [--stream] PACK OUT IMAGE...
    python tools/mistral5_vision_parity.py --pack PACK --dir OUT

The encoder writes imgN.planar.npy and imgN.rows.npy. The reference saves imgN.ref.npy beside them.
For each image, compare the minimum and mean cosine over rows and the relative L2 error.
Exit 1 when the mean falls below --min-cos or the relative L2 exceeds --max-rel. The engine uses scaled
FP16 projections for streamed images of at least 1,088 fitted cells (4,352 patches) and BF16 for other inputs.
Both accumulate in FP32. Rows with a small reference norm can have cosine well below the mean."""
import argparse
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mistral5_reference as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--min-cos", type=float, default=0.995)
    ap.add_argument("--max-rel", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    images = sorted(pathlib.Path(a.dir).glob("img*.planar.npy"), key=lambda p: int(p.name[3:].split(".")[0]))
    if not images:
        ap.error(f"no img*.planar.npy files in {a.dir}")
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    ref = R.Reference(R.PackWeights(a.pack), fp8_kv=True)
    bad = 0
    for f in images:
        mine = np.load(f.with_name(f.name.replace(".planar.", ".rows.")))
        want = ref.vision(torch.from_numpy(np.load(f)).float()).numpy()
        np.save(f.with_name(f.name.replace(".planar.", ".ref.")), want)
        if mine.shape != want.shape:
            print(f"FAIL {f}: shape {mine.shape} against {want.shape}")
            bad += 1
            continue
        if not mine.size or not np.isfinite(mine).all() or not np.isfinite(want).all():
            print(f"FAIL {f}: empty or non-finite encoder rows")
            bad += 1
            continue
        cos = (mine * want).sum(1) / (np.linalg.norm(mine, axis=1) * np.linalg.norm(want, axis=1))
        rel = np.linalg.norm(mine - want) / np.linalg.norm(want)
        ok = cos.mean() >= a.min_cos and rel <= a.max_rel
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {f.name}: {mine.shape[0]} rows, cos min {cos.min():.6f} mean {cos.mean():.6f}, rel L2 {rel:.5f}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
