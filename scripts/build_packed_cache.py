"""Build bit-exact memory-mapped feature cache and training-normal-only frozen priors."""
import argparse
import concurrent.futures
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from clip import clip
import utils.tools as tools
from utils.dataset import resolve_feature_path, PackedFeatureStore


UCF_ZS_PROMPTS = [
    "a video of normal", "a video of abuse", "a video of arrest", "a video of arson",
    "a video of assault", "a video of burglary", "a video of explosion", "a video of fighting",
    "a video of road accident", "a video of robbery", "a video of shooting",
    "a video of shoplifting", "a video of stealing", "a video of vandalism",
]
XD_ZS_PROMPTS = [
    "a video of normal", "a video of fighting", "a video of shooting", "a video of riot",
    "a video of abuse", "a video of car accident", "a video of explosion",
]


def _load_one(args):
    idx, path, clip_dim, is_test = args
    arr = np.load(resolve_feature_path(path))
    if not is_test:
        proc, length = tools.process_feat(arr, clip_dim)
        valid = np.ascontiguousarray(proc[:length], dtype=np.float32)
        return idx, valid, int(length)
    valid = np.ascontiguousarray(arr, dtype=np.float32)
    return idx, valid, int(valid.shape[0])


def pack_split(csv_path: str, out_root: str, split_name: str, clip_dim: int, is_test: bool, workers: int = 16):
    t0 = time.time()
    df = pd.read_csv(csv_path)
    n = len(df)
    split_dir = os.path.join(out_root, split_name)
    os.makedirs(split_dir, exist_ok=True)
    meta_path = os.path.join(split_dir, "meta.npz")
    bin_path = os.path.join(split_dir, "features.bin")

    tasks = [(i, df.loc[i, "path"], clip_dim, is_test) for i in range(n)]
    results = [None] * n
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, valid, length in ex.map(_load_one, tasks, chunksize=32):
            results[idx] = (valid, length)

    feat_dim = int(results[0][0].shape[1])
    lengths = np.array([r[1] for r in results], dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum([r[0].shape[0] for r in results], out=offsets[1:])
    total_rows = int(offsets[-1])

    mm = np.memmap(bin_path, dtype=np.float32, mode="w+", shape=(total_rows, feat_dim))
    for i, (valid, _) in enumerate(results):
        mm[offsets[i]:offsets[i + 1]] = valid
    mm.flush()
    del mm

    np.savez(
        meta_path,
        offsets=offsets,
        lengths=lengths,
        feat_dim=np.int32(feat_dim),
        clip_dim=np.int32(clip_dim),
        is_test=np.bool_(is_test),
    )

    # Bit-exact verification on 64 sampled rows
    rng = np.random.default_rng(234)
    store = PackedFeatureStore(out_root, split_name, n)
    check_ids = rng.choice(n, size=min(64, n), replace=False)
    for idx in check_ids:
        raw = np.load(resolve_feature_path(df.loc[int(idx), "path"]))
        if not is_test:
            ref_feat, ref_len = tools.process_feat(raw, clip_dim)
        else:
            ref_feat, ref_len = tools.process_split(raw, clip_dim)
        got_feat, got_len = store.get_processed(int(idx), clip_dim)
        assert got_len == ref_len, f"Length mismatch at {idx}: {got_len} vs {ref_len}"
        assert np.array_equal(got_feat.astype(np.float32), ref_feat.astype(np.float32)), \
            f"Bit mismatch at {idx}: max_diff={np.max(np.abs(got_feat - ref_feat))}"

    size_gb = os.path.getsize(bin_path) / (1024 ** 3)
    print(f"[PACK OK] {split_name}: rows={n}, total_snippets={total_rows}, size={size_gb:.2f} GB, "
          f"bit_exact_checked={len(check_ids)}, elapsed={time.time()-t0:.1f}s")


def build_normal_prior(csv_path: str, cache_root: str, split_name: str, norm_label: str,
                       zs_prompts: list, out_path: str):
    """Compute frozen training-normal-only visual & zero-shot semantic prior statistics."""
    t0 = time.time()
    df = pd.read_csv(csv_path)
    store = PackedFeatureStore(cache_root, split_name, len(df))
    norm_ids = df.index[df["label"] == norm_label].to_numpy(dtype=np.int64)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cm, _ = clip.load("ViT-B/16", device=device)
    cm.eval()
    toks = clip.tokenize(zs_prompts).to(device)
    with torch.no_grad():
        tf = cm.encode_text(cm.encode_token(toks), toks).float()
        tf = tf / tf.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # [C, 512]

    sum_x = np.zeros(store.feat_dim, dtype=np.float64)
    sum_u = np.zeros(store.feat_dim, dtype=np.float64)
    sum_r = 0.0
    sum_r2 = 0.0
    total_snips = 0

    # Process in chunks on GPU for speed
    chunk_vecs = []
    chunk_rows = 0

    def flush_chunk(vecs):
        nonlocal sum_x, sum_u, sum_r, sum_r2, total_snips
        arr = np.concatenate(vecs, axis=0)
        xt = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
        xu = xt / xt.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        logits = (xu @ tf.T) / 0.07
        # Zero-shot anomaly log-odds margin: logsumexp(anom) - normal
        r_zs = torch.logsumexp(logits[:, 1:], dim=-1) - logits[:, 0]
        sum_x += xt.sum(dim=0).double().cpu().numpy()
        sum_u += xu.sum(dim=0).double().cpu().numpy()
        sum_r += float(r_zs.double().sum().cpu())
        sum_r2 += float((r_zs.double() ** 2).sum().cpu())
        total_snips += arr.shape[0]

    with torch.no_grad():
        for idx in norm_ids:
            s = int(store.offsets[int(idx)])
            e = int(store.offsets[int(idx) + 1])
            chunk_vecs.append(np.array(store.data[s:e], dtype=np.float32, copy=False))
            chunk_rows += (e - s)
            if chunk_rows >= 32768:
                flush_chunk(chunk_vecs)
                chunk_vecs = []
                chunk_rows = 0
        if chunk_vecs:
            flush_chunk(chunk_vecs)

    x0 = (sum_x / total_snips).astype(np.float32)
    m0 = (sum_u / (np.linalg.norm(sum_u) + 1e-12)).astype(np.float32)
    mu_r0 = float(sum_r / total_snips)
    var_r0 = max(float(sum_r2 / total_snips - mu_r0 * mu_r0), 1e-4)
    sigma_r0 = float(np.sqrt(var_r0))

    # Also compute exact cosine-distance stats against m0 for reference
    payload = {
        "x0": torch.from_numpy(x0),
        "m0": torch.from_numpy(m0),
        "zs_text_features": tf.cpu(),
        "zs_mu_r0": torch.tensor(mu_r0, dtype=torch.float32),
        "zs_sigma_r0": torch.tensor(sigma_r0, dtype=torch.float32),
        "normal_videos": int(len(norm_ids)),
        "normal_snippets": int(total_snips),
        "prompts": zs_prompts,
    }
    torch.save(payload, out_path)
    print(f"[PRIOR OK] {os.path.basename(out_path)}: norm_crops={len(norm_ids)}, snips={total_snips}, "
          f"zs_mu_r0={mu_r0:.4f}, zs_sigma_r0={sigma_r0:.4f}, ||x0||={np.linalg.norm(x0):.3f}, "
          f"elapsed={time.time()-t0:.1f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default=os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features"))
    p.add_argument("--clip-dim", type=int, default=256)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    os.chdir(ROOT)
    pack_split("list/ucf_CLIP_rgb.csv", args.cache_dir, "ucf_train", args.clip_dim, False, args.workers)
    pack_split("list/ucf_CLIP_rgbtest.csv", args.cache_dir, "ucf_test", args.clip_dim, True, args.workers)
    pack_split("list/xd_CLIP_rgb.csv", args.cache_dir, "xd_train", args.clip_dim, False, args.workers)
    pack_split("list/xd_CLIP_rgbtest.csv", args.cache_dir, "xd_test", args.clip_dim, True, args.workers)

    build_normal_prior("list/ucf_CLIP_rgb.csv", args.cache_dir, "ucf_train", "Normal",
                       UCF_ZS_PROMPTS, os.path.join(args.cache_dir, "ucf_normal_prior.pt"))
    build_normal_prior("list/xd_CLIP_rgb.csv", args.cache_dir, "xd_train", "A",
                       XD_ZS_PROMPTS, os.path.join(args.cache_dir, "xd_normal_prior.pt"))


if __name__ == "__main__":
    main()
