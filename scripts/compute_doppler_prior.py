"""Compute strictly training-normal-only frozen Radar Doppler statistics (0% test data)."""
import os
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

CACHE = os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features")
ROOT = os.environ.get("SCID_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def compute_one(ds_name: str, split: str, csv_rel: str, normal_label: str, out_name: str):
    df = pd.read_csv(os.path.join(ROOT, csv_rel))
    meta = np.load(os.path.join(CACHE, split, "meta.npz"))
    offs, lens = meta["offsets"], meta["lengths"]
    data = np.memmap(
        os.path.join(CACHE, split, "features.bin"),
        dtype=np.float32, mode="r",
        shape=(int(offs[-1]), int(meta["feat_dim"]))
    )
    norm_idx = np.where(df["label"].astype(str) == normal_label)[0]
    print(f"[{ds_name}] using {len(norm_idx)}/{len(df)} pure-normal training clips ONLY")

    v1_all, m5_all, m15_all, vc_all = [], [], [], []
    norm_x_all = []
    for k in norm_idx:
        L = int(lens[k])
        if L <= 0:
            continue
        x = torch.from_numpy(np.array(data[offs[k]:offs[k+1]], dtype=np.float32))
        norm_x_all.append(x.norm(dim=-1))
        if L > 1:
            d = (x[1:] - x[:-1]).norm(dim=-1)
            v = torch.zeros(L); c = torch.zeros(L)
            v[:-1] += d; c[:-1] += 1.0; v[1:] += d; c[1:] += 1.0
            v1 = v / c.clamp_min(1.0)

            xu = F.normalize(x, dim=-1, eps=1e-6)
            dc = (xu[1:] - xu[:-1]).norm(dim=-1)
            vc = torch.zeros(L)
            vc[:-1] += dc; vc[1:] += dc
            vc = vc / c.clamp_min(1.0)
        else:
            v1 = torch.zeros(L)
            vc = torch.zeros(L)

        # Compute strictly zero-padded local MTI (matching compute_masked_mti EXACTLY!)
        valid = torch.ones(1, 1, L)
        xt = x.t().unsqueeze(0)
        for w, bucket in ((5, m5_all), (15, m15_all)):
            pad = w // 2
            ls = F.avg_pool1d(F.pad(xt, (pad, pad), mode="constant", value=0.0), w, stride=1) * float(w)
            lc = F.avg_pool1d(F.pad(valid, (pad, pad), mode="constant", value=0.0), w, stride=1) * float(w)
            lm = (ls / lc.clamp_min(1.0)).squeeze(0).t()
            bucket.append((x - lm).norm(dim=-1))

        v1_all.append(v1)
        vc_all.append(vc)

    v1 = torch.cat(v1_all)
    vc = torch.cat(vc_all)
    m5 = torch.cat(m5_all)
    m15 = torch.cat(m15_all)
    nx = torch.cat(norm_x_all)
    # Also compute log1p versions (reduces heavy tail skewness on movie cuts!)
    lv1, lm5, lm15 = torch.log1p(v1), torch.log1p(m5), torch.log1p(m15)

    payload = {
        "n_clips": int(len(norm_idx)),
        "n_snippets": int(v1.numel()),
        "mu_v1": v1.mean(), "sd_v1": v1.std(unbiased=False).clamp_min(1e-4),
        "mu_vc": vc.mean(), "sd_vc": vc.std(unbiased=False).clamp_min(1e-4),
        "mu_m5": m5.mean(), "sd_m5": m5.std(unbiased=False).clamp_min(1e-4),
        "mu_m15": m15.mean(), "sd_m15": m15.std(unbiased=False).clamp_min(1e-4),
        "mu_lv1": lv1.mean(), "sd_lv1": lv1.std(unbiased=False).clamp_min(1e-4),
        "mu_lm5": lm5.mean(), "sd_lm5": lm5.std(unbiased=False).clamp_min(1e-4),
        "mu_lm15": lm15.mean(), "sd_lm15": lm15.std(unbiased=False).clamp_min(1e-4),
        "mean_x_norm": nx.mean(),
    }
    out_path = os.path.join(CACHE, out_name)
    torch.save(payload, out_path)
    print(f"  saved {out_path}:")
    for k, v in payload.items():
        if isinstance(v, torch.Tensor):
            print(f"    {k:12s} = {v.item():.5f}")
        else:
            print(f"    {k:12s} = {v}")

if __name__ == "__main__":
    compute_one("ucf", "ucf_train", "list/ucf_CLIP_rgb.csv", "Normal", "ucf_doppler_prior.pt")
    compute_one("xd", "xd_train", "list/xd_CLIP_rgb.csv", "A", "xd_doppler_prior.pt")
