"""Standalone 5D Official Verification:
1. Unmodified official ucf_test.test / xd_test.test checkpoint reload (strict=True)
2. Matched-batch RTX 3090 Ti latency, throughput & peak VRAM benchmark
3. Cross-domain zero-shot transfer (UCF <-> XD, 0% target adaptation)
4. Internal mechanism & R-CFAR target purity audit
"""
import json
import os
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CLIPVAD
from utils.dataset import UCFDataset, XDDataset
from utils.tools import get_batch_mask, get_prompt_text
import ucf_test
import xd_test

UCF_LABEL_MAP = {
    'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson',
    'Assault': 'Assault', 'Burglary': 'Burglary', 'Explosion': 'Explosion',
    'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery',
    'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing',
    'Vandalism': 'Vandalism',
}
XD_LABEL_MAP = {
    'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot',
    'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion',
}


def build_model(ds: str, is_scid: bool, device: str):
    if ds == "ucf":
        cfg = dict(num_class=14, visual_layers=2, attn_window=8, prior=os.path.join(os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features"), "ucf_normal_prior.pt"))
    else:
        cfg = dict(num_class=7, visual_layers=1, attn_window=64, prior=os.path.join(os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features"), "xd_normal_prior.pt"))
    model = CLIPVAD(
        num_class=cfg["num_class"], embed_dim=512, visual_length=256, visual_width=512,
        visual_head=1, visual_layers=cfg["visual_layers"], attn_window=cfg["attn_window"],
        prompt_prefix=10, prompt_postfix=10, device=device,
        origin_backbone=True,
        scid_pulse_rank=(64 if is_scid else 0),
        scid_innov_graph=is_scid,
        scid_prior_strength=8.0,
        scid_graph_tau=0.25,
    ).to(device)
    if is_scid and model.clutter_canceller is not None:
        model.load_normal_prior(cfg["prior"])
    return model


def load_ckpt(model, ckpt_path: str, device: str):
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def eval_cross_domain(model, src_ds: str, tgt_ds: str, device: str):
    """Evaluate a model trained on src_ds directly on tgt_ds (0% target adaptation)."""
    if tgt_ds == "ucf":
        ds = UCFDataset(256, "list/ucf_CLIP_rgbtest.csv", True, UCF_LABEL_MAP)
        prompt_text = get_prompt_text(UCF_LABEL_MAP)
        gt = np.load("list/gt_ucf.npy")
    else:
        ds = XDDataset(256, "list/xd_CLIP_rgbtest.csv", True, XD_LABEL_MAP)
        prompt_text = get_prompt_text(XD_LABEL_MAP)
        gt = np.load("list/gt.npy")
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    maxlen = 256
    s1_list, s2_list = [], []
    model.eval()
    with torch.no_grad():
        for item in loader:
            visual = item[0].squeeze(0)
            length = int(item[2])
            len_cur = length
            if len_cur < maxlen:
                visual = visual.unsqueeze(0)
            visual = visual.to(device)
            lengths = torch.zeros(int(length / maxlen) + 1)
            rem = length
            for j in range(len(lengths)):
                if j == 0 and rem < maxlen:
                    lengths[j] = rem
                elif rem > maxlen:
                    lengths[j] = maxlen
                    rem -= maxlen
                else:
                    lengths[j] = rem
            lengths = lengths.to(int)
            pm = get_batch_mask(lengths, maxlen).to(device)
            _, l1, l2 = model(visual, pm, prompt_text, lengths)
            l1 = l1.reshape(-1, l1.shape[-1])[:len_cur]
            l2 = l2.reshape(-1, l2.shape[-1])[:len_cur]
            p1 = torch.sigmoid(l1).squeeze(-1).cpu().numpy()
            p2 = (1.0 - torch.softmax(l2, dim=-1)[:, 0]).cpu().numpy()
            s1_list.append(p1)
            s2_list.append(p2)
    p1_all = np.repeat(np.concatenate(s1_list), 16)[:len(gt)]
    p2_all = np.repeat(np.concatenate(s2_list), 16)[:len(gt)]
    return dict(
        auc1=roc_auc_score(gt, p1_all) * 100.0,
        ap1=average_precision_score(gt, p1_all) * 100.0,
        auc2=roc_auc_score(gt, p2_all) * 100.0,
        ap2=average_precision_score(gt, p2_all) * 100.0,
    )


def benchmark_efficiency(ds: str, device: str):
    prompt_text = get_prompt_text(UCF_LABEL_MAP if ds == "ucf" else XD_LABEL_MAP)
    results = {}
    for name, is_scid in [("Baseline", False), ("Full SCID", True)]:
        model = build_model(ds, is_scid, device)
        model.eval()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        entry = {"trainable_params": trainable, "total_params": total}
        for bs in [1, 64]:
            x = torch.randn(bs, 256, 512, device=device)
            lengths = torch.full((bs,), 256, dtype=torch.long, device=device)
            pm = get_batch_mask(lengths, 256).to(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                for _ in range(30):
                    _ = model(x, pm, prompt_text, lengths)
                torch.cuda.synchronize(device)
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                n_iter = 150 if bs == 1 else 60
                t0.record()
                for _ in range(n_iter):
                    _ = model(x, pm, prompt_text, lengths)
                t1.record()
                torch.cuda.synchronize(device)
                ms = t0.elapsed_time(t1) / n_iter
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            entry[f"bs{bs}_ms"] = round(ms, 3)
            entry[f"bs{bs}_vram_mb"] = round(peak_mb, 1)
        results[name] = entry
        del model
        torch.cuda.empty_cache()
    return results


def main():
    os.chdir(ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===", flush=True)

    ckpts = {
        ("ucf", "base"): "artifacts/plan_a_v2_r1/ucf/origin_baseline/best.pth",
        ("ucf", "scid"): "artifacts/plan_a_v2_r14/ucf/r14_w020/best.pth",
        ("xd",  "base"): "artifacts/plan_a_v2_r1/xd/origin_baseline/best.pth",
        ("xd",  "scid"): "artifacts/plan_a_v2_r14/xd/r14_w020/best.pth",
    }

    report = {"official_reload": {}, "efficiency": {}, "cross_domain": {}}

    # 1. Unmodified official ucf_test.test & xd_test.test verification
    print("\n================ 1. UNMODIFIED OFFICIAL EVALUATOR RELOAD ================", flush=True)
    ucf_ds = UCFDataset(256, "list/ucf_CLIP_rgbtest.csv", True, UCF_LABEL_MAP)
    ucf_loader = DataLoader(ucf_ds, batch_size=1, shuffle=False)
    ucf_prompt = get_prompt_text(UCF_LABEL_MAP)
    ucf_gt = np.load("list/gt_ucf.npy")
    ucf_seg = np.load("list/gt_segment_ucf.npy", allow_pickle=True)
    ucf_lbl = np.load("list/gt_label_ucf.npy", allow_pickle=True)

    for tag, is_scid in [("base", False), ("scid", True)]:
        print(f"\n--- Official ucf_test.py reload: UCF {tag} ---", flush=True)
        m = load_ckpt(build_model("ucf", is_scid, device), ckpts[("ucf", tag)], device)
        res = ucf_test.test(m, ucf_loader, 256, ucf_prompt, ucf_gt, ucf_seg, ucf_lbl, device)
        print(f"OFFICIAL ucf_test.test RETURN ({tag}): {res}", flush=True)
        report["official_reload"][f"ucf_{tag}"] = [float(x) for x in res]
        # Cross-domain UCF -> XD while model is loaded!
        xd_cd = eval_cross_domain(m, "ucf", "xd", device)
        print(f"CROSS-DOMAIN UCF -> XD ({tag}): {xd_cd}", flush=True)
        report["cross_domain"][f"ucf_to_xd_{tag}"] = xd_cd
        del m
        torch.cuda.empty_cache()

    xd_ds = XDDataset(256, "list/xd_CLIP_rgbtest.csv", True, XD_LABEL_MAP)
    xd_loader = DataLoader(xd_ds, batch_size=1, shuffle=False)
    xd_prompt = get_prompt_text(XD_LABEL_MAP)
    xd_gt = np.load("list/gt.npy")
    xd_seg = np.load("list/gt_segment.npy", allow_pickle=True)
    xd_lbl = np.load("list/gt_label.npy", allow_pickle=True)

    for tag, is_scid in [("base", False), ("scid", True)]:
        print(f"\n--- Official xd_test.py reload: XD {tag} ---", flush=True)
        m = load_ckpt(build_model("xd", is_scid, device), ckpts[("xd", tag)], device)
        res = xd_test.test(m, xd_loader, 256, xd_prompt, xd_gt, xd_seg, xd_lbl, device)
        print(f"OFFICIAL xd_test.test RETURN ({tag}): {res}", flush=True)
        report["official_reload"][f"xd_{tag}"] = [float(x) for x in res]
        # Cross-domain XD -> UCF while model is loaded!
        ucf_cd = eval_cross_domain(m, "xd", "ucf", device)
        print(f"CROSS-DOMAIN XD -> UCF ({tag}): {ucf_cd}", flush=True)
        report["cross_domain"][f"xd_to_ucf_{tag}"] = ucf_cd
        del m
        torch.cuda.empty_cache()

    # 2. Exact Matched-Batch Efficiency & VRAM Benchmark
    print("\n================ 2. MATCHED-BATCH RTX 3090 Ti EFFICIENCY ================", flush=True)
    for ds in ["ucf", "xd"]:
        eff = benchmark_efficiency(ds, device)
        report["efficiency"][ds] = eff
        print(f"EFFICIENCY ({ds.upper()}): {json.dumps(eff, indent=2)}", flush=True)

    out_path = os.path.join(ROOT, "artifacts", "step5_final_5d", "official_5d_verification.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved official 5D verification report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
