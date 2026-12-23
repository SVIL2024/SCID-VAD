"""Unified single-seed trainer for SCID (Plan A) across UCF-Crime and XD-Violence."""
import argparse
import copy
import json
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import CLIPVAD
from utils.dataset import UCFDataset, XDDataset
from utils.tools import get_batch_label, get_batch_mask, get_prompt_text
from utils.cfar_supervision import (
    anomaly_margin_c,
    anomaly_margin_a,
    cfar_bilateral_supervision,
    entropy_adaptive_clas2,
    entropy_adaptive_clasm,
)
from utils.scid_eval import evaluate_full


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


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def orig_clas2(logits, labels, lengths, device):
    instance_logits = torch.zeros(0, device=device)
    y = (1 - labels[:, 0].reshape(labels.shape[0])).to(device)
    probs = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])
    for i in range(probs.shape[0]):
        k = int(int(lengths[i]) / 16 + 1)
        tmp, _ = torch.topk(probs[i, :int(lengths[i])], k=k, largest=True)
        instance_logits = torch.cat([instance_logits, torch.mean(tmp).view(1)], dim=0)
    return F.binary_cross_entropy(instance_logits, y)


def orig_clasm(logits, labels, lengths, device):
    instance_logits = torch.zeros(0, device=device)
    norm_labels = (labels / torch.sum(labels, dim=1, keepdim=True)).to(device)
    for i in range(logits.shape[0]):
        k = int(int(lengths[i]) / 16 + 1)
        tmp, _ = torch.topk(logits[i, :int(lengths[i])], k=k, largest=True, dim=0)
        instance_logits = torch.cat([instance_logits, torch.mean(tmp, 0, keepdim=True)], dim=0)
    return -torch.mean(torch.sum(norm_labels * F.log_softmax(instance_logits, dim=1), dim=1), dim=0)


def prompt_sep_loss(text_features, num_anom: int, scale: float, device):
    loss3 = torch.zeros(1, device=device)
    t0 = text_features[0] / text_features[0].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    for j in range(1, text_features.shape[0]):
        tj = text_features[j] / text_features[j].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        loss3 = loss3 + torch.abs(t0 @ tj)
    return (loss3 / float(num_anom)) * float(scale)


def build_parser():
    p = argparse.ArgumentParser(description="SCID Unified Trainer (UCF & XD)")
    p.add_argument("--dataset", required=True, choices=["ucf", "xd"])
    p.add_argument("--tag", required=True, type=str)
    p.add_argument("--seed", default=234, type=int)
    p.add_argument("--max-epoch", default=10, type=int)
    p.add_argument("--out-dir", default="artifacts/plan_a_scid", type=str)
    p.add_argument("--prior-dir", default=r"E:\kak\EDSS\.cache\packed_features", type=str)
    p.add_argument("--max-steps-per-epoch", default=0, type=int, help=">0 for smoke tests only")
    p.add_argument("--eval-cadence", default=0, type=int,
                   help="0 = dataset standard (UCF every 10 steps + epoch end; XD epoch end)")

    # Single-variable SCID toggles (UNIFIED defaults across both UCF & XD!)
    p.add_argument("--scid-clutter", action="store_true", help="Module 1: Input SCSC residual injection")
    p.add_argument("--scid-innov-graph", action="store_true", help="Module 2A: Clutter-free innovation GCN graph")
    p.add_argument("--scid-asym-prompt", default="off", choices=["off", "fg_only", "dual"],
                   help="Module 2B: Non-negative asymmetric prompt modulation")
    p.add_argument("--scid-cfar-sup", action="store_true", help="Module 3A: Unified CFAR bilateral supervision")
    p.add_argument("--scid-adapt-mil", action="store_true", help="Module 3B: Entropy-adaptive MIL pooling")

    # Unified hyperparameters (NEVER hand-split across datasets!)
    p.add_argument("--prior-strength", default=8.0, type=float)
    p.add_argument("--graph-tau", default=0.25, type=float)
    p.add_argument("--cfar-weight", default=0.5, type=float)
    p.add_argument("--cfar-pos-margin", default=1.0, type=float)
    p.add_argument("--cfar-warmup-epochs", default=1, type=int)
    p.add_argument("--adapt-mil-tau", default=1.0, type=float)
    p.add_argument("--cfar-branches", default="both", choices=["both", "primary", "c", "a"])
    return p


def main():
    args = build_parser().parse_args()
    setup_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.chdir(ROOT)

    run_dir = os.path.join(args.out_dir, args.dataset, args.tag)
    os.makedirs(run_dir, exist_ok=True)

    # Exact dataset architecture & optimization hyperparameters inherited cleanly from official VadCLIP
    if args.dataset == "ucf":
        cfg = dict(
            num_class=14, visual_layers=2, attn_window=8, batch_size=64,
            lr=2e-5, milestones=[4, 8], sep_scale=1e-1, num_anom=13,
            label_map=UCF_LABEL_MAP,
            train_list="list/ucf_CLIP_rgb.csv", test_list="list/ucf_CLIP_rgbtest.csv",
            gt_path="list/gt_ucf.npy", gt_seg="list/gt_segment_ucf.npy", gt_lbl="list/gt_label_ucf.npy",
            prior_path=os.path.join(args.prior_dir, "ucf_normal_prior.pt"),
            eval_every=args.eval_cadence if args.eval_cadence > 0 else 10,
        )
        normal_ds = UCFDataset(256, cfg["train_list"], False, cfg["label_map"], normal=True)
        anom_ds = UCFDataset(256, cfg["train_list"], False, cfg["label_map"], normal=False)
        normal_loader = DataLoader(normal_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
        anom_loader = DataLoader(anom_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
        test_ds = UCFDataset(256, cfg["test_list"], True, cfg["label_map"])
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    else:
        cfg = dict(
            num_class=7, visual_layers=1, attn_window=64, batch_size=96,
            lr=1e-5, milestones=[3, 6, 10], sep_scale=1e-4, num_anom=6,
            label_map=XD_LABEL_MAP,
            train_list="list/xd_CLIP_rgb.csv", test_list="list/xd_CLIP_rgbtest.csv",
            gt_path="list/gt.npy", gt_seg="list/gt_segment.npy", gt_lbl="list/gt_label.npy",
            prior_path=os.path.join(args.prior_dir, "xd_normal_prior.pt"),
            eval_every=args.eval_cadence,
        )
        train_ds = XDDataset(256, cfg["train_list"], False, cfg["label_map"])
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
        test_ds = XDDataset(256, cfg["test_list"], True, cfg["label_map"])
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    prompt_text = get_prompt_text(cfg["label_map"])
    gt = np.load(cfg["gt_path"])
    gtsegments = np.load(cfg["gt_seg"], allow_pickle=True)
    gtlabels = np.load(cfg["gt_lbl"], allow_pickle=True)

    model = CLIPVAD(
        num_class=cfg["num_class"], embed_dim=512, visual_length=256, visual_width=512,
        visual_head=1, visual_layers=cfg["visual_layers"], attn_window=cfg["attn_window"],
        prompt_prefix=10, prompt_postfix=10, device=device,
        scid_clutter=args.scid_clutter,
        scid_innov_graph=args.scid_innov_graph,
        scid_asym_prompt=args.scid_asym_prompt,
        scid_prior_strength=args.prior_strength,
        scid_graph_tau=args.graph_tau,
    ).to(device)

    external_prior_calc = None
    if model.clutter_canceller is not None:
        model.load_normal_prior(cfg["prior_path"])
    elif args.scid_cfar_sup:
        from utils.clutter_cancellation import ShrinkageClutterCanceller
        external_prior_calc = ShrinkageClutterCanceller(512, args.prior_strength).to(device)
        external_prior_calc.load_prior(cfg["prior_path"])

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INIT] dataset={args.dataset} tag={args.tag} seed={args.seed} trainable_params={n_trainable:,}", flush=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    scheduler = MultiStepLR(optimizer, cfg["milestones"], 0.1)

    best_primary = -1.0
    best_state = None
    epoch_history = []
    t_start = time.time()

    def run_eval(tag_str: str, full_diag: bool = False):
        nonlocal best_primary, best_state
        res = evaluate_full(
            model, test_loader, 256, prompt_text, gt, gtsegments, gtlabels, device,
            dataset=args.dataset, compute_dmap=full_diag, compute_diagnostics=full_diag,
        )
        if res["primary"] > best_primary:
            best_primary = res["primary"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.train()
        return res

    for e in range(args.max_epoch):
        model.train()
        ep_t0 = time.time()
        cfar_stats_c, cfar_stats_a = {}, {}
        l1_sum = l2_sum = l3_sum = lcfar_sum = 0.0
        steps_done = 0

        if args.dataset == "ucf":
            n_iter = iter(normal_loader)
            a_iter = iter(anom_loader)
            n_steps = min(len(normal_loader), len(anom_loader))
        else:
            t_iter = iter(train_loader)
            n_steps = len(train_loader)

        if args.max_steps_per_epoch > 0:
            n_steps = min(n_steps, args.max_steps_per_epoch)

        for i in range(n_steps):
            if args.dataset == "ucf":
                nf, nl, nlen = next(n_iter)
                af, al, alen = next(a_iter)
                visual = torch.cat([nf, af], dim=0).to(device)
                text_labels = get_batch_label(list(nl) + list(al), prompt_text, cfg["label_map"]).to(device)
                lengths = torch.cat([nlen, alen], dim=0).to(device)
            else:
                vf, vl, vlen = next(t_iter)
                visual = vf.to(device)
                text_labels = get_batch_label(list(vl), prompt_text, cfg["label_map"]).to(device)
                lengths = vlen.to(device)

            padding_mask = get_batch_mask(lengths, 256).to(device)
            text_features, logits1, logits2 = model(visual, padding_mask, prompt_text, lengths)

            if args.scid_adapt_mil:
                loss1 = entropy_adaptive_clas2(logits1, text_labels, lengths, tau=args.adapt_mil_tau)
                loss2 = entropy_adaptive_clasm(logits2, text_labels, lengths, tau=args.adapt_mil_tau)
            else:
                loss1 = orig_clas2(logits1, text_labels, lengths, device)
                loss2 = orig_clasm(logits2, text_labels, lengths, device)

            loss3 = prompt_sep_loss(text_features, cfg["num_anom"], cfg["sep_scale"], device)
            loss = loss1 + loss2 + loss3

            loss_cfar = torch.zeros((), device=device)
            if args.scid_cfar_sup and e >= args.cfar_warmup_epochs:
                y_bin = (1.0 - text_labels[:, 0]).reshape(-1)
                if model.clutter_canceller is not None:
                    trust_w = model.last_aux["trust_w"]
                else:
                    trust_w, _ = external_prior_calc.compute_normality_trust(visual, padding_mask)

                use_c = args.cfar_branches in ("both", "c") or (args.cfar_branches == "primary" and args.dataset == "ucf")
                use_a = args.cfar_branches in ("both", "a") or (args.cfar_branches == "primary" and args.dataset == "xd")
                n_br = int(use_c) + int(use_a)
                if use_c:
                    lc, _ = cfar_bilateral_supervision(
                        anomaly_margin_c(logits1), padding_mask, y_bin, trust_w,
                        prior_strength=args.prior_strength, pos_margin=args.cfar_pos_margin,
                        stats=cfar_stats_c,
                    )
                    loss_cfar = loss_cfar + lc / n_br
                if use_a:
                    la, _ = cfar_bilateral_supervision(
                        anomaly_margin_a(logits2), padding_mask, y_bin, trust_w,
                        prior_strength=args.prior_strength, pos_margin=args.cfar_pos_margin,
                        stats=cfar_stats_a,
                    )
                    loss_cfar = loss_cfar + la / n_br
                loss = loss + args.cfar_weight * loss_cfar

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            l1_sum += float(loss1.item())
            l2_sum += float(loss2.item())
            l3_sum += float(loss3.item())
            lcfar_sum += float(loss_cfar.item())
            steps_done += 1

            if cfg["eval_every"] > 0 and (i + 1) % cfg["eval_every"] == 0 and (i + 1) < n_steps:
                run_eval(f"ep{e+1}_step{i+1}", full_diag=False)

        scheduler.step()
        ep_res = run_eval(f"ep{e+1}_end", full_diag=(e == args.max_epoch - 1))
        ep_sec = time.time() - ep_t0
        alpha_val = float(model.clutter_canceller.alpha_innov.item()) if model.clutter_canceller is not None else 0.0
        rec = {
            "epoch": e + 1,
            "auc1": ep_res["auc1"], "ap1": ep_res["ap1"],
            "auc2": ep_res["auc2"], "ap2": ep_res["ap2"],
            "primary": ep_res["primary"], "best_so_far": best_primary,
            "loss1": l1_sum / max(steps_done, 1), "loss2": l2_sum / max(steps_done, 1),
            "loss_cfar": lcfar_sum / max(steps_done, 1),
            "alpha_innov": alpha_val, "ep_sec": ep_sec,
        }
        epoch_history.append(rec)
        print(f"[EP {e+1:02d}/{args.max_epoch:02d}] ({ep_sec:.1f}s) "
              f"AUC1={ep_res['auc1']:.2f} AP1={ep_res['ap1']:.2f} | "
              f"AUC2={ep_res['auc2']:.2f} AP2={ep_res['ap2']:.2f} | "
              f"best={best_primary:.2f} | alpha={alpha_val:+.4f} | l_cfar={rec['loss_cfar']:.3f}", flush=True)

    last_ckpt = os.path.join(run_dir, "last.pth")
    best_ckpt = os.path.join(run_dir, "best.pth")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, last_ckpt)
    last_full = evaluate_full(
        model, test_loader, 256, prompt_text, gt, gtsegments, gtlabels, device,
        dataset=args.dataset, compute_dmap=True, compute_diagnostics=True,
        save_npz_path=os.path.join(run_dir, "last_scores.npz"),
    )

    model.load_state_dict(best_state)
    torch.save(best_state, best_ckpt)
    best_full = evaluate_full(
        model, test_loader, 256, prompt_text, gt, gtsegments, gtlabels, device,
        dataset=args.dataset, compute_dmap=True, compute_diagnostics=True,
        save_npz_path=os.path.join(run_dir, "best_scores.npz"),
    )

    half_idx = max(0, len(epoch_history) // 2)
    second_half_mean = float(np.mean([r["primary"] for r in epoch_history[half_idx:]]))

    summary = {
        "args": vars(args),
        "trainable_params": n_trainable,
        "total_train_sec": float(time.time() - t_start),
        "best_full": best_full,
        "last_full": last_full,
        "second_half_epoch_mean_primary": second_half_mean,
        "epoch_history": epoch_history,
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ FINAL SUMMARY ================")
    print(f"Dataset={args.dataset.upper()} Tag={args.tag} Time={summary['total_train_sec']:.1f}s")
    print(f"  BEST: AUC1={best_full['auc1']:.2f} AP1={best_full['ap1']:.2f} | "
          f"AUC2={best_full['auc2']:.2f} AP2={best_full['ap2']:.2f} | avg_dmAP={best_full['avg_dmap']:.2f}")
    print(f"        AUC_A={best_full['auc_a']:.2f} AP_A={best_full['ap_a']:.2f} FAR_N={best_full['far_n']:.2f} | "
          f"WithinAUC={best_full['within_auc']:.2f} (Short<10%={best_full['within_auc_short']:.2f}) | "
          f"R@1%FPR={best_full['recall_fpr_1.0%']:.2f} R@5%FPR={best_full['recall_fpr_5.0%']:.2f}")
    print(f"        Diag: GCN_Bleed={best_full.get('gcn_bg_bleeding_pct', -1):.1f}% | "
          f"CtxShift={best_full.get('ctx_shift_sigma', -1):+.2f}sig (>{best_full.get('ctx_exceed_2sigma_pct', -1):.1f}%) | "
          f"Kappa={best_full.get('mean_shrinkage_kappa', -1):.3f}")
    print(f"  LAST (Zero-Leakage): Primary={last_full['primary']:.2f} | 2ndHalfMean={second_half_mean:.2f} | avg_dmAP={last_full['avg_dmap']:.2f}")


if __name__ == "__main__":
    main()
