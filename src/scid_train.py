import warnings
warnings.filterwarnings("ignore", category=UserWarning)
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
    stap_null_steering_loss,
    stap_scr_loss,
    target_locked_clasm,
    BidirectionalCFARSynergy,
    RadarCalibratedCFAR,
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
    y = (1.0 - labels[:, 0].reshape(-1)).to(device=device, dtype=torch.float32)
    probs = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])
    B, L = probs.shape
    lens = lengths.to(device=device, dtype=torch.long).reshape(-1)
    pos = torch.arange(L, device=device).unsqueeze(0)
    valid = pos < lens.unsqueeze(1)
    ks = (lens // 16 + 1).clamp(min=1, max=L)
    k_max = int(ks.max().item())
    masked_p = probs.masked_fill(~valid, -1.0)
    top_vals, _ = torch.topk(masked_p, k=k_max, dim=1, largest=True)
    k_mask = (torch.arange(k_max, device=device).unsqueeze(0) < ks.unsqueeze(1)).to(top_vals.dtype)
    instance_logits = (top_vals * k_mask).sum(dim=1) / ks.to(top_vals.dtype)
    return F.binary_cross_entropy(instance_logits, y)


def orig_clasm(logits, labels, lengths, device):
    norm_labels = (labels / torch.sum(labels, dim=1, keepdim=True)).to(device=device, dtype=torch.float32)
    B, L, C = logits.shape
    lens = lengths.to(device=device, dtype=torch.long).reshape(-1)
    pos = torch.arange(L, device=device).unsqueeze(0)
    valid = (pos < lens.unsqueeze(1)).unsqueeze(-1)
    ks = (lens // 16 + 1).clamp(min=1, max=L)
    k_max = int(ks.max().item())
    masked_l = logits.masked_fill(~valid, -1e9)
    top_vals, _ = torch.topk(masked_l, k=k_max, dim=1, largest=True)
    k_mask = (torch.arange(k_max, device=device).unsqueeze(0) < ks.unsqueeze(1)).unsqueeze(-1).to(top_vals.dtype)
    instance_logits = (top_vals * k_mask).sum(dim=1) / ks.unsqueeze(-1).to(top_vals.dtype)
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
    p.add_argument("--prior-dir", default=os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features"), type=str)
    p.add_argument("--max-steps-per-epoch", default=0, type=int, help=">0 for smoke tests only")
    p.add_argument("--eval-cadence", default=0, type=int,
                   help="0 = dataset standard (UCF every 10 steps + epoch end; XD epoch end)")

    # Single-variable SCID toggles (UNIFIED defaults across both UCF & XD!)
    p.add_argument("--scid-clutter", action="store_true", help="Module 1: Input SCSC residual injection")
    p.add_argument("--scid-innov-graph", action="store_true", help="Module 2A: Clutter-free innovation GCN graph")
    p.add_argument("--scid-asym-prompt", default="off", choices=["off", "fg_only", "dual", "gated_fg", "gated_dual"],
                   help="Module 2B: Non-negative asymmetric prompt modulation")
    p.add_argument("--scid-cfar-sup", action="store_true", help="Module 3A: Unified CFAR bilateral supervision")
    p.add_argument("--scid-adapt-mil", action="store_true", help="Module 3B: Entropy-adaptive MIL pooling")
    p.add_argument("--scid-stap-null", action="store_true", help="Module 3-R3: STAP Clutter Null-Steering (zero warmup, zero noisy pos)")
    p.add_argument("--stap-weight", default=0.5, type=float)
    p.add_argument("--stap-normal-weight", default=1.0, type=float)
    p.add_argument("--stap-null-weight", default=1.0, type=float)
    p.add_argument("--stap-snip-weight", default=0.0, type=float)
    p.add_argument("--scid-clutter-rank", default=0, type=int, help=">0 enables zero-init low-rank M1 innovation adapter")
    p.add_argument("--scid-stap-scr", action="store_true", help="Module 3-R4: Radar STAP Signal-to-Clutter Ratio (SCR) Maximization")
    p.add_argument("--scr-weight", default=0.25, type=float)
    p.add_argument("--scr-margin", default=4.0, type=float)
    p.add_argument("--scr-normal-weight", default=0.25, type=float)
    p.add_argument("--scid-energy-preserve", action="store_true", help="Energy-preserving Radar Notch M1 (no destructive LayerNorm)")
    p.add_argument("--scid-mti", action="store_true", help="Add local Moving Target Indicator (MTI) temporal innovation")
    p.add_argument("--scid-mti-window", default=9, type=int)
    p.add_argument("--do-clutter-mode", default="off", choices=["off", "both", "a2n", "n2a"], help="Module 3-R5: Empirical-Bayes Counterfactual Clutter Transplant")
    p.add_argument("--do-clutter-prob", default=0.5, type=float)
    p.add_argument("--do-clutter-xi", default=1.0, type=float)
    p.add_argument("--scid-vattn-mode", default="orig", choices=["orig", "off", "declutter_gated"], help="Module 3A: Clutter-decoupled visual prompting")
    p.add_argument("--scid-zero-mlp1", action="store_true", help="Module 3B: Zero-init mlp1.c_proj to preserve CLIP text manifold at step 0")
    p.add_argument("--scid-text-anchor", default=0.0, type=float, help="Module 3C: vMF Zero-Shot CLIP Semantic Manifold Anchor weight")
    p.add_argument("--scid-tl-clasm", action="store_true", help="Module 3-R7: Target-Locked Foreground Alignment MIL (fixes CLASM Class-0 background suppression bug)")
    p.add_argument("--protocol", default="clean", choices=["clean", "origin"], help="origin = exact official VadCLIP-Origin backbone (padding=False) + epoch-end best restore")
    p.add_argument("--no-origin-restore", action="store_true", help="Use origin backbone (padding=False) WITHOUT epoch-end restore (for zero-leakage audit)")
    p.add_argument("--epoch-restore", action="store_true", help="Restore best checkpoint at end of each epoch on any protocol (matches VadCLIP-ebh tracker.restore)")
    p.add_argument("--eval-step-style", default="scid", choices=["scid", "orig"], help="orig matches VadCLIP i %% eval_every == 0 and i != 0")
    p.add_argument("--deterministic", action="store_true", help="Enable deterministic algorithms matching VadCLIP-ebh")
    p.add_argument("--scid-bicfar", action="store_true", help="Plan A Module 3: Reference-Standardized Bidirectional Cross-Branch Synergy (BiCFAR)")
    p.add_argument("--bicfar-weight", default=0.25, type=float)
    p.add_argument("--bicfar-tau", default=1.0, type=float)
    p.add_argument("--bicfar-normal-tau", default=2.0, type=float)
    p.add_argument("--bicfar-normal-weight", default=1.0, type=float)
    p.add_argument("--bicfar-snr-dominant", action="store_true", help="Zero-param SNR-dominant cross-branch routing (higher-SNR teaches lower-SNR)")
    p.add_argument("--scid-pulse-rank", default=0, type=int, help=">0 enables zero-init 3-scale Radar Pulse-Canceller input adapter")
    p.add_argument("--scid-dyngate", action="store_true", help="Appearance-Conditioned Dynamic Innovation Gate at C & A readouts")
    p.add_argument("--adapter-lr-mult", default=1.0, type=float, help="LR multiplier for zero-init pulse/dyngate adapters (default 1.0)")
    p.add_argument("--scid-rcfar", action="store_true", help="Module 3 (R-CFAR): Continuous Radar-Calibrated CFAR Supervision")
    p.add_argument("--rcfar-weight", default=0.5, type=float)
    p.add_argument("--rcfar-z-thr", default=2.5, type=float)
    p.add_argument("--rcfar-normal-weight", default=0.5, type=float)
    p.add_argument("--rcfar-pos-weight", default=1.0, type=float)
    p.add_argument("--rcfar-ctx-weight", default=0.25, type=float)
    p.add_argument("--rcfar-dual-loc", default=-1e9, type=float, help=">=-10 enables Dual-Reference local CA-CFAR pedestal guard on q_pos")
    p.add_argument("--rcfar-peak-tau", default=0.0, type=float, help=">0 enables Peak-Anchored Proximity decay exp(-(z_max-z)/tau)")
    p.add_argument("--rcfar-snr-gate", default=-1e9, type=float, help=">=-10 enables zero-manual-warmup SNR self-gate sigmoid(mean(z_max) - snr_gate)")
    p.add_argument("--rcfar-go-clutter", action="store_true", help="Enable Clutter-Map Greatest-Of CFAR (GO-CFAR) reference floor mu_ref(v)")
    p.add_argument("--scid-graph-mode", default="sqrelu", choices=["sqrelu", "adapt_mean", "adapt_row", "proj_softmax", "noproj_adapt_sqrelu"])
    p.add_argument("--scid-doppler-head", default="off", choices=["off", "scalar", "gated"])
    p.add_argument("--scid-local-mti-rank", default=0, type=int, help=">0 enables local clutter-immune 2-pulse+MTI5 residual adapter")
    p.add_argument("--scid-force-prior", action="store_true", help="Keep clutter_canceller initialized even when scid_innov_graph=False (for strict isolated w/o M2 ablation)")
    p.add_argument("--no-eval-during-train", action="store_true", help="Strict test-free Fixed-Epoch protocol: 0 test_loader reads and 0 best_state restores during training")
    p.add_argument("--save-light-ckpt", action="store_true", help="Save checkpoints without frozen clipmodel.* weights (~92% smaller)")
    p.add_argument("--save-ep-light-ckpts", action="store_true", help="Save per-epoch lightweight checkpoints (epXX_light.pth) for offline trajectory audit")
    p.add_argument("--rcfar-mode", default="and", choices=["and", "soft_or", "sem_only", "no_motion"])
    p.add_argument("--rcfar-dop-beta", default=0.5, type=float)
    p.add_argument("--rcfar-use-zdop", action="store_true", help="Pass frozen train-normal log-Doppler SNR into R-CFAR")
    p.add_argument("--dop-lr", default=1e-2, type=float, help="LR for raw_dop_* calibration scalars (default 1e-2)")

    # Unified hyperparameters (NEVER hand-split across datasets!)
    p.add_argument("--prior-strength", default=8.0, type=float)
    p.add_argument("--graph-tau", default=0.0, type=float)
    p.add_argument("--cfar-weight", default=0.5, type=float)
    p.add_argument("--cfar-pos-margin", default=1.0, type=float)
    p.add_argument("--cfar-warmup-epochs", default=1, type=int)
    p.add_argument("--adapt-mil-tau", default=1.0, type=float)
    p.add_argument("--cfar-branches", default="both", choices=["both", "primary", "c", "a"])
    return p


def main():
    args = build_parser().parse_args()
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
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
            doppler_prior_path=os.path.join(args.prior_dir, "ucf_doppler_prior.pt"),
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
            doppler_prior_path=os.path.join(args.prior_dir, "xd_doppler_prior.pt"),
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
        scid_clutter_rank=args.scid_clutter_rank,
        scid_energy_preserve=args.scid_energy_preserve,
        scid_mti=args.scid_mti,
        scid_mti_window=args.scid_mti_window,
        scid_vattn_mode=args.scid_vattn_mode,
        scid_zero_mlp1=args.scid_zero_mlp1,
        origin_backbone=(args.protocol == "origin"),
        scid_pulse_rank=args.scid_pulse_rank,
        scid_dyngate=args.scid_dyngate,
        scid_graph_mode=args.scid_graph_mode,
        scid_doppler_head=args.scid_doppler_head,
        scid_local_mti_rank=args.scid_local_mti_rank,
        scid_force_prior=args.scid_force_prior,
    ).to(device)

    if model._uses_doppler:
        model.load_doppler_prior(cfg["doppler_prior_path"])
    dop_prior_ext = None
    if args.rcfar_use_zdop and (not model._uses_doppler):
        dop_prior_ext = torch.load(cfg["doppler_prior_path"], map_location=device, weights_only=False)

    external_prior_calc = None
    if model.clutter_canceller is not None:
        model.load_normal_prior(cfg["prior_path"])
    elif args.scid_cfar_sup or args.scid_stap_null or args.scid_stap_scr or args.do_clutter_mode != "off" or args.scid_text_anchor > 0.0 or args.scid_rcfar:
        from utils.clutter_cancellation import ShrinkageClutterCanceller
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202602)
            external_prior_calc = ShrinkageClutterCanceller(512, args.prior_strength).to(device)
        external_prior_calc.load_prior(cfg["prior_path"])

    rcfar_mod = None
    if args.scid_rcfar:
        rcfar_mod = RadarCalibratedCFAR(
            momentum=0.95, z_thr=args.rcfar_z_thr,
            normal_weight=args.rcfar_normal_weight,
            pos_weight=args.rcfar_pos_weight,
            ctx_weight=args.rcfar_ctx_weight,
            dual_loc=args.rcfar_dual_loc,
            peak_tau=args.rcfar_peak_tau,
            snr_gate=args.rcfar_snr_gate,
            go_clutter=args.rcfar_go_clutter,
            rcfar_mode=args.rcfar_mode,
            dop_beta=args.rcfar_dop_beta,
        ).to(device)
    bicfar_mod = None
    if args.scid_bicfar:
        bicfar_mod = BidirectionalCFARSynergy(
            momentum=0.95, tau=args.bicfar_tau,
            normal_tau=args.bicfar_normal_tau,
            normal_weight=args.bicfar_normal_weight,
            snr_dominant=args.bicfar_snr_dominant,
        ).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INIT] dataset={args.dataset} tag={args.tag} seed={args.seed} trainable_params={n_trainable:,}", flush=True)

    base_params, gate_params, dop_params, adapter_params = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ("raw_alpha_innov" in name) or ("raw_alpha_mti" in name) or ("vattn_gate" in name):
            gate_params.append(p)
        elif "raw_dop_" in name:
            dop_params.append(p)
        elif ("pulse_down" in name) or ("pulse_up" in name) or ("dyngate_" in name) or ("dop_gate_" in name) or ("lmti_" in name):
            adapter_params.append(p)
        else:
            base_params.append(p)
    param_groups = [{"params": base_params, "lr": cfg["lr"]}]
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": cfg["lr"] * float(args.adapter_lr_mult)})
    if gate_params:
        param_groups.append({"params": gate_params, "lr": 1e-2, "weight_decay": 0.0})
    if dop_params:
        param_groups.append({"params": dop_params, "lr": float(args.dop_lr), "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups, lr=cfg["lr"])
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
            visual_in = visual
            if args.do_clutter_mode != "off":
                y_bin_do = (1.0 - text_labels[:, 0]).reshape(-1)
                cc_mod = model.clutter_canceller if model.clutter_canceller is not None else external_prior_calc
                visual_in, _ = cc_mod.counterfactual_clutter_transplant(
                    visual, padding_mask, y_bin_do,
                    p_do=args.do_clutter_prob,
                    xi_max=args.do_clutter_xi,
                    mode=args.do_clutter_mode,
                )
            text_features, logits1, logits2 = model(visual_in, padding_mask, prompt_text, lengths)

            if args.scid_adapt_mil:
                loss1 = entropy_adaptive_clas2(logits1, text_labels, lengths, tau=args.adapt_mil_tau)
                loss2 = entropy_adaptive_clasm(logits2, text_labels, lengths, tau=args.adapt_mil_tau)
            else:
                loss1 = orig_clas2(logits1, text_labels, lengths, device)
                loss2 = target_locked_clasm(logits2, text_labels, lengths, device) if args.scid_tl_clasm else orig_clasm(logits2, text_labels, lengths, device)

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

            if args.scid_stap_null:
                y_bin = (1.0 - text_labels[:, 0]).reshape(-1)
                if model.clutter_canceller is not None:
                    trust_w = model.last_aux["trust_w"]
                else:
                    trust_w, _ = external_prior_calc.compute_normality_trust(visual, padding_mask)
                ls, _ = stap_null_steering_loss(
                    logits1, logits2, padding_mask, y_bin, trust_w,
                    model.last_aux["bg_logit1"], model.last_aux["bg_logits2"], model.last_aux["c_v"],
                    snippet_null_weight=args.stap_snip_weight,
                    normal_weight=args.stap_normal_weight,
                    null_weight=args.stap_null_weight,
                    stats=cfar_stats_c,
                )
                loss_cfar = loss_cfar + ls
                loss = loss + args.stap_weight * ls

            if args.scid_stap_scr:
                y_bin = (1.0 - text_labels[:, 0]).reshape(-1)
                lscr, _ = stap_scr_loss(
                    logits1, logits2, padding_mask, y_bin,
                    model.last_aux["bg_logit1"], model.last_aux["bg_logits2"], model.last_aux["c_v"],
                    scr_margin=args.scr_margin,
                    normal_weight=args.scr_normal_weight,
                    scr_weight=1.0,
                    stats=cfar_stats_c,
                )
                loss_cfar = loss_cfar + lscr
                loss = loss + args.scr_weight * lscr

            if args.scid_text_anchor > 0.0:
                cc_mod = model.clutter_canceller if model.clutter_canceller is not None else external_prior_calc
                zs_tf = F.normalize(cc_mod.zs_text_features.to(device=device, dtype=torch.float32), dim=-1, eps=1e-6)
                tf_fin = model.last_aux["text_features_final"].float()  # [B, C, D]
                tf_fin_u = F.normalize(tf_fin, dim=-1, eps=1e-6)
                # Empirical-Bayes vMF Semantic Manifold Anchor (1 - cos) over final adapted class prototypes
                loss_anchor = (1.0 - (tf_fin_u * zs_tf.unsqueeze(0)).sum(dim=-1)).mean()
                loss_cfar = loss_cfar + loss_anchor
                loss = loss + float(args.scid_text_anchor) * loss_anchor

            if bicfar_mod is not None:
                y_bin_bf = (1.0 - text_labels[:, 0]).reshape(-1)
                l_bf, _ = bicfar_mod(logits1, logits2, padding_mask, y_bin_bf, stats=cfar_stats_c)
                loss_cfar = loss_cfar + l_bf
                loss = loss + float(args.bicfar_weight) * l_bf

            if rcfar_mod is not None:
                y_bin_rc = (1.0 - text_labels[:, 0]).reshape(-1)
                if args.do_clutter_mode == "off" and model.clutter_canceller is not None and model.last_aux.get("e_desc") is not None:
                    e_desc_rc = model.last_aux["e_desc"]
                    tw_rc = model.last_aux["trust_w"]
                    cv_rc = model.last_aux["c_v"]
                else:
                    cc_ref = model.clutter_canceller if model.clutter_canceller is not None else external_prior_calc
                    with torch.no_grad():
                        out_ext = cc_ref(visual, padding_mask)
                    e_desc_rc = out_ext["e_desc"]
                    tw_rc = out_ext["trust_w"]
                    valid_ext = (~padding_mask).float()
                    cv_rc = (1.0 - out_ext["kappa"].float()) * (tw_rc.sum(dim=1) / valid_ext.sum(dim=1).clamp_min(1.0))
                z_dop_rc = None
                if args.rcfar_use_zdop:
                    if model.last_aux.get("z_dop") is not None:
                        z_dop_rc = model.last_aux["z_dop"]
                    elif dop_prior_ext is not None:
                        from utils.clutter_cancellation import compute_log_doppler_snr
                        with torch.no_grad():
                            z_dop_rc, _, _ = compute_log_doppler_snr(
                                visual, padding_mask,
                                dop_prior_ext["mu_lv1"], dop_prior_ext["sd_lv1"],
                                dop_prior_ext["mu_lm5"], dop_prior_ext["sd_lm5"],
                            )
                l_rc, _ = rcfar_mod(logits1, logits2, padding_mask, y_bin_rc, e_desc_rc, tw_rc, cv_rc, stats=cfar_stats_c, z_dop=z_dop_rc)
                loss_cfar = loss_cfar + l_rc
                loss = loss + float(args.rcfar_weight) * l_rc

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            l1_sum += float(loss1.item())
            l2_sum += float(loss2.item())
            l3_sum += float(loss3.item())
            lcfar_sum += float(loss_cfar.item())
            steps_done += 1

            if (not args.no_eval_during_train) and cfg["eval_every"] > 0:
                do_eval = (
                    (i % cfg["eval_every"] == 0 and i != 0)
                    if args.eval_step_style == "orig"
                    else ((i + 1) % cfg["eval_every"] == 0 and (i + 1) < n_steps)
                )
                if do_eval:
                    run_eval(f"ep{e+1}_step{i+1}", full_diag=False)

        scheduler.step()
        if args.save_ep_light_ckpts:
            ep_dir = os.path.join(run_dir, "ep_ckpts")
            os.makedirs(ep_dir, exist_ok=True)
            ep_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("clipmodel.")}
            torch.save(ep_sd, os.path.join(ep_dir, f"ep{e+1:02d}_light.pth"))
        if args.no_eval_during_train:
            ep_res = {"auc1": 0.0, "ap1": 0.0, "auc2": 0.0, "ap2": 0.0, "primary": 0.0}
        else:
            ep_res = run_eval(f"ep{e+1}_end", full_diag=(e == args.max_epoch - 1))
            should_restore = (
                (args.protocol == "origin" and (not args.no_origin_restore))
                or args.epoch_restore
            )
            if should_restore and (e < args.max_epoch - 1) and best_state is not None:
                model.load_state_dict(best_state, strict=True)
        ep_sec = time.time() - ep_t0
        alpha_val = float(model.clutter_canceller.alpha_innov.item()) if model.clutter_canceller is not None else 0.0
        dop_c = float(F.softplus(model.raw_dop_c).item()) if model.raw_dop_c is not None else 0.0
        dop_a = float(F.softplus(model.raw_dop_a).item()) if model.raw_dop_a is not None else 0.0
        rec = {
            "epoch": e + 1,
            "auc1": ep_res["auc1"], "ap1": ep_res["ap1"],
            "auc2": ep_res["auc2"], "ap2": ep_res["ap2"],
            "primary": ep_res["primary"], "best_so_far": best_primary,
            "loss1": l1_sum / max(steps_done, 1), "loss2": l2_sum / max(steps_done, 1),
            "loss_cfar": lcfar_sum / max(steps_done, 1),
            "alpha_innov": alpha_val, "beta_dop_c": dop_c, "beta_dop_a": dop_a, "ep_sec": ep_sec,
        }
        epoch_history.append(rec)
        print(f"[EP {e+1:02d}/{args.max_epoch:02d}] ({ep_sec:.1f}s) "
              f"AUC1={ep_res['auc1']:.2f} AP1={ep_res['ap1']:.2f} | "
              f"AUC2={ep_res['auc2']:.2f} AP2={ep_res['ap2']:.2f} | "
              f"best={best_primary:.2f} | beta_d=({dop_c:.3f},{dop_a:.3f}) | l_cfar={rec['loss_cfar']:.3f}", flush=True)

    def _save_sd(sd_obj, path_out):
        if args.save_light_ckpt:
            sd_obj = {k: v for k, v in sd_obj.items() if not k.startswith("clipmodel.")}
        torch.save(sd_obj, path_out)

    last_ckpt = os.path.join(run_dir, "last_light.pth" if args.save_light_ckpt else "last.pth")
    best_ckpt = os.path.join(run_dir, "best_light.pth" if args.save_light_ckpt else "best.pth")
    last_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    _save_sd(last_sd, last_ckpt)
    last_full = evaluate_full(
        model, test_loader, 256, prompt_text, gt, gtsegments, gtlabels, device,
        dataset=args.dataset, compute_dmap=True, compute_diagnostics=True,
        save_npz_path=os.path.join(run_dir, "last_scores.npz"),
    )

    if args.no_eval_during_train:
        best_full = last_full
        _save_sd(last_sd, best_ckpt)
    else:
        model.load_state_dict(best_state)
        _save_sd(best_state, best_ckpt)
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
