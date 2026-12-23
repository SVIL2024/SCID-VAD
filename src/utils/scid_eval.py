"""Official-exact evaluator + internal mechanism diagnostics & raw score caching."""
import os
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from utils.tools import get_batch_mask
from utils.ucf_detectionMAP import getDetectionMAP as ucf_dmAP
from utils.xd_detectionMAP import getDetectionMAP as xd_dmAP


def _recall_at_fpr_limits(gt: np.ndarray, scores: np.ndarray, limits=(0.001, 0.005, 0.01, 0.02, 0.04, 0.05)):
    """Exact attainable recall at specified FPR ceilings (keeping ties together)."""
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = (gt[order] > 0).astype(np.int64)
    total_pos = max(int(y_sorted.sum()), 1)
    total_neg = max(int((1 - y_sorted).sum()), 1)

    tp_cum = np.cumsum(y_sorted)
    fp_cum = np.cumsum(1 - y_sorted)
    # Indices of last occurrence of each unique score value (ties kept together)
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    ends = np.concatenate([distinct, [len(s_sorted) - 1]])
    fprs = fp_cum[ends] / total_neg
    tprs = tp_cum[ends] / total_pos

    out = {}
    for lim in limits:
        ok = np.where(fprs <= lim + 1e-12)[0]
        out[f"recall_fpr_{lim*100:.1f}%"] = float(tprs[ok[-1]] * 100.0) if len(ok) else 0.0
    return out


def evaluate_full(
    model,
    testloader,
    maxlen: int,
    prompt_text: list,
    gt: np.ndarray,
    gtsegments,
    gtlabels,
    device,
    dataset: str = "ucf",
    compute_dmap: bool = True,
    compute_diagnostics: bool = True,
    save_npz_path: str = "",
):
    """
    Bit-exact evaluation matching unmodified src/ucf_test.py & src/xd_test.py,
    plus comprehensive diagnostic breakdown (Within-Video AUC by duration,
    Low-FPR Recall, Context Shift, GCN background bleeding).
    """
    model.to(device)
    model.eval()
    t0 = time.time()

    scores1_list, margins1_list = [], []
    scores2_list, margins2_list = [], []
    lengths_list = []
    elem_logits2_stack = []

    gcn_bleeds = []
    kappas = []
    off_f = 0

    with torch.no_grad():
        cached_tf = model.encode_textprompt(prompt_text) if hasattr(model, "encode_textprompt") else None
        for item in testloader:
            visual = item[0].squeeze(0)
            length = int(item[2])
            len_cur = length
            if len_cur < maxlen:
                visual = visual.unsqueeze(0)
            visual = visual.to(device)

            rem = length
            n_chunks = int(rem / maxlen) + 1
            lengths = torch.zeros(n_chunks, dtype=torch.long)
            for j in range(n_chunks):
                if j == 0 and rem < maxlen:
                    lengths[j] = rem
                elif j == 0 and rem > maxlen:
                    lengths[j] = maxlen
                    rem -= maxlen
                elif rem > maxlen:
                    lengths[j] = maxlen
                    rem -= maxlen
                else:
                    lengths[j] = rem

            padding_mask = get_batch_mask(lengths, maxlen).to(device)
            _, logits1, logits2 = model(visual, padding_mask, prompt_text, lengths, cached_text_features=cached_tf)

            # Collect internal diagnostics on single-chunk abnormal videos (exact same slice as baseline check)
            if compute_diagnostics and len_cur <= maxlen and hasattr(model, "last_aux") and model.last_aux:
                gf = gt[off_f:off_f + len_cur * 16]
                gs = gf.reshape(len_cur, 16).max(axis=1)
                if 0 < gs.sum() < len_cur:
                    if "adj" in model.last_aux and model.last_aux["adj"] is not None:
                        adj = model.last_aux["adj"][0, :len_cur, :len_cur].float()
                        ni = torch.from_numpy(np.where(gs == 0)[0]).to(device)
                        ai = torch.from_numpy(np.where(gs > 0)[0]).to(device)
                        gcn_bleeds.append(float(adj[ai][:, ni].sum(dim=1).mean().cpu()))
                    if "kappa" in model.last_aux and model.last_aux["kappa"] is not None:
                        kappas.append(float(model.last_aux["kappa"].mean().cpu()))

            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])
            l1 = logits1[:len_cur, 0]
            l2 = logits2[:len_cur]
            prob1 = torch.sigmoid(l1)
            prob2 = 1.0 - l2.softmax(dim=-1)[:, 0]
            marg2 = torch.logsumexp(l2[:, 1:], dim=-1) - l2[:, 0]

            scores1_list.append(prob1.cpu().numpy())
            margins1_list.append(l1.cpu().numpy())
            scores2_list.append(prob2.cpu().numpy())
            margins2_list.append(marg2.cpu().numpy())
            lengths_list.append(len_cur)

            if compute_dmap:
                e2 = l2.softmax(dim=-1).cpu().numpy()
                elem_logits2_stack.append(np.repeat(e2, 16, axis=0))

            off_f += len_cur * 16

    s1 = np.concatenate(scores1_list, axis=0)
    m1 = np.concatenate(margins1_list, axis=0)
    s2 = np.concatenate(scores2_list, axis=0)
    m2 = np.concatenate(margins2_list, axis=0)
    lens = np.array(lengths_list, dtype=np.int32)

    f_s1 = np.repeat(s1, 16)
    f_s2 = np.repeat(s2, 16)
    auc1 = float(roc_auc_score(gt, f_s1) * 100.0)
    ap1 = float(average_precision_score(gt, f_s1) * 100.0)
    auc2 = float(roc_auc_score(gt, f_s2) * 100.0)
    ap2 = float(average_precision_score(gt, f_s2) * 100.0)

    res = {
        "auc1": auc1, "ap1": ap1, "auc2": auc2, "ap2": ap2,
        "primary": auc1 if dataset == "ucf" else ap2,
        "eval_sec": float(time.time() - t0),
    }

    if compute_dmap:
        dmap_fn = ucf_dmAP if dataset == "ucf" else xd_dmAP
        dmap, iou = dmap_fn(elem_logits2_stack, gtsegments, gtlabels, excludeNormal=False)
        for j in range(5):
            res[f"mAP@{iou[j]:.1f}"] = float(dmap[j])
        res["avg_dmap"] = float(np.mean(dmap[:5]))

    if not compute_diagnostics:
        if save_npz_path:
            os.makedirs(os.path.dirname(save_npz_path) or ".", exist_ok=True)
            np.savez_compressed(save_npz_path, scores1=s1, margins1=m1, scores2=s2, margins2=m2, lengths=lens)
        return res

    # Detailed breakdown on the dataset's primary branch (C for UCF, A for XD)
    p_scores = s1 if dataset == "ucf" else s2
    p_margins = m1 if dataset == "ucf" else m2
    f_ps = np.repeat(p_scores, 16)
    res.update(_recall_at_fpr_limits(gt, f_ps))

    # Subset & Within-Video AUC by duration + Context Shift audit
    pm, cm, am = [], [], []
    w_all, w_short, w_med, w_long = [], [], [], []
    abn_f = np.zeros(len(gt), dtype=bool)
    norm_f = np.zeros(len(gt), dtype=bool)
    os_, of_ = 0, 0
    for L in lens:
        L = int(L)
        vm, vs = p_margins[os_:os_ + L], p_scores[os_:os_ + L]
        gf = gt[of_:of_ + L * 16]
        gs = gf.reshape(L, 16).mean(axis=1)
        if gf.sum() == 0:
            pm.append(vm)
            norm_f[of_:of_ + L * 16] = True
        else:
            abn_f[of_:of_ + L * 16] = True
            nm, amk = (gs == 0), (gs > 0)
            if nm.sum(): cm.append(vm[nm])
            if amk.sum(): am.append(vm[amk])
            if gf.sum() < len(gf):
                wa = float(roc_auc_score(gf, np.repeat(vs, 16)) * 100.0)
                w_all.append(wa)
                ratio = float(gf.mean())
                if ratio < 0.10: w_short.append(wa)
                elif ratio < 0.35: w_med.append(wa)
                else: w_long.append(wa)
        os_ += L
        of_ += L * 16

    res["auc_a"] = float(roc_auc_score(gt[abn_f], f_ps[abn_f]) * 100.0)
    res["ap_a"] = float(average_precision_score(gt[abn_f], f_ps[abn_f]) * 100.0)
    res["far_n"] = float((f_ps[norm_f] >= 0.5).mean() * 100.0) if norm_f.any() else 0.0
    res["within_auc"] = float(np.mean(w_all)) if w_all else 0.0
    res["within_auc_short"] = float(np.mean(w_short)) if w_short else 0.0
    res["within_auc_med"] = float(np.mean(w_med)) if w_med else 0.0
    res["within_auc_long"] = float(np.mean(w_long)) if w_long else 0.0

    if pm and cm:
        pm_all = np.concatenate(pm)
        cm_all = np.concatenate(cm)
        mu_p, sd_p = float(pm_all.mean()), max(float(pm_all.std()), 1e-4)
        res["ctx_shift_sigma"] = float((cm_all.mean() - mu_p) / sd_p)
        res["ctx_exceed_2sigma_pct"] = float((cm_all > mu_p + 2.0 * sd_p).mean() * 100.0)
    if gcn_bleeds:
        res["gcn_bg_bleeding_pct"] = float(np.mean(gcn_bleeds) * 100.0)
    if kappas:
        res["mean_shrinkage_kappa"] = float(np.mean(kappas))

    if save_npz_path:
        os.makedirs(os.path.dirname(save_npz_path) or ".", exist_ok=True)
        np.savez_compressed(
            save_npz_path,
            scores1=s1, margins1=m1, scores2=s2, margins2=m2, lengths=lens
        )
    return res
