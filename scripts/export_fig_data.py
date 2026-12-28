"""Export compact real-data bundles from win10-3090ti for publication figures (0 fake curves!)."""
import os, sys, numpy as np, pandas as pd, torch, torch.nn.functional as F
ROOT = os.environ.get("SCID_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
from model import CLIPVAD
from utils.dataset import UCFDataset, XDDataset
from utils.tools import get_batch_mask, get_prompt_text
from utils.clutter_cancellation import compute_log_doppler_snr

CACHE = os.environ.get("SCID_PACKED_CACHE_DIR", r"E:\kak\EDSS\.cache\packed_features")
OUT_DIR = os.path.join(ROOT, "artifacts", "final_5d_v2")
os.makedirs(OUT_DIR, exist_ok=True)

UCF_MAP = {'Normal':'Normal','Abuse':'Abuse','Arrest':'Arrest','Arson':'Arson','Assault':'Assault','Burglary':'Burglary','Explosion':'Explosion','Fighting':'Fighting','RoadAccidents':'RoadAccidents','Robbery':'Robbery','Shooting':'Shooting','Shoplifting':'Shoplifting','Stealing':'Stealing','Vandalism':'Vandalism'}
XD_MAP = {'A':'normal','B1':'fighting','B2':'shooting','B4':'riot','B5':'abuse','B6':'car accident','G':'explosion'}

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = {}

    # 1. Sampled real pure-normal log-Doppler distributions (UCF vs XD, 50k snippets each, train ONLY)
    for ds_name, split, csv_rel, n_lbl, dp_name in [
        ("ucf", "ucf_train", "list/ucf_CLIP_rgb.csv", "Normal", "ucf_doppler_prior.pt"),
        ("xd",  "xd_train",  "list/xd_CLIP_rgb.csv",  "A",      "xd_doppler_prior.pt"),
    ]:
        df = pd.read_csv(csv_rel)
        meta = np.load(os.path.join(CACHE, split, "meta.npz"))
        offs, lens = meta["offsets"], meta["lengths"]
        data = np.memmap(os.path.join(CACHE, split, "features.bin"), dtype=np.float32, mode="r", shape=(int(offs[-1]), int(meta["feat_dim"])))
        dp = torch.load(os.path.join(CACHE, dp_name), map_location="cpu", weights_only=False)
        n_idx = np.where(df["label"].astype(str) == n_lbl)[0]
        rng = np.random.default_rng(2026)
        pick = rng.choice(n_idx, size=min(400, len(n_idx)), replace=False)
        v1_s, lv1_s, z_s = [], [], []
        for k in pick:
            L = int(lens[k])
            if L < 2: continue
            x = torch.from_numpy(np.array(data[offs[k]:offs[k+1]], dtype=np.float32))
            d = (x[1:] - x[:-1]).norm(dim=-1)
            v = torch.zeros(L); c = torch.zeros(L)
            v[:-1] += d; c[:-1] += 1; v[1:] += d; c[1:] += 1
            v1 = v / c.clamp_min(1.0)
            lv1 = torch.log1p(v1)
            z = (lv1 - dp["mu_lv1"]) / dp["sd_lv1"]
            v1_s.append(v1.numpy()); lv1_s.append(lv1.numpy()); z_s.append(z.numpy())
        payload[f"{ds_name}_norm_v1"] = np.concatenate(v1_s)[:50000]
        payload[f"{ds_name}_norm_lv1"] = np.concatenate(lv1_s)[:50000]
        payload[f"{ds_name}_norm_zv1"] = np.concatenate(z_s)[:50000]

    # 2. Extract real UCF adjacency matrices (Baseline adj4 vs SCID A_innov) + z_dop for selected clips
    ds_u = UCFDataset(256, "list/ucf_CLIP_rgbtest.csv", True, UCF_MAP)
    pt_u = get_prompt_text(UCF_MAP)
    gt_u = np.load("list/gt_ucf.npy")
    # Compute offsets
    offs_u = [0]
    for i in range(len(ds_u)):
        offs_u.append(offs_u[-1] + int(ds_u[i][2]) * 16)

    m_base = CLIPVAD(14, 512, 256, 512, 1, 2, 8, 10, 10, device, origin_backbone=False).to(device)
    m_base.load_state_dict(torch.load("artifacts/probe_c/ucf/base_clean_rest/best.pth", map_location=device, weights_only=False), strict=True)
    m_base.eval()

    m_scid = CLIPVAD(14, 512, 256, 512, 1, 2, 8, 10, 10, device, origin_backbone=False,
                     scid_innov_graph=True, scid_graph_mode="adapt_mean", scid_doppler_head="gated").to(device)
    m_scid.load_normal_prior(os.path.join(CACHE, "ucf_normal_prior.pt"))
    m_scid.load_doppler_prior(os.path.join(CACHE, "ucf_doppler_prior.pt"))
    m_scid.load_state_dict(torch.load("artifacts/round4_v2/ucf/r4a_w10_st025_n0/best.pth", map_location=device, weights_only=False), strict=True)
    m_scid.eval()

    for idx_tag, idx in [("road10", 62), ("expl29", 47), ("shop49", 129), ("road17", 66)]:
        vis, _, L = ds_u[idx]
        L = int(L)
        vis_b = vis.unsqueeze(0).to(device)
        lengths = torch.tensor([L], dtype=torch.long)
        pm = get_batch_mask(lengths, 256).to(device)
        gf = gt_u[offs_u[idx]:offs_u[idx+1]]
        ys = gf.reshape(L, 16).max(axis=1)
        with torch.no_grad():
            _, l1b, _ = m_base(vis_b, pm, pt_u, lengths)
            _, l1s, _ = m_scid(vis_b, pm, pt_u, lengths)
            zd, _, _ = compute_log_doppler_snr(vis_b, pm, m_scid.dop_mu_lv1, m_scid.dop_sd_lv1, m_scid.dop_mu_lm5, m_scid.dop_sd_lm5)
        payload[f"{idx_tag}_gt"] = ys.astype(np.float32)
        payload[f"{idx_tag}_base"] = torch.sigmoid(l1b[0, :L, 0]).cpu().numpy()
        payload[f"{idx_tag}_scid"] = torch.sigmoid(l1s[0, :L, 0]).cpu().numpy()
        payload[f"{idx_tag}_zdop"] = zd[0, :L].cpu().numpy()
        payload[f"{idx_tag}_adj_base"] = m_base.last_aux["adj"][0, :L, :L].cpu().numpy()
        payload[f"{idx_tag}_adj_scid"] = m_scid.last_aux["adj"][0, :L, :L].cpu().numpy()

    # 3. Also export real XD explosion clip (idx=471)
    ds_x = XDDataset(256, "list/xd_CLIP_rgbtest.csv", True, XD_MAP)
    pt_x = get_prompt_text(XD_MAP)
    gt_x = np.load("list/gt.npy")
    offs_x = [0]
    for i in range(len(ds_x)):
        offs_x.append(offs_x[-1] + int(ds_x[i][2]) * 16)
    m_xb = CLIPVAD(7, 512, 256, 512, 1, 1, 64, 10, 10, device, origin_backbone=False).to(device)
    m_xb.load_state_dict(torch.load("artifacts/final_5d_v2/xd/base_10ep/best.pth", map_location=device, weights_only=False), strict=True)
    m_xb.eval()
    m_xs = CLIPVAD(7, 512, 256, 512, 1, 1, 64, 10, 10, device, origin_backbone=False,
                     scid_innov_graph=True, scid_graph_mode="adapt_mean", scid_doppler_head="gated").to(device)
    m_xs.load_normal_prior(os.path.join(CACHE, "xd_normal_prior.pt"))
    m_xs.load_doppler_prior(os.path.join(CACHE, "xd_doppler_prior.pt"))
    m_xs.load_state_dict(torch.load("artifacts/final_5d_v2/xd/full_10ep/best.pth", map_location=device, weights_only=False), strict=True)
    m_xs.eval()
    for idx_tag, idx in [("xd_expl", 471), ("xd_shoot", 179)]:
        vis, _, L = ds_x[idx]
        L = int(L)
        vis_b = vis.unsqueeze(0).to(device)
        lengths = torch.tensor([L], dtype=torch.long)
        pm = get_batch_mask(lengths, 256).to(device)
        gf = gt_x[offs_x[idx]:offs_x[idx+1]]
        ys = gf.reshape(L, 16).max(axis=1)
        with torch.no_grad():
            _, _, l2b = m_xb(vis_b, pm, pt_x, lengths)
            _, _, l2s = m_xs(vis_b, pm, pt_x, lengths)
            zd, _, _ = compute_log_doppler_snr(vis_b, pm, m_xs.dop_mu_lv1, m_xs.dop_sd_lv1, m_xs.dop_mu_lm5, m_xs.dop_sd_lm5)
        payload[f"{idx_tag}_gt"] = ys.astype(np.float32)
        payload[f"{idx_tag}_base"] = (1.0 - torch.softmax(l2b[0, :L], dim=-1)[:, 0]).cpu().numpy()
        payload[f"{idx_tag}_scid"] = (1.0 - torch.softmax(l2s[0, :L], dim=-1)[:, 0]).cpu().numpy()
        payload[f"{idx_tag}_zdop"] = zd[0, :L].cpu().numpy()

    out_npz = os.path.join(OUT_DIR, "fig_data_bundle.npz")
    np.savez_compressed(out_npz, **payload)
    print("Exported real figure data bundle ->", out_npz, "keys=", len(payload))

if __name__ == "__main__":
    main()
