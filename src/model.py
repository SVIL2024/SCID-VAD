from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from clip import clip
from utils.layers import GraphConvolution, DistanceAdj
from utils.clutter_cancellation import (
    ShrinkageClutterCanceller, build_innovation_adjacency, compute_log_doppler_snr,
)


class LayerNorm(nn.LayerNorm):

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor, padding_mask: torch.Tensor):
        padding_mask = padding_mask.to(dtype=bool, device=x.device) if padding_mask is not None else None
        self.attn_mask = self.attn_mask.to(device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, key_padding_mask=padding_mask, attn_mask=self.attn_mask)[0]

    def forward(self, x):
        x, padding_mask = x
        x = x + self.attention(self.ln_1(x), padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return (x, padding_mask)


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class CLIPVAD(nn.Module):
    def __init__(self,
                 num_class: int,
                 embed_dim: int,
                 visual_length: int,
                 visual_width: int,
                 visual_head: int,
                 visual_layers: int,
                 attn_window: int,
                 prompt_prefix: int,
                 prompt_postfix: int,
                 device,
                 scid_clutter: bool = False,
                 scid_innov_graph: bool = False,
                 scid_asym_prompt: str = "off",
                 scid_prior_strength: float = 8.0,
                 scid_graph_tau: float = 0.0,
                 scid_clutter_rank: int = 0,
                 scid_energy_preserve: bool = False,
                 scid_mti: bool = False,
                 scid_mti_window: int = 9,
                 scid_vattn_mode: str = "orig",
                 scid_zero_mlp1: bool = False,
                 origin_backbone: bool = False,
                 scid_pulse_rank: int = 0,
                 scid_dyngate: bool = False,
                 scid_graph_mode: str = "sqrelu",
                 scid_doppler_head: str = "off",
                 scid_local_mti_rank: int = 0,
                 scid_force_prior: bool = False):
        super().__init__()

        self.num_class = num_class
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.attn_window = attn_window
        self.prompt_prefix = prompt_prefix
        self.prompt_postfix = prompt_postfix
        self.device = device

        # SCID feature flags (all off by default -> exact bit-compatible baseline VadCLIP)
        self.scid_clutter = bool(scid_clutter)
        self.scid_innov_graph = bool(scid_innov_graph)
        if isinstance(scid_asym_prompt, bool):
            self.scid_asym_prompt = "dual" if scid_asym_prompt else "off"
        else:
            self.scid_asym_prompt = str(scid_asym_prompt)
        self.scid_graph_tau = float(scid_graph_tau)
        self.scid_vattn_mode = str(scid_vattn_mode)
        self.scid_zero_mlp1 = bool(scid_zero_mlp1)
        self.origin_backbone = bool(origin_backbone)
        self.scid_pulse_rank = int(scid_pulse_rank)
        self.scid_dyngate = bool(scid_dyngate)
        self.scid_graph_mode = str(scid_graph_mode)
        self.scid_doppler_head = str(scid_doppler_head)
        self.scid_local_mti_rank = int(scid_local_mti_rank)
        self.scid_force_prior = bool(scid_force_prior)
        self.last_aux = {}

        self.temporal = Transformer(
            width=visual_width,
            layers=visual_layers,
            heads=visual_head,
            attn_mask=self.build_attention_mask(self.attn_window)
        )

        width = int(visual_width / 2)
        self.gc1 = GraphConvolution(visual_width, width, residual=True)
        self.gc2 = GraphConvolution(width, width, residual=True)
        self.gc3 = GraphConvolution(visual_width, width, residual=True)
        self.gc4 = GraphConvolution(width, width, residual=True)
        self.disAdj = DistanceAdj()
        self.linear = nn.Linear(visual_width, visual_width)
        self.gelu = QuickGELU()

        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.mlp2 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.classifier = nn.Linear(visual_width, 1)

        self.clipmodel, _ = clip.load("ViT-B/16", device)
        for clip_param in self.clipmodel.parameters():
            clip_param.requires_grad = False

        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)
        self.text_prompt_embeddings = nn.Embedding(77, self.embed_dim)

        # 1. Run exact original VadCLIP parameter initialization FIRST (preserves 100% bit-exact RNG stream!)
        self.initialize_parameters()
        if self.scid_zero_mlp1:
            nn.init.zeros_(self.mlp1.c_proj.weight)
            nn.init.zeros_(self.mlp1.c_proj.bias)

        # 2. Instantiate SCID-only modules inside isolated fork_rng() so shared backbone weights
        #    AND subsequent DataLoader shuffle order remain 100% BIT-EXACT PAIRED across all ablations!
        self._uses_scid_prior = (
            self.scid_clutter
            or self.scid_innov_graph
            or (self.scid_asym_prompt != "off")
            or (self.scid_vattn_mode == "declutter_gated")
            or (self.scid_pulse_rank > 0)
            or self.scid_dyngate
            or self.scid_force_prior
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202601)
            if self._uses_scid_prior:
                self.clutter_canceller = ShrinkageClutterCanceller(
                    dim=visual_width,
                    prior_strength=scid_prior_strength,
                    residual_init=0.0,
                    adapter_rank=scid_clutter_rank,
                    energy_preserve=scid_energy_preserve,
                    use_mti=scid_mti,
                    mti_window=scid_mti_window,
                    pulse_rank=scid_pulse_rank,
                )
            else:
                self.clutter_canceller = None

            if self.scid_dyngate:
                self.dyngate_c = nn.Linear(visual_width, 4)
                self.dyngate_a = nn.Linear(visual_width, 4)
                nn.init.zeros_(self.dyngate_c.weight)
                nn.init.zeros_(self.dyngate_c.bias)
                nn.init.zeros_(self.dyngate_a.weight)
                nn.init.zeros_(self.dyngate_a.bias)
            else:
                self.dyngate_c = None
                self.dyngate_a = None

            if self.scid_vattn_mode == "declutter_gated":
                self.vattn_gate = nn.Parameter(torch.tensor(0.0))
            else:
                self.vattn_gate = None

            # Frozen train-normal log-Doppler prior buffers (0 trainable params, 0 drift, 0 test data)
            self._uses_doppler = (self.scid_doppler_head != "off") or (self.scid_local_mti_rank > 0)
            if self._uses_doppler:
                self.register_buffer("dop_mu_lv1", torch.tensor(0.0))
                self.register_buffer("dop_sd_lv1", torch.tensor(1.0))
                self.register_buffer("dop_mu_lm5", torch.tensor(0.0))
                self.register_buffer("dop_sd_lm5", torch.tensor(1.0))
                self.register_buffer("dop_ready", torch.tensor(False))

            # Positive-polarity monotonic Doppler calibration head (sign-flip immune!)
            if self.scid_doppler_head in ("scalar", "gated"):
                self.raw_dop_c = nn.Parameter(torch.tensor(-3.5))  # softplus(-3.5) ~ 0.030
                self.raw_dop_a = nn.Parameter(torch.tensor(-3.5))
                if self.scid_doppler_head == "gated":
                    self.dop_gate_c = nn.Linear(visual_width, 1)
                    self.dop_gate_a = nn.Linear(visual_width, 1)
                    nn.init.zeros_(self.dop_gate_c.weight)
                    nn.init.zeros_(self.dop_gate_c.bias)
                    nn.init.zeros_(self.dop_gate_a.weight)
                    nn.init.zeros_(self.dop_gate_a.bias)
                else:
                    self.dop_gate_c = None
                    self.dop_gate_a = None
            else:
                self.raw_dop_c = None
                self.raw_dop_a = None
                self.dop_gate_c = None
                self.dop_gate_a = None

            # Local clutter-immune 2-pulse + MTI-5 residual adapter (no global-mean x_perp inversion!)
            if self.scid_local_mti_rank > 0:
                self.lmti_down = nn.Linear(visual_width * 2, self.scid_local_mti_rank)
                self.lmti_up = nn.Linear(self.scid_local_mti_rank, visual_width)
                nn.init.zeros_(self.lmti_up.weight)
                nn.init.zeros_(self.lmti_up.bias)
            else:
                self.lmti_down = None
                self.lmti_up = None

    def load_normal_prior(self, prior_path: str):
        if self.clutter_canceller is not None:
            self.clutter_canceller.load_prior(prior_path)

    def load_doppler_prior(self, doppler_prior_path: str):
        if not self._uses_doppler:
            return
        if not doppler_prior_path:
            raise FileNotFoundError("Doppler prior path is empty")
        p = torch.load(doppler_prior_path, map_location="cpu", weights_only=False)
        dev = self.dop_mu_lv1.device
        self.dop_mu_lv1.copy_(p["mu_lv1"].to(device=dev, dtype=torch.float32))
        self.dop_sd_lv1.copy_(p["sd_lv1"].to(device=dev, dtype=torch.float32).clamp_min(1e-3))
        self.dop_mu_lm5.copy_(p["mu_lm5"].to(device=dev, dtype=torch.float32))
        self.dop_sd_lm5.copy_(p["sd_lm5"].to(device=dev, dtype=torch.float32).clamp_min(1e-3))
        self.dop_ready.fill_(True)

    def initialize_parameters(self):
        nn.init.normal_(self.text_prompt_embeddings.weight, std=0.01)
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)

    def build_attention_mask(self, attn_window):
        mask = torch.empty(self.visual_length, self.visual_length)
        mask.fill_(float('-inf'))
        for i in range(int(self.visual_length / attn_window)):
            if (i + 1) * attn_window < self.visual_length:
                mask[i * attn_window: (i + 1) * attn_window, i * attn_window: (i + 1) * attn_window] = 0
            else:
                mask[i * attn_window: self.visual_length, i * attn_window: self.visual_length] = 0
        return mask

    def _resolve_padding_mask(self, padding_mask, lengths, batch_size, device):
        if padding_mask is not None:
            padding_mask = padding_mask.to(device=device, dtype=torch.bool)
            expected_shape = (batch_size, self.visual_length)
            if tuple(padding_mask.shape) != expected_shape:
                raise ValueError(
                    f"padding_mask must have shape {expected_shape}, "
                    f"got {tuple(padding_mask.shape)}")
            return padding_mask

        if lengths is None:
            return None

        lengths = torch.as_tensor(lengths, device=device, dtype=torch.long).reshape(-1)
        if lengths.numel() != batch_size:
            raise ValueError(
                f"lengths must have {batch_size} entries, got {lengths.numel()}")
        positions = torch.arange(self.visual_length, device=device).unsqueeze(0)
        return positions >= lengths.unsqueeze(1)

    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1))
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2 / (x_norm_x + 1e-20)
        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                tmp = x2[i]
                adj2 = F.threshold(tmp, 0.7, 0)
                adj2 = soft(adj2)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = x2[i, :seq_len[i], :seq_len[i]]
                adj2 = F.threshold(tmp, 0.7, 0)
                adj2 = soft(adj2)
                output[i, :seq_len[i], :seq_len[i]] = adj2
        return output

    def encode_video(self, images, padding_mask, lengths):
        images = images.to(torch.float)
        if lengths is not None:
            lengths = torch.as_tensor(
                lengths, device=images.device, dtype=torch.long).reshape(-1)
        padding_mask = self._resolve_padding_mask(
            padding_mask, lengths, images.shape[0], images.device)
        effective_pmask = (
            padding_mask if padding_mask is not None
            else torch.zeros(images.shape[0], images.shape[1], device=images.device, dtype=torch.bool)
        )

        # Module 1: compute drift-free normality trust weights & optional clutter-orthogonal input injection
        z_dop = None
        if self._uses_doppler and bool(self.dop_ready.item()):
            z_dop, x_vel_u, x_m5_u = compute_log_doppler_snr(
                images, effective_pmask,
                self.dop_mu_lv1, self.dop_sd_lv1, self.dop_mu_lm5, self.dop_sd_lm5,
            )
        scsc_out = None
        if self.clutter_canceller is not None:
            scsc_out = self.clutter_canceller(images, effective_pmask)
            if self.scid_clutter or (self.scid_pulse_rank > 0):
                images_in = scsc_out["x_fused"]
            else:
                images_in = images
            trust_w = scsc_out["trust_w"]
        else:
            images_in = images
            trust_w = (~effective_pmask).to(dtype=torch.float32)

        if self.lmti_down is not None and z_dop is not None:
            vm = (~effective_pmask).unsqueeze(-1).to(images_in.dtype)
            inp2 = torch.cat([x_vel_u, x_m5_u], dim=-1) * vm
            images_in = (images_in.masked_fill(effective_pmask.unsqueeze(-1), 0.0)
                         + self.lmti_up(F.gelu(self.lmti_down(inp2))) * vm)

        position_ids = torch.arange(self.visual_length, device=images.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        images_seq = images_in.permute(1, 0, 2) + frame_position_embeddings

        temp_pmask = None if self.origin_backbone else padding_mask
        x, _ = self.temporal((images_seq, temp_pmask))
        x = x.permute(1, 0, 2)
        if (not self.origin_backbone) and (padding_mask is not None):
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0)

        # Module 2A: Clutter-free innovation graph vs original adj4
        if self.scid_innov_graph:
            adj, h_perp = build_innovation_adjacency(
                x, trust_w, effective_pmask, tau=self.scid_graph_tau, mode=self.scid_graph_mode
            )
        else:
            adj = self.adj4(x, lengths)
            h_perp = None
            if (not self.origin_backbone) and (padding_mask is not None):
                valid = (~padding_mask).to(dtype=adj.dtype)
                adj = adj * valid.unsqueeze(1) * valid.unsqueeze(2)

        disadj = self.disAdj(x.shape[0], x.shape[1]).to(device=x.device, dtype=x.dtype)
        if (not self.origin_backbone) and (padding_mask is not None):
            valid = (~padding_mask).to(dtype=disadj.dtype)
            disadj = disadj * valid.unsqueeze(1) * valid.unsqueeze(2)

        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))

        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))

        x = torch.cat((x1, x2), 2)
        x = self.linear(x)
        if (not self.origin_backbone) and (padding_mask is not None):
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0)

        self.last_aux = {
            "adj": adj.detach(),
            "trust_w": trust_w.detach(),
            "kappa": scsc_out["kappa"].detach() if scsc_out is not None else None,
            "e_perp": scsc_out["e_perp"].detach() if scsc_out is not None else None,
            "h_perp": h_perp.detach() if h_perp is not None else None,
            "e_desc": scsc_out["e_desc"].detach() if scsc_out is not None else None,
            "z_dop": z_dop.detach() if z_dop is not None else None,
        }
        return x

    def encode_textprompt(self, text):
        device = self.text_prompt_embeddings.weight.device
        cache_key = (tuple(text), str(device))
        if not hasattr(self, "_prompt_tok_cache"):
            self._prompt_tok_cache = {}
        cached = self._prompt_tok_cache.get(cache_key)
        if cached is None:
            with torch.no_grad():
                word_tokens = clip.tokenize(text).to(device)
                word_embedding = self.clipmodel.encode_token(word_tokens)
                inds = [int(torch.argmax(word_tokens[i], -1).item()) for i in range(len(text))]
                text_tokens = torch.zeros(len(text), 77, device=device)
                for i, ind in enumerate(inds):
                    text_tokens[i, self.prompt_prefix + ind + self.prompt_postfix] = word_tokens[i, ind]
                pos_idx = torch.arange(77, device=device)
            cached = (word_embedding, inds, text_tokens, pos_idx)
            self._prompt_tok_cache[cache_key] = cached
        word_embedding, inds, text_tokens, pos_idx = cached

        text_embeddings = self.text_prompt_embeddings(pos_idx).unsqueeze(0).repeat([len(text), 1, 1])
        for i, ind in enumerate(inds):
            text_embeddings[i, 0] = word_embedding[i, 0]
            text_embeddings[i, self.prompt_prefix + 1: self.prompt_prefix + ind] = word_embedding[i, 1: ind]
            text_embeddings[i, self.prompt_prefix + ind + self.prompt_postfix] = word_embedding[i, ind]

        text_features = self.clipmodel.encode_text(text_embeddings, text_tokens)
        return text_features

    def forward(self, visual, padding_mask, text, lengths, cached_text_features=None):
        visual_features = self.encode_video(visual, padding_mask, lengths)
        padding_mask = self._resolve_padding_mask(
            padding_mask, lengths, visual_features.shape[0], visual_features.device)
        if (not self.origin_backbone) and (padding_mask is not None):
            visual_features = visual_features.masked_fill(
                padding_mask.unsqueeze(-1), 0)
        logits1 = self.classifier(visual_features + self.mlp2(visual_features))
        if (not self.origin_backbone) and (padding_mask is not None):
            logits1 = logits1.masked_fill(padding_mask.unsqueeze(-1), 0)

        text_features_ori = cached_text_features if cached_text_features is not None else self.encode_textprompt(text)

        if self.scid_asym_prompt == "off":
            if self.scid_vattn_mode == "off":
                # Module 3A: Sever video-level static clutter backdoor completely (video-independent prototypes!)
                tf_adapted = text_features_ori + self.mlp1(text_features_ori)  # [C, D]
                text_features = tf_adapted.unsqueeze(0).expand(visual_features.shape[0], -1, -1)
            elif self.scid_vattn_mode == "declutter_gated":
                # Module 3A-alt: Zero-init clutter-orthogonal innovation prompting (strictly clutter-free, detached logits1)
                B_cur, L_cur, D_cur = visual_features.shape
                valid_v = (
                    (~padding_mask).to(dtype=visual_features.dtype)
                    if padding_mask is not None
                    else torch.ones(B_cur, L_cur, device=visual_features.device, dtype=visual_features.dtype)
                )
                tw = self.last_aux.get("trust_w", valid_v).to(device=visual_features.device, dtype=visual_features.dtype) * valid_v
                tw_sum = tw.sum(dim=1, keepdim=True).clamp_min(1e-6)
                vf_bg = torch.bmm((tw / tw_sum).unsqueeze(1), visual_features)  # [B, 1, D]
                u_bg = vf_bg / vf_bg.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                dvf = (visual_features - vf_bg) * valid_v.unsqueeze(-1)
                vf_perp = (dvf - (dvf * u_bg).sum(dim=-1, keepdim=True) * u_bg) * valid_v.unsqueeze(-1)
                logits_attn = logits1.detach().permute(0, 2, 1)  # detached -> protects C-branch
                visual_attn = logits_attn @ vf_perp
                visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                gate = torch.tanh(self.vattn_gate)
                visual_attn = (gate * visual_attn).expand(B_cur, text_features_ori.shape[0], D_cur)
                text_features = text_features_ori.unsqueeze(0).expand(B_cur, -1, -1) + visual_attn
                text_features = text_features + self.mlp1(text_features)
            else:
                logits_attn = logits1.permute(0, 2, 1)
                visual_attn = logits_attn @ visual_features
                visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                visual_attn = visual_attn.expand(visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])
                text_features = text_features_ori.unsqueeze(0)
                text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
                text_features = text_features + visual_attn
                text_features = text_features + self.mlp1(text_features)
        else:
            # Module 2B: Non-negative masked foreground pooling + asymmetric class prompt modulation
            B, L, D = visual_features.shape
            C = text_features_ori.shape[0]
            valid = (
                (~padding_mask).to(dtype=visual_features.dtype)
                if padding_mask is not None
                else torch.ones(B, L, device=visual_features.device, dtype=visual_features.dtype)
            )
            r_c = logits1.squeeze(-1)  # [B, L]
            if padding_mask is not None:
                r_c_masked = r_c.masked_fill(padding_mask, -1e9)
            else:
                r_c_masked = r_c
            fg_prob = F.softmax(r_c_masked, dim=-1) * valid  # [B, L] >= 0, zero on padded
            fg_attn = torch.bmm(fg_prob.unsqueeze(1), visual_features)  # [B, 1, D]
            fg_attn = fg_attn / fg_attn.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            base_text = text_features_ori.unsqueeze(0).expand(B, C, D)

            # Foreground anomaly confidence gate g_fg in (0, 1): near 0 on pure normal videos, ~1 on abnormal videos!
            # Uses top-k (or soft-weighted) C-branch probability over valid tokens.
            c_prob = torch.sigmoid(r_c) * valid
            fg_gate = (fg_prob * c_prob).sum(dim=-1).view(B, 1, 1)  # expected anomaly prob under fg_prob in (0, 1)

            if self.scid_asym_prompt in ("gated_dual", "gated_fg"):
                anom_ctx = (fg_gate * fg_attn).expand(B, C - 1, D)
            else:
                anom_ctx = fg_attn.expand(B, C - 1, D)

            if self.scid_asym_prompt in ("dual", "gated_dual"):
                # Class 0 (Normal) adapts ONLY to trusted normal-background context, gated by (1 - kappa_v)
                trust_w = self.last_aux.get("trust_w", valid).to(device=visual_features.device, dtype=visual_features.dtype) * valid
                kappa = self.last_aux.get("kappa", None)
                w_sum = trust_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
                bg_prob = trust_w / w_sum  # [B, L]
                bg_attn = torch.bmm(bg_prob.unsqueeze(1), visual_features)  # [B, 1, D]
                bg_attn = bg_attn / bg_attn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                if kappa is not None:
                    bg_gate = (1.0 - kappa.to(device=visual_features.device, dtype=visual_features.dtype)).view(B, 1, 1)
                else:
                    bg_gate = torch.ones(B, 1, 1, device=visual_features.device, dtype=visual_features.dtype)
                norm_ctx = bg_gate * bg_attn  # [B, 1, D]
            else:
                # "fg_only" / "gated_fg": keep Class 0 (Normal) strictly anchored at static text_features_ori[0]
                norm_ctx = torch.zeros(B, 1, D, device=visual_features.device, dtype=visual_features.dtype)

            ctx = torch.cat([norm_ctx, anom_ctx], dim=1)  # [B, C, D]
            text_features = base_text + ctx
            text_features = text_features + self.mlp1(text_features)

        visual_features_norm = visual_features / visual_features.norm(
            dim=-1, keepdim=True).clamp_min(1e-6)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        text_features_norm = text_features_norm.permute(0, 2, 1)
        logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07
        if self.scid_dyngate and self.last_aux.get("e_desc") is not None:
            # Zero-mean relative multi-scale innovation energy e_rel: [z_scsc, z_vel, z_mti5, z_mti15]
            e_rel = self.last_aux["e_desc"][..., 4:8].to(device=visual_features.device, dtype=visual_features.dtype)
            gc = 0.5 * torch.tanh(self.dyngate_c(visual_features_norm))  # [B, L, 4], exact 0 at init
            ga = 0.5 * torch.tanh(self.dyngate_a(visual_features_norm))  # [B, L, 4], exact 0 at init
            dl1 = (gc * e_rel).sum(dim=-1, keepdim=True)  # [B, L, 1]
            da = (ga * e_rel).sum(dim=-1)                 # [B, L]
            if padding_mask is not None:
                dl1 = dl1.masked_fill(padding_mask.unsqueeze(-1), 0.0)
                da = da.masked_fill(padding_mask, 0.0)
            logits1 = logits1 + dl1
            # Subtract da from Class-0 (Normal) logit ONLY -> exact +da on anomaly log-odds, 0% distortion of anomaly classes 1..C-1!
            logits2 = torch.cat([logits2[..., :1] - da.unsqueeze(-1), logits2[..., 1:]], dim=-1)
        if self.raw_dop_c is not None and self.last_aux.get("z_dop") is not None:
            zd = self.last_aux["z_dop"].to(device=visual_features.device, dtype=visual_features.dtype)
            beta_c = F.softplus(self.raw_dop_c).to(visual_features.dtype)
            beta_a = F.softplus(self.raw_dop_a).to(visual_features.dtype)
            if self.dop_gate_c is not None:
                # Strictly positive appearance-conditioned semantic gate in (0, 2) (0-init -> 1.0)
                gc_d = 2.0 * torch.sigmoid(self.dop_gate_c(visual_features_norm)).squeeze(-1)
                ga_d = 2.0 * torch.sigmoid(self.dop_gate_a(visual_features_norm)).squeeze(-1)
            else:
                gc_d = 1.0
                ga_d = 1.0
            dl1_d = (beta_c * gc_d * zd).unsqueeze(-1)
            da_d = beta_a * ga_d * zd
            if padding_mask is not None:
                dl1_d = dl1_d.masked_fill(padding_mask.unsqueeze(-1), 0.0)
                da_d = da_d.masked_fill(padding_mask, 0.0)
            logits1 = logits1 + dl1_d
            logits2 = torch.cat([logits2[..., :1] - da_d.unsqueeze(-1), logits2[..., 1:]], dim=-1)
        if (not self.origin_backbone) and (padding_mask is not None):
            logits2 = logits2.masked_fill(padding_mask.unsqueeze(-1), 0)

        # Compute differentiable static-clutter prototype response for STAP Null-Steering (training-only aux)
        if self.training and self.last_aux is not None:
            B_cur, L_cur, D_cur = visual_features.shape
            valid_f = (
                (~padding_mask).to(dtype=visual_features.dtype)
                if padding_mask is not None
                else torch.ones(B_cur, L_cur, device=visual_features.device, dtype=visual_features.dtype)
            )
            tw = self.last_aux.get("trust_w", valid_f).to(device=visual_features.device, dtype=visual_features.dtype) * valid_f
            # Clean background prototype weights: combine drift-free semantic trust_w AND detached low-score calm mask!
            # Prevents true anomalies from contaminating h_bg on high-anomaly-share videos (e.g., XD Fighting/Riot).
            r1_det = logits1.detach().squeeze(-1).float()
            r2_det = (torch.logsumexp(logits2.detach().float()[..., 1:], dim=-1) - logits2.detach().float()[..., 0])
            Lv = valid_f.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            def _zscore_valid(r):
                rm = (r * valid_f.float()).sum(dim=1, keepdim=True) / Lv
                rs = torch.sqrt((((r - rm) ** 2) * valid_f.float()).sum(dim=1, keepdim=True) / Lv + 1e-4)
                return ((r - rm) / rs).clamp(-5.0, 5.0)
            z_joint = 0.5 * (_zscore_valid(r1_det) + _zscore_valid(r2_det))
            bg_logits_w = (-z_joint + torch.log(tw.float().clamp_min(1e-4))).masked_fill(
                valid_f < 0.5, -1e9
            )
            bg_prob = F.softmax(bg_logits_w, dim=-1).to(visual_features.dtype) * valid_f  # [B, L]
            # Clutter prototype h_bg [B, 1, D] in shared encoded visual space
            h_bg = torch.bmm(bg_prob.unsqueeze(1), visual_features)  # [B, 1, D]
            bg_logit1 = self.classifier(h_bg + self.mlp2(h_bg)).squeeze(-1).squeeze(-1)  # [B]
            h_bg_norm = h_bg / h_bg.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # [B, 1, D]
            bg_logits2 = (torch.bmm(h_bg_norm, text_features_norm.type(h_bg_norm.dtype)) / 0.07).squeeze(1)  # [B, C]
            # Empirical-Bayes anti-self-cancellation confidence c_v = (1 - kappa_v) * mean_valid(trust_w)
            kappa_v = self.last_aux.get("kappa", None)
            w_mean = tw.sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
            if kappa_v is not None:
                c_v = (1.0 - kappa_v.to(device=visual_features.device, dtype=visual_features.dtype)) * w_mean
            else:
                c_v = w_mean
            self.last_aux["bg_logit1"] = bg_logit1
            self.last_aux["bg_logits2"] = bg_logits2
            self.last_aux["c_v"] = c_v.detach()
            self.last_aux["text_features_final"] = text_features

        return text_features_ori, logits1, logits2
