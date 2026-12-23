from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from clip import clip
from utils.layers import GraphConvolution, DistanceAdj
from utils.clutter_cancellation import ShrinkageClutterCanceller, build_innovation_adjacency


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
                 scid_graph_tau: float = 0.25):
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

        # Only instantiate clutter canceller when any SCID path uses it -> keeps baseline state_dict 100% clean
        self._uses_scid_prior = (
            self.scid_clutter
            or self.scid_innov_graph
            or (self.scid_asym_prompt != "off")
        )
        if self._uses_scid_prior:
            self.clutter_canceller = ShrinkageClutterCanceller(
                dim=visual_width,
                prior_strength=scid_prior_strength,
                residual_init=0.0,
            )
        else:
            self.clutter_canceller = None

        self.initialize_parameters()

    def load_normal_prior(self, prior_path: str):
        if self.clutter_canceller is not None:
            self.clutter_canceller.load_prior(prior_path)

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
        scsc_out = None
        if self.clutter_canceller is not None:
            scsc_out = self.clutter_canceller(images, effective_pmask)
            if self.scid_clutter:
                images_in = scsc_out["x_fused"]
            else:
                images_in = images
            trust_w = scsc_out["trust_w"]
        else:
            images_in = images
            trust_w = (~effective_pmask).to(dtype=torch.float32)

        position_ids = torch.arange(self.visual_length, device=images.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        images_seq = images_in.permute(1, 0, 2) + frame_position_embeddings

        x, _ = self.temporal((images_seq, padding_mask))
        x = x.permute(1, 0, 2)
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0)

        # Module 2A: Clutter-free innovation graph vs original adj4
        if self.scid_innov_graph:
            adj, h_perp = build_innovation_adjacency(
                x, trust_w, effective_pmask, tau=self.scid_graph_tau
            )
        else:
            adj = self.adj4(x, lengths)
            h_perp = None
            if padding_mask is not None:
                valid = (~padding_mask).to(dtype=adj.dtype)
                adj = adj * valid.unsqueeze(1) * valid.unsqueeze(2)

        disadj = self.disAdj(x.shape[0], x.shape[1]).to(device=x.device, dtype=x.dtype)
        if padding_mask is not None:
            valid = (~padding_mask).to(dtype=disadj.dtype)
            disadj = disadj * valid.unsqueeze(1) * valid.unsqueeze(2)

        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))

        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))

        x = torch.cat((x1, x2), 2)
        x = self.linear(x)
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0)

        self.last_aux = {
            "adj": adj.detach(),
            "trust_w": trust_w.detach(),
            "kappa": scsc_out["kappa"].detach() if scsc_out is not None else None,
            "e_perp": scsc_out["e_perp"].detach() if scsc_out is not None else None,
            "h_perp": h_perp.detach() if h_perp is not None else None,
        }
        return x

    def encode_textprompt(self, text):
        device = self.text_prompt_embeddings.weight.device
        word_tokens = clip.tokenize(text).to(device)
        word_embedding = self.clipmodel.encode_token(word_tokens)
        text_embeddings = self.text_prompt_embeddings(torch.arange(77, device=device)).unsqueeze(0).repeat([len(text), 1, 1])
        text_tokens = torch.zeros(len(text), 77, device=device)

        for i in range(len(text)):
            ind = torch.argmax(word_tokens[i], -1)
            text_embeddings[i, 0] = word_embedding[i, 0]
            text_embeddings[i, self.prompt_prefix + 1: self.prompt_prefix + ind] = word_embedding[i, 1: ind]
            text_embeddings[i, self.prompt_prefix + ind + self.prompt_postfix] = word_embedding[i, ind]
            text_tokens[i, self.prompt_prefix + ind + self.prompt_postfix] = word_tokens[i, ind]

        text_features = self.clipmodel.encode_text(text_embeddings, text_tokens)
        return text_features

    def forward(self, visual, padding_mask, text, lengths):
        visual_features = self.encode_video(visual, padding_mask, lengths)
        padding_mask = self._resolve_padding_mask(
            padding_mask, lengths, visual_features.shape[0], visual_features.device)
        if padding_mask is not None:
            visual_features = visual_features.masked_fill(
                padding_mask.unsqueeze(-1), 0)
        logits1 = self.classifier(visual_features + self.mlp2(visual_features))
        if padding_mask is not None:
            logits1 = logits1.masked_fill(padding_mask.unsqueeze(-1), 0)

        text_features_ori = self.encode_textprompt(text)

        if self.scid_asym_prompt == "off":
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
            anom_ctx = fg_attn.expand(B, C - 1, D)

            if self.scid_asym_prompt == "dual":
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
                # "fg_only": keep Class 0 (Normal) strictly anchored at static text_features_ori[0]
                norm_ctx = torch.zeros(B, 1, D, device=visual_features.device, dtype=visual_features.dtype)

            ctx = torch.cat([norm_ctx, anom_ctx], dim=1)  # [B, C, D]
            text_features = base_text + ctx
            text_features = text_features + self.mlp1(text_features)

        visual_features_norm = visual_features / visual_features.norm(
            dim=-1, keepdim=True).clamp_min(1e-6)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        text_features_norm = text_features_norm.permute(0, 2, 1)
        logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07
        if padding_mask is not None:
            logits2 = logits2.masked_fill(padding_mask.unsqueeze(-1), 0)

        return text_features_ori, logits1, logits2
