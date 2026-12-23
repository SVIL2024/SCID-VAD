import os
import re
import numpy as np
import torch
import torch.utils.data as data
import pandas as pd
import utils.tools as tools


def resolve_feature_path(path: str) -> str:
    """Resolve WSL /mnt/<drive>/... paths transparently on Windows."""
    if os.path.exists(path):
        return path
    if os.name == 'nt':
        m = re.match(r'^/mnt/([a-zA-Z])/(.*)$', path)
        if m:
            win_path = f"{m.group(1).upper()}:/{m.group(2)}"
            if os.path.exists(win_path):
                return win_path
    return path


def _default_cache_dir() -> str:
    env_dir = os.environ.get("SCID_PACKED_CACHE_DIR", "").strip()
    if env_dir:
        return env_dir
    cand = r"E:\kak\EDSS\.cache\packed_features"
    if os.path.isdir(cand):
        return cand
    return ""


def _infer_cache_name(file_path: str, test_mode: bool) -> str:
    base = os.path.basename(file_path).lower()
    if "ucf" in base:
        return "ucf_test" if test_mode else "ucf_train"
    if "xd" in base:
        return "xd_test" if test_mode else "xd_train"
    return ""


class PackedFeatureStore:
    """Read-only memory-mapped flat feature store (bit-exact with tools.process_feat/process_split)."""

    def __init__(self, cache_root: str, split_name: str, expected_rows: int):
        split_dir = os.path.join(cache_root, split_name)
        meta_path = os.path.join(split_dir, "meta.npz")
        bin_path = os.path.join(split_dir, "features.bin")
        if not (os.path.isfile(meta_path) and os.path.isfile(bin_path)):
            raise FileNotFoundError(f"Missing packed cache in {split_dir}")
        meta = np.load(meta_path)
        self.offsets = meta["offsets"]
        self.lengths = meta["lengths"]
        self.feat_dim = int(meta["feat_dim"])
        self.clip_dim = int(meta["clip_dim"])
        self.is_test = bool(meta["is_test"])
        if len(self.lengths) != expected_rows:
            raise ValueError(
                f"Packed cache row count mismatch for {split_name}: "
                f"{len(self.lengths)} vs CSV {expected_rows}"
            )
        total_rows = int(self.offsets[-1])
        self.data = np.memmap(bin_path, dtype=np.float32, mode="r", shape=(total_rows, self.feat_dim))

    def get_processed(self, orig_idx: int, clip_dim: int):
        s = int(self.offsets[orig_idx])
        e = int(self.offsets[orig_idx + 1])
        length = int(self.lengths[orig_idx])
        arr = np.array(self.data[s:e], dtype=np.float32, copy=True)
        if not self.is_test:
            if clip_dim != self.clip_dim:
                return tools.process_feat(arr, clip_dim)
            if length < clip_dim:
                padded = np.zeros((clip_dim, self.feat_dim), dtype=np.float32)
                padded[:length] = arr
                return padded, length
            return arr, length
        return tools.process_split(arr, clip_dim)


def _maybe_load_store(file_path: str, test_mode: bool, expected_rows: int):
    if os.environ.get("SCID_DISABLE_PACKED_CACHE", "0") == "1":
        return None
    cache_dir = _default_cache_dir()
    if not cache_dir:
        return None
    split_name = _infer_cache_name(file_path, test_mode)
    if not split_name:
        return None
    try:
        return PackedFeatureStore(cache_dir, split_name, expected_rows)
    except (FileNotFoundError, ValueError):
        return None


class UCFDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict, normal: bool = False):
        full_df = pd.read_csv(file_path)
        self.store = _maybe_load_store(file_path, test_mode, len(full_df))
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map
        self.normal = normal
        if normal is True and test_mode is False:
            sub = full_df.loc[full_df['label'] == 'Normal']
        elif test_mode is False:
            sub = full_df.loc[full_df['label'] != 'Normal']
        else:
            sub = full_df
        self.orig_indices = sub.index.to_numpy(dtype=np.int64)
        self.df = sub.reset_index(drop=True)

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        if self.store is not None:
            clip_feature, clip_length = self.store.get_processed(int(self.orig_indices[index]), self.clip_dim)
        else:
            path = resolve_feature_path(self.df.loc[index]['path'])
            clip_feature = np.load(path)
            if self.test_mode is False:
                clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
            else:
                clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]['label']
        return clip_feature, clip_label, clip_length


class XDDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict):
        full_df = pd.read_csv(file_path)
        self.store = _maybe_load_store(file_path, test_mode, len(full_df))
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map
        self.orig_indices = full_df.index.to_numpy(dtype=np.int64)
        self.df = full_df.reset_index(drop=True)

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        if self.store is not None:
            clip_feature, clip_length = self.store.get_processed(int(self.orig_indices[index]), self.clip_dim)
        else:
            path = resolve_feature_path(self.df.loc[index]['path'])
            clip_feature = np.load(path)
            if self.test_mode is False:
                clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
            else:
                clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]['label']
        return clip_feature, clip_label, clip_length
