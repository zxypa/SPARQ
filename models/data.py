from __future__ import annotations

import numpy as np
import os
import sys
from pathlib import Path
import torch
from .config import SCENARIOS, BURN_IN
PKG = Path(os.environ['RESCP_ROOT']).resolve() / 'reservoir_conformal_prediction'
sys.path[:0] = [str(PKG), str(PKG.parent)]
from tsl.data import BatchMap, BatchMapItem, SpatioTemporalDataModule, SpatioTemporalDataset
from tsl.data.datamodule.splitters import FixedIndicesSplitter
from tsl.data.preprocessing import StandardScaler
from src.lib.utils.data_utils import parse_and_filter_indices
import run_RExCP_sampling as official
def _align_node_order(frame, reference_columns):

    if frame is None or frame.columns.nlevels == 0:
        return frame
    ref_nodes = [str(x) for x in reference_columns.get_level_values(0)]
    cur_nodes = [str(x) for x in frame.columns.get_level_values(0)]
    if cur_nodes == ref_nodes or set(cur_nodes) != set(ref_nodes):
        return frame
    if len(set(cur_nodes)) != len(cur_nodes):
        return frame
    pos = {n: i for i, n in enumerate(cur_nodes)}
    return frame.iloc[:, [pos[n] for n in ref_nodes]]

def _load_dataset(eid: str):

    exp = SCENARIOS[eid]
    os.chdir(PKG)          # official dataset loaders use paths relative to the package
    local_dir = PKG / exp["src_dir"]
    import pandas as pd
    import yaml

    residuals_input = pd.read_hdf(local_dir / "residuals.h5", key="input")
    residuals_target = pd.read_hdf(local_dir / "residuals.h5", key="target")
    with open(local_dir / "config.yaml", "r", encoding="utf-8") as fp:
        src_config = yaml.load(fp, Loader=yaml.FullLoader)

    if exp.get("clip_residuals"):
        lo = residuals_input.quantile(0.005, axis=0)
        hi = residuals_input.quantile(0.995, axis=0)
        residuals_input = residuals_input.clip(lo, hi, axis=1)
        residuals_target = residuals_target.clip(lo, hi, axis=1)

    dataset = official.get_dataset(src_config["dataset"])
    ds_index = dataset.index
    try:
        mask_target = pd.read_hdf(local_dir / "residuals.h5", key="target_mask")
        mask_target = mask_target.reindex(index=dataset.index)
    except KeyError:
        mask_target = None
    indices = np.load(local_dir / "indices.npz")

    ref_cols = dataset.dataframe().columns
    residuals_input = _align_node_order(residuals_input, ref_cols)
    residuals_target = _align_node_order(residuals_target, ref_cols)
    if mask_target is not None:
        mask_target = _align_node_order(mask_target, ref_cols)

    covariates = dict(
        residuals_input=(residuals_input.reindex(index=ds_index), "t n f"),
        residuals_target=(residuals_target.reindex(index=ds_index), "t n f"),
    )
    target_map = BatchMap()
    target_map["y"] = BatchMapItem("residuals_target", synch_mode="horizon",
                                   pattern="t n f", preprocess=False)
    input_map = BatchMap()
    if mask_target is not None:
        input_map["mask_target"] = BatchMapItem(["mask_target"],
                                                synch_mode="horizon", pattern="t n f")
        covariates.update(mask_target=mask_target.astype("bool"))
    inputs_ = ["residuals_input", "target"]
    input_map["x"] = BatchMapItem(inputs_, synch_mode="window", pattern="t n f")

    torch_dataset = SpatioTemporalDataset(
        index=ds_index, target=dataset.dataframe(), mask=dataset.mask,
        covariates=covariates, window=1, stride=src_config["stride"],
        target_map=target_map, input_map=input_map,
        delay=src_config.get("delay", 0), horizon=1,
    )

    calib_raw, test_indices = parse_and_filter_indices(torch_dataset, indices)
    val_len = int(0.1 * len(calib_raw))
    off = int(getattr(torch_dataset, "samples_offset", 0))
    calib_indices, val_indices = (calib_raw[: -val_len - off], calib_raw[-val_len:])
    splitter = FixedIndicesSplitter(train_idxs=calib_indices,
                                    val_idxs=val_indices, test_idxs=test_indices)
    transform = {
        "target": StandardScaler(axis=(0, 1)),
        "residuals_target": StandardScaler(axis=(0, 1)),
        "residuals_input": StandardScaler(axis=(0, 1)),
    }
    dm = SpatioTemporalDataModule(dataset=torch_dataset, scalers=transform,
                                  splitter=splitter, batch_size=64, workers=0)
    dm.setup()

    node_names = [str(x) for x in ref_cols.get_level_values(0)]
    uniq = []
    for nm in node_names:
        if nm not in uniq:
            uniq.append(nm)
    return dict(exp=exp, src_config=src_config, torch_dataset=torch_dataset,
                calib_indices=calib_indices, calib_raw=calib_raw,
                test_indices=test_indices, node_names=uniq)


def _tensor_2d(t: torch.Tensor) -> np.ndarray:
    a = t.detach().cpu().numpy()
    if a.ndim == 3:
        a = a[..., 0]
    return a


def build_range(eid: str, seed: int, stage: str | None = None,
                local_range: tuple[int, int] | None = None,
                need_H: bool = True, verbose: bool = False) -> "Ctx":









    torch.manual_seed(seed)
    np.random.seed(seed)
    pack = _load_dataset(eid)
    exp, src_config = pack["exp"], pack["src_config"]
    torch_dataset = pack["torch_dataset"]
    calib_indices, test_indices = pack["calib_indices"], pack["test_indices"]
    s = SCENARIOS[eid]
    warm = int(s["warm"])
    a0 = int(calib_indices[1])

    if local_range is not None:
        start_local, end_local = int(local_range[0]), int(local_range[1])
    elif stage == "confirm":
        start_local = int(s["score_start"]) + int(s["dev"])
        end_local = start_local + int(s["confirm"])
    elif stage == "tail":
        start_local = int(s["score_start"]) + int(s["dev"]) + int(s["confirm"])
        end_local = int(calib_indices[-1]) + 1 - a0
    elif stage == "test":
        start_local = int(test_indices[0]) - a0
        end_local = int(test_indices[-1]) + 1 - a0
    else:
        raise ValueError("stage or local_range required")

    assert start_local >= warm, (start_local, warm)
    assert end_local > start_local
    end_abs = a0 + end_local
    a1 = end_abs - 1
    assert a0 + warm - 1 < a1, "evaluation block must start after warm"

    warm_idx = calib_indices[1:1 + warm]
    assert len(warm_idx) == warm
    assert int(warm_idx[0]) == a0 and int(warm_idx[-1]) == a0 + warm - 1

    residuals_all, _ = torch_dataset.get_tensor("residuals_input", preprocess=False)
    y_all, _ = torch_dataset.get_tensor("target", preprocess=False)
    try:
        mask_all = torch_dataset.get_tensor("mask_target")[0]
        m_abs = _tensor_2d(mask_all[a0:a1 + 1]) > 0
    except Exception:
        m_abs = np.ones((a1 - a0 + 1, int(residuals_all.shape[1])), dtype=bool)

    r_abs = _tensor_2d(residuals_all[a0:a1 + 1]).astype(np.float32)
    y_abs = _tensor_2d(y_all[a0:a1 + 1]).astype(np.float32)
    T = a1 - a0 + 1
    assert r_abs.shape[0] == T and y_abs.shape[0] == T and m_abs.shape[0] == T
    assert T == end_local

    r = np.empty_like(r_abs, dtype=np.float32)
    yhat = np.empty_like(r_abs, dtype=np.float32)
    ytrue = np.empty_like(r_abs, dtype=np.float32)
    valid = np.zeros(r_abs.shape, dtype=bool)

    r[:warm] = r_abs[:warm]
    ytrue[:warm] = r_abs[:warm]
    yhat[:warm] = 0.0
    valid[:warm] = True

    yhat_post = y_abs[warm:] - r_abs[warm:]
    r[warm:] = y_abs[warm:] - yhat_post
    ytrue[warm:] = y_abs[warm:]
    yhat[warm:] = yhat_post
    valid[warm:] = m_abs[warm:]

    bad = ~np.isfinite(r)
    valid &= ~bad
    r = np.where(bad, 0.0, r).astype(np.float32)

    if stage == "test":
        score_mask = np.zeros(T, dtype=bool)
        loc = np.asarray(test_indices, dtype=np.int64) - a0
        loc = loc[(loc >= 0) & (loc < T)]
        score_mask[loc] = True
    else:
        score_mask = np.ones(T, dtype=bool)

    t_start = max(warm, start_local - BURN_IN)
    ctx = Ctx(dict(
        r=r, yhat=yhat, ytrue=ytrue, valid=valid, score_mask=score_mask, 
        eid=eid, seed=seed, dataset=exp["dataset"], model=exp["model"],
        nodes=pack["node_names"], N=int(r.shape[1]), T=int(T),
        warm=warm, t_start=t_start, score_start=start_local,
        dev_end=end_local, confirm_end=end_local,
        t0=start_local, t1=end_local,
        split=s, stage=stage,
        window=dict(stage=stage, start_abs=int(a0 + start_local),
                    end_abs=int(end_abs), start_local=start_local,
                    end_local=end_local, a0=a0,
                    n_eval=int(end_local - start_local),
                    n_scored=int(score_mask[start_local:end_local].sum())),
    ))
    return ctx


class Ctx:
    def __init__(self, d: dict):
        self.__dict__.update(d)

    def series(self, name, fn):
        if not hasattr(self, "_cache"):
            self._cache = {}
        if name not in self._cache:
            self._cache[name] = fn()
        return self._cache[name]
