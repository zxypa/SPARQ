from __future__ import annotations

import numpy as np
import copy
from .config import WMULT, BURN_IN
from .states import Predictor
def _make_stage_ctx(full, eid: str, stage: str):
    if stage == "test":
        return full
    s = full.split
    warm = int(full.warm)
    ss = int(s["score_start"]); dev = int(s["dev"]); con = int(s["confirm"])
    dev_end = ss + dev
    confirm_end = dev_end + con
    c = copy.copy(full)
    if stage == "dev":
        end = dev_end
        c.t0 = ss + int(round(0.6 * dev))
        c.t1 = end
        c.t_start = max(warm, ss - BURN_IN)
    elif stage == "confirm":
        end = confirm_end
        c.t0 = dev_end
        c.t1 = end
        c.t_start = max(warm, c.t0 - BURN_IN)
    else:
        raise ValueError(stage)
    for k in ("r", "yhat", "ytrue", "valid"):
        setattr(c, k, getattr(full, k)[:end])
    c.score_mask = np.ones(end, dtype=bool)
    c.T = end
    c.dev_end = end
    c.confirm_end = end
    c.score_start = c.t0
    c.window = dict(stage=stage, start_local=c.t0, end_local=end,
                    t_start=c.t_start, n_eval=end - c.t0)
    return c


def _metrics_pass(fitted, ctx):
    N = int(ctx.N)
    t0, t1, ts = int(ctx.t0), int(ctx.t1), int(ctx.t_start)
    lo_arr = np.empty((t1 - t0, N), dtype=np.float32)
    hi_arr = np.empty((t1 - t0, N), dtype=np.float32)
    step_win = np.zeros(t1 - t0); step_cov = np.zeros(t1 - t0)
    step_wid = np.zeros(t1 - t0); step_n = np.zeros(t1 - t0, dtype=np.int32)
    per = {k: np.zeros(N) for k in ("cov", "wid", "win", "n")}
    p = Predictor(fitted); p.setup(ctx)
    for t in range(ts, t1):
        lo, hi = p.predict(t)
        if t >= t0:
            y, v = ctx.ytrue[t], ctx.valid[t]
            width = hi - lo
            wink = width + WMULT * (np.maximum(lo - y, 0.0)
                                    + np.maximum(y - hi, 0.0))
            cov = ((lo <= y) & (y <= hi)).astype(np.float64)
            k = t - t0
            lo_arr[k] = lo; hi_arr[k] = hi
            step_win[k] = float(np.where(v, wink, 0.0).sum())
            step_cov[k] = float(np.where(v, cov, 0.0).sum())
            step_wid[k] = float(np.where(v, width, 0.0).sum())
            step_n[k] = int(v.sum())
            per["cov"] += np.where(v, cov, 0.0)
            per["wid"] += np.where(v, width, 0.0)
            per["win"] += np.where(v, wink, 0.0)
            per["n"] += v
        p.update(t)
    ntot = max(float(step_n.sum()), 1.0)
    out = dict(winkler=float(step_win.sum() / ntot),
               coverage=float(step_cov.sum() / ntot),
               pi_width=float(step_wid.sum() / ntot),
               n=int(ntot),
               per_node={int(i): dict(n=int(per["n"][i]),
                                      coverage=float(per["cov"][i] / per["n"][i])
                                      if per["n"][i] else float("nan"),
                                      winkler=float(per["win"][i] / per["n"][i])
                                      if per["n"][i] else float("nan"),
                                      pi_width=float(per["wid"][i] / per["n"][i])
                                      if per["n"][i] else float("nan"))
                         for i in range(N)},
               lo=lo_arr, hi=hi_arr, step_win=step_win, step_cov=step_cov,
               step_wid=step_wid, step_n=step_n)
    return out
