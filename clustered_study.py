"""Clustered-channel check of the main crossover thresholds (manuscript Section V-F).

Repeats the 300 GHz, N = 256, B = 10 GHz narrowband study (50 paired draws, K = 2..128, seed0 = 1000)
with the clustered channel of `channel.make_clustered_paths` in place of the two-reflection model, for
4 and 8 RF chains, against the fully connected and the subarray hybrid. Also reports the channel
statistics quoted in the text (clusters, paths, share of power outside the LoS cluster).

    python clustered_study.py            # both cases, about 25 min per case on one core
    python clustered_study.py los        # one case
Writes results_clustered.json.
"""
import json, sys, time
import numpy as np
from subthz_bf.channel import user_population
from subthz_bf.studies import raw_ensemble, kstar_from_raw


def channel_stats(channel, n_users=2000, seed=0):
    """Mean clusters and paths per user, and mean power outside the LoS cluster relative to the LoS cluster (unit power)."""
    users = user_population(n_users, seed=seed, channel=channel)
    n_c, n_p, frac = [], [], []
    for paths in users:
        p = np.array([10 ** (-q["loss_db"] / 10) for q in paths])
        los = np.array([q["kind"] == "LoS" or q["kind"].startswith("C0") for q in paths])
        if channel == "two_reflection":
            n_c.append(len(paths))
        else:
            n_c.append(1 + len({q["kind"].split("S")[0] for q in paths if q["kind"] != "LoS" and not q["kind"].startswith("C0")}))
        n_p.append(len(paths)); frac.append(p[~los].sum() / p[los].sum())
    return dict(clusters=float(np.mean(n_c)), paths=float(np.mean(n_p)), power_rel_los_cluster=float(np.mean(frac)))


def run(channel, draws=50, n_boot=2000):
    out = dict(stats=channel_stats(channel))
    for nrf in (4, 8):
        t0 = time.time()
        raw = raw_ensemble(300e9, 10e9, nrf, np.arange(2, 129), draws=draws,
                           kinds=("subarray", "hybrid", "digital"), channel=channel)
        res = {}
        for vs in ("hybrid", "subarray"):
            z = kstar_from_raw(raw, vs=vs, n_boot=n_boot)
            res[vs] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in z.items()
                       if k not in ("per_draw", "win_prob")}
        j = list(raw["K"]).index(64)
        res["sum_se_K64"] = {k: float(raw["se"][k][:, j].mean()) for k in raw["se"]}
        out[str(nrf)] = res
        print(channel, nrf, {vs: res[vs]["kstar"] for vs in ("hybrid", "subarray")}, f"{time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    cases = sys.argv[1:] or ["los", "rich"]
    R = {"two_reflection": {"stats": channel_stats("two_reflection")}}
    for ch in cases:
        R[ch] = run(ch)
    json.dump(R, open("results_clustered.json", "w"), indent=1, default=float)
