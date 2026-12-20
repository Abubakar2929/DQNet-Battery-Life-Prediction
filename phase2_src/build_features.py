import os, sys, json, pickle, argparse
import numpy as np
import pandas as pd

G = 128
NCYC = 100
DISCHARGE_FIRST = ["RWTH", "CALB_0", "CALB_25", "CALB_45"]
ZN_CHARGE_FIRST = ['ZN-coin_402-1_20231209225636_01_1.pkl', 'ZN-coin_402-2_20231209225727_01_2.pkl', 'ZN-coin_402-3_20231209225844_01_3.pkl',
                   'ZN-coin_403-1_20231209225922_01_4.pkl', 'ZN-coin_428-1_20231212185048_01_2.pkl', 'ZN-coin_428-2_20231212185058_01_4.pkl',
                   'ZN-coin_429-1_20231212185129_01_5.pkl', 'ZN-coin_429-2_20231212185157_01_8.pkl', 'ZN-coin_430-1_20231212185250_02_6.pkl',
                   'ZN-coin_430-2_20231212185305_02_7.pkl', 'ZN-coin_430-3_20231212185323_03_2.pkl']
SPLITS = {("Li-ion", 2021): "MIX_large", ("Li-ion", 42): "MIX_large", ("Li-ion", 2024): "MIX_large",
          ("Zn-ion", 2021): "ZNcoin", ("Zn-ion", 42): "ZN_42", ("Zn-ion", 2024): "ZN_2024",
          ("CALB", 2021): "CALB", ("CALB", 42): "CALB_42", ("CALB", 2024): "CALB_2024",
          ("Na-ion", 2021): "NAion_2021", ("Na-ion", 42): "NAion_42", ("Na-ion", 2024): "NAion_2024"}
SEEN_JSON = {("Zn-ion", 42): "cal_for_test_ZN42.json", ("Zn-ion", 2024): "cal_for_test_ZN2024.json",
             ("CALB", 42): "cal_for_test_CALB42.json", ("CALB", 2024): "cal_for_test_CALB2024.json",
             ("Na-ion", 2021): "cal_for_test_NA2021.json", ("Na-ion", 42): "cal_for_test_NA42.json",
             ("Na-ion", 2024): "cal_for_test_NA2024.json"}


def load_labels(root):
    lab = {}
    d = next(r for r, _, _ in os.walk(root, followlinks=True) if os.path.basename(r) == "Life labels")
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            for k, v in json.load(open(os.path.join(d, f))).items():
                lab.setdefault(k, v)
    return lab


def eol_of(name, lab):
    key = name.replace("--", "-#") if name.startswith("Tongji") else name
    return lab.get(key)


def prefix_of(name):
    p = name.split("_")[0]
    return "_".join(name.split("_")[:2]) if p == "CALB" else p


def resample_idx(a, n):
    if len(a) == 1:
        return np.repeat(a, n)
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a)


def q_of_v(v, q, grid, falling):
    q = np.clip(q - q[0], 0, None)
    if falling:
        env = np.minimum.accumulate(v)
        return np.interp(grid, env[::-1], q[::-1])
    env = np.maximum.accumulate(v)
    return np.interp(grid, env, q)


def split_cycle(name, c, nominal):
    v = np.asarray(c["voltage_in_V"], float); i = np.asarray(c["current_in_A"], float)
    qc = np.asarray(c["charge_capacity_in_Ah"], float); qd = np.asarray(c["discharge_capacity_in_Ah"], float)
    t = np.asarray(c["time_in_s"], float)
    bad = (qc < 0) | (qd < 0)
    arr = np.stack([v, i, qc, qd, t], 1)
    arr[bad] = np.nan
    v, i, qc, qd, t = pd.DataFrame(arr).bfill().ffill().to_numpy().T
    ic = i / nominal
    ce = np.nonzero(ic >= 0.01)[0][-1]
    de = np.nonzero(ic <= -0.01)[0][-1]
    p = prefix_of(name)
    if p in DISCHARGE_FIRST or (p == "ZN-coin" and name not in ZN_CHARGE_FIRST):
        dv, di, dq, dt = v[:de], i[:de], qd[:de], t[:de]
        k = np.abs(ic[de:]) > 0.01
        cv, ci, cq, ct = v[de:][k], i[de:][k], qc[de:][k], t[de:][k]
    else:
        k = np.abs(ic[ce:]) > 0.01
        dv, di, dq, dt = v[ce:][k], i[ce:][k], qd[ce:][k], t[ce:][k]
        cv, ci, cq, ct = v[:ce], i[:ce], qc[:ce], t[:ce]
    if len(dv) < 2 or len(cv) < 2 or not np.isfinite(np.r_[dv, dq, cv, cq]).all():
        raise ValueError("short or NaN segment")
    return (cv, ci, cq, ct), (dv, di, dq, dt)


def battery_features(name, data):
    nominal = 1.85 if name.startswith("RWTH") else 3.2 if name.startswith("SNL_18650_NCA_25C_20-80") else data["nominal_capacity_in_Ah"]
    cycles = data["cycle_data"]
    ncyc = min(len(cycles), NCYC)
    segs = [None] * NCYC
    for k in range(ncyc):
        try:
            segs[k] = split_cycle(name, cycles[k], nominal)
        except Exception:
            pass
    ok = [s for s in segs if s is not None]
    X = np.zeros((NCYC, 5, G), np.float32); S = np.zeros((NCYC, 7), np.float32); valid = np.zeros(NCYC, bool)
    if not ok:
        return X, S, valid, ncyc
    dlo = np.median([np.percentile(s[1][0], 2) for s in ok]); dhi = np.median([np.percentile(s[1][0], 98) for s in ok])
    clo = np.median([np.percentile(s[0][0], 2) for s in ok]); chi = np.median([np.percentile(s[0][0], 98) for s in ok])
    if dhi - dlo < 1e-3: dhi = dlo + 1e-3
    if chi - clo < 1e-3: chi = clo + 1e-3
    dgrid = np.linspace(dhi, dlo, G); cgrid = np.linspace(clo, chi, G)
    vmax = max(np.max(s[0][0]) for s in ok)
    h = G // 2
    for k, s in enumerate(segs):
        if s is None:
            continue
        (cv, ci, cq, ct), (dv, di, dq, dt) = s
        X[k, 0] = q_of_v(dv, dq, dgrid, True) / nominal
        X[k, 1] = q_of_v(cv, cq, cgrid, False) / nominal
        X[k, 2] = np.r_[resample_idx(cv, h), resample_idx(dv, h)] / vmax
        X[k, 3] = np.r_[resample_idx(ci, h), resample_idx(di, h)] / nominal
        X[k, 4] = np.r_[resample_idx(cq, h), resample_idx(dq, h)] / nominal
        qd_tot = max(dq.max() - dq[0], 0) / nominal; qc_tot = max(cq.max() - cq[0], 0) / nominal
        dur = max(np.nanmax(np.r_[ct, dt]) - np.nanmin(np.r_[ct, dt]), 0) / 3600
        S[k] = [qd_tot, qc_tot, np.clip(qd_tot / max(qc_tot, 1e-6), 0, 2), np.mean(dv) / vmax,
                np.mean(np.abs(di)) / nominal, np.mean(np.abs(ci)) / nominal, np.log1p(dur)]
        valid[k] = np.isfinite(X[k]).all() and np.isfinite(S[k]).all()
        if not valid[k]:
            X[k] = 0; S[k] = 0
    return X, S, valid, ncyc


def index_pkls(root):
    idx = {}
    for r, _, fs in os.walk(root, followlinks=True):
        for f in fs:
            if f.endswith(".pkl"):
                idx.setdefault(f, os.path.join(r, f))
    return idx


def build(root, repo, groups, out):
    sys.path.insert(0, repo)
    from data_provider.data_split_recorder import split_recorder as SR
    lab = load_labels(root); pk = index_pkls(root)
    names = sorted({f for (g, s), n in SPLITS.items() if g in groups for sp in ["train", "val", "test"] for f in getattr(SR, f"{n}_{sp}_files")})
    keep, Xs, Ss, Vs, N, E, missing, no_eol, short = [], [], [], [], [], [], [], [], []
    for j, f in enumerate(names):
        eol = eol_of(f, lab)
        if f not in pk:
            missing.append(f); continue
        if eol is None:
            no_eol.append(f); continue
        if eol <= NCYC:
            short.append(f); continue
        X, S, valid, ncyc = battery_features(f, pickle.load(open(pk[f], "rb")))
        keep.append(f); Xs.append(X.astype(np.float16)); Ss.append(S); Vs.append(valid); N.append(ncyc); E.append(eol)
        if j % 100 == 0:
            print(j, len(names), f, "valid cycles", int(valid.sum()), flush=True)
    splits = {}
    for (g, s), n in SPLITS.items():
        if g in groups:
            seen = json.load(open(f"{repo}/dataset/seen_unseen_labels/{SEEN_JSON.get((g, s), 'cal_for_test.json')}"))
            splits[f"{g}|{s}"] = {sp: [f for f in getattr(SR, f"{n}_{sp}_files") if f in keep] for sp in ["train", "val", "test"]}
            splits[f"{g}|{s}"]["seen"] = {f: int(seen.get(f, "seen") == "seen") for f in splits[f"{g}|{s}"]["test"]}
    np.savez_compressed(out, names=np.array(keep), X=np.stack(Xs), S=np.stack(Ss), valid=np.stack(Vs),
                        ncyc=np.array(N), eol=np.array(E, float), splits=json.dumps(splits))
    report = dict(batteries=len(keep), missing=missing, no_eol_label=no_eol, eol_le_100=short,
                  invalid_cycles=int(sum((~v[:n]).sum() for v, n in zip(Vs, N))))
    print(json.dumps({k: (v if not isinstance(v, list) else f"{len(v)}: {v[:5]}") for k, v in report.items()}, indent=1))
    return report


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root"); a.add_argument("--repo"); a.add_argument("--out"); a.add_argument("--groups", default="Li-ion,Zn-ion,Na-ion,CALB")
    a = a.parse_args()
    build(a.root, a.repo, a.groups.split(","), a.out)
