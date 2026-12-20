import os, sys, json, pickle, random
import numpy as np
root, repo = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
from data_provider.data_split_recorder import split_recorder as SR
rng = np.random.default_rng(0)
names = set()
for n in ["ZNcoin", "ZN_42", "ZN_2024", "CALB", "CALB_42", "CALB_2024", "NAion_2021", "NAion_42", "NAion_2024"]:
    for sp in ["train", "val", "test"]:
        names |= set(getattr(SR, f"{n}_{sp}_files"))
li = sorted({f for sp in ["train", "val", "test"] for f in getattr(SR, f"MIX_large_{sp}_files")})
random.Random(0).shuffle(li); names |= set(li[:150])
labels = {}
for f in sorted(names):
    pre = f.split("_")[0]
    fade = rng.uniform(0.0003, 0.0018)
    eol = int(0.2 / fade); C0 = rng.uniform(1, 3)
    dfirst = pre in ["RWTH"] or f.startswith(("CALB_0", "CALB_25", "CALB_45")) or pre == "ZN-coin"
    cycles = []
    for k in range(min(eol + 5, 110)):
        cap = C0 * (1 - fade * k * (1 + 0.3 * np.sin(k / 15))) * (1 + rng.normal(0, 0.002))
        n = 80
        fr = np.linspace(0, 1, n)
        vc = 3.0 + 1.2 * fr ** 0.7; qc = cap * fr; ic = np.full(n, C0)
        vcv = np.full(20, 4.2); qcv = cap + np.linspace(0, 0.01, 20); icv = np.linspace(C0, 0.02 * C0, 20)
        vd = 4.1 - 1.6 * fr ** (1.5 + 30 * fade * k); qd = cap * fr; idc = np.full(n, -C0)
        rest = 5
        if dfirst:
            v = np.r_[vd, np.full(rest, 2.6), vc, vcv]; i = np.r_[idc, np.zeros(rest), ic, icv]
            qcc = np.r_[np.zeros(n + rest), qc, qcv]; qdd = np.r_[qd, np.full(rest + n + 20, qd[-1])]
        else:
            v = np.r_[vc, vcv, np.full(rest, 4.1), vd]; i = np.r_[ic, icv, np.zeros(rest), idc]
            qcc = np.r_[qc, qcv, np.full(rest + n, qcv[-1])]; qdd = np.r_[np.zeros(n + 20 + rest), qd]
        t = np.arange(len(v)) * 30.0
        cycles.append(dict(voltage_in_V=v, current_in_A=i, charge_capacity_in_Ah=qcc, discharge_capacity_in_Ah=qdd, time_in_s=t))
    folder = {"MICH": "MICH", "Tongji1": "Tongji", "Tongji2": "Tongji", "Tongji3": "Tongji", "ISU-ILCC": "ISU_ILCC", "UL-PUR": "UL_PUR"}.get(pre, pre)
    os.makedirs(f"{root}/{folder}", exist_ok=True)
    pickle.dump(dict(cycle_data=cycles, nominal_capacity_in_Ah=C0), open(f"{root}/{folder}/{f}", "wb"))
    labels[f.replace("--", "-#") if pre.startswith("Tongji") else f] = eol
os.makedirs(f"{root}/Life labels", exist_ok=True)
json.dump(labels, open(f"{root}/Life labels/all_labels.json", "w"))
print(len(names), "synthetic batteries")
