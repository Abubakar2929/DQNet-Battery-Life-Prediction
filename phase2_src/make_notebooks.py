import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = sys.argv[1]
os.makedirs(OUTDIR, exist_ok=True)
FEAT = open(f"{HERE}/build_features.py").read()
NET = open(f"{HERE}/dqnet.py").read()
COMMIT = "3b17bb53202e10711deae0448c91f84144bb3dd9"


def nb(cells, gpu):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": True, "isGpuEnabled": gpu}}
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": c.strip("\n").splitlines(True)} for c in cells],
            "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def prep(groups, account):
    c0 = f'''
import os, sys, json, time, shutil, pickle, zipfile, subprocess, requests
RECORD = "21149533"  # BatteryLife v12 (Zenodo, July 2026)
GROUPS = {groups!r}
KEEP_TRIMMED = True  # keep the 101-cycle .pkl files (input for the Phase 1 notebooks on v12 later)
OUT = "/kaggle/working"; DATA = f"{{OUT}}/BatteryLife_v12_trimmed"; TMP = "/tmp/zips"
os.makedirs(DATA, exist_ok=True); os.makedirs(TMP, exist_ok=True)
H = {{"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", "Accept": "application/json"}}
def get_json(url, tries=6):
    for t in range(tries):
        try:
            r = requests.get(url, headers=H, timeout=60)
            if r.status_code == 200 and r.text.lstrip().startswith("{{"):
                return r.json()
            print(f"try {{t+1}}: HTTP {{r.status_code}} from {{url}} | body starts: {{r.text[:200]!r}}")
        except Exception as e:
            print(f"try {{t+1}}: {{type(e).__name__}}: {{e}}")
        time.sleep(min(10 * 2 ** t, 120))
    return None
print("internet:", requests.get("https://github.com", timeout=30).status_code)
meta = get_json(f"https://zenodo.org/api/records/{{RECORD}}") or get_json(f"https://zenodo.org/records/{{RECORD}}/export/json")
if meta:
    print(meta["metadata"]["title"], "| version", meta["metadata"].get("version"), "| published", meta["metadata"].get("publication_date"))
    files = {{f["key"]: dict(size=f["size"], url=f"https://zenodo.org/records/{{RECORD}}/files/{{f['key']}}?download=1") for f in meta["files"]}}
else:
    print("Zenodo API unavailable: using the known file names and direct download URLs")
    KNOWN = ["CALCE.zip", "HNEI.zip", "HUST.zip", "ISU_ILCC.zip", "MATR.zip", "MICH.zip", "MICH_EXP.zip", "RWTH.zip", "SNL.zip", "Stanford.zip",
             "Tongji.zip", "UL_PUR.zip", "XJTU.zip", "ZN-coin.zip", "NA-ion.zip", "CALB.zip", "Life labels.zip"]
    files = {{k: dict(size=0, url=f"https://zenodo.org/records/{{RECORD}}/files/{{k}}?download=1") for k in KNOWN}}
for k, f in sorted(files.items()):
    print(f"{{k:45s}} {{f['size']/1e9:6.2f}} GB")
'''
    c1 = '''
NEED = {"Li-ion": ["CALCE", "HNEI", "HUST", "ISU_ILCC", "MATR", "MICH", "MICH_EXP", "RWTH", "SNL", "Stanford", "Tongji", "UL_PUR", "XJTU"],
        "Zn-ion": ["ZN-coin"], "Na-ion": ["NA-ion"], "CALB": ["CALB"]}
want = {p.replace("-", "_") for g in GROUPS for p in NEED[g]}
def wanted(key):
    stem = key.rsplit(".", 1)[0]
    return key.endswith(".zip") and (stem.startswith("Life") or stem.replace("-", "_") in want)
ZIPS = [k for k in files if wanted(k)]
print(len(ZIPS), "zips:", ZIPS); print("skipped:", [k for k in files if k not in ZIPS])
def trim_zip(zpath):
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if info.is_dir() or "__MACOSX" in info.filename:
                continue
            dst = os.path.join(DATA, info.filename); os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(info) as fh:
                if info.filename.endswith(".pkl"):
                    d = pickle.load(fh)
                    if isinstance(d, dict) and "cycle_data" in d:
                        d["cycle_data"] = d["cycle_data"][:101]
                    pickle.dump(d, open(dst, "wb"), protocol=pickle.HIGHEST_PROTOCOL); n += 1
                else:
                    shutil.copyfileobj(fh, open(dst, "wb"))
    return n
for key in ZIPS:
    t0 = time.time(); zp = f"{TMP}/{key}"
    for t in range(5):
        try:
            with requests.get(files[key]["url"], headers=H, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(zp, "wb") as f:
                    for chunk in r.iter_content(1 << 24):
                        f.write(chunk)
            zipfile.ZipFile(zp).testzip(); break
        except Exception as e:
            print(f"{key} try {t+1}: {type(e).__name__}: {e}", flush=True); time.sleep(30 * (t + 1))
    else:
        print("SKIPPED", key, "(download failed)"); continue
    n = trim_zip(zp); os.remove(zp)
    print(f"{key}: {n} pkl, {(time.time()-t0)/60:.1f} min", flush=True)
!du -sh {DATA}/*
'''
    c2 = f'''
!git clone -q https://github.com/Ruifeng-Tan/BatteryLife.git /kaggle/tmp_repo && cd /kaggle/tmp_repo && git checkout -q {COMMIT}
'''
    c3 = "%%writefile /kaggle/working/build_features.py\n" + FEAT
    c4 = '''
!python /kaggle/working/build_features.py --root {DATA} --repo /kaggle/tmp_repo --out /kaggle/working/dq_features.npz --groups {",".join(GROUPS)}
'''
    c5 = '''
import numpy as np, matplotlib.pyplot as plt
Z = np.load("/kaggle/working/dq_features.npz"); sp = json.loads(str(Z["splits"])); pos = {n: k for k, n in enumerate(Z["names"])}
for key, s in sp.items():
    b = [pos[f] for k in ["train", "val", "test"] for f in s[k]]
    print(key, {k: len(s[k]) for k in ["train", "val", "test"]}, "| valid cycle share", round(float(Z["valid"][b].mean()), 3),
          "| unseen test", sum(1 - v for v in s["seen"].values()))
fig, ax = plt.subplots(1, len(GROUPS), figsize=(5 * len(GROUPS), 3.5), squeeze=False)
for g, a in zip(GROUPS, ax[0]):
    b = [pos[f] for f in sp[f"{g}|2021"]["train"][:4]]
    for k in b:
        a.plot(Z["X"][k, 99, 0] - Z["X"][k, 9, 0], label=f"life {Z['eol'][k]:.0f}")
    a.set_title(f"{g}: Q100(V) - Q10(V)"); a.set_xlabel("voltage grid (high to low)"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig("/kaggle/working/dq_examples.png", dpi=120); plt.show()
if not KEEP_TRIMMED:
    shutil.rmtree(DATA)
'''
    return nb([c0, c1, c2, c3, c4, c5], gpu=False)


PHASE1 = '''PHASE1 = {  # test MAPE, 15%-acc, seen MAPE, unseen MAPE: Phase 1 means over 3 seeds (v4); paper Table 3 MAPE, 15%-acc
    ("CPMLP", "Li-ion"): (0.1869, 0.5978, 0.1611, 0.2280, 0.179, 0.620), ("CPTransformer", "Li-ion"): (0.1989, 0.5581, 0.1735, 0.2393, 0.184, 0.573),
    ("MLP", "Li-ion"): (0.4410, 0.3006, 0.3763, 0.5439, 0.233, 0.503),
    ("CPMLP", "Zn-ion"): (0.3872, 0.3655, 0.3695, 0.4805, 0.558, 0.297), ("CPTransformer", "Zn-ion"): (0.4678, 0.4345, 0.4585, 0.5909, 0.515, 0.202),
    ("MLP", "Zn-ion"): (0.6498, 0.1706, 0.5779, 0.9236, 0.805, 0.079),
    ("CPMLP", "Na-ion"): (0.3034, 0.3533, 0.2122, 0.4402, 0.274, 0.337), ("CPTransformer", "Na-ion"): (0.2747, 0.3540, 0.1967, 0.3917, 0.255, 0.406),
    ("MLP", "Na-ion"): (0.3061, 0.3400, 0.2177, 0.4388, 0.281, 0.364),
    ("CPMLP", "CALB"): (0.1440, 0.6115, 0.0942, 0.2517, 0.140, 0.704), ("CPTransformer", "CALB"): (0.1732, 0.5779, 0.1319, 0.2855, 0.149, 0.672),
    ("MLP", "CALB"): (0.2817, 0.4565, 0.2418, 0.3576, 0.149, 0.641),
}'''


def train(groups, account):
    seeds = [2021, 42, 2024]
    runs = [(g, s, "full") for s in seeds for g in groups] + [(g, s, v) for v in ["noDQ", "noCNN", "noAttnPool"] for s in seeds for g in groups]
    runs_txt = "RUNS = [\n" + "".join(f"    {r!r},\n" for r in runs) + "]"
    c0 = "%%writefile /kaggle/working/dqnet.py\n" + NET
    c1 = f'''
import os, glob, json, time, subprocess, torch, pandas as pd
FEATURES = sorted(glob.glob("/kaggle/input/**/dq_features.npz", recursive=True))[0]
print("features:", FEATURES, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
# (battery group, seed, variant). full = proposed model, the others are ablations
{runs_txt}
EXTRA_ARGS = []  # e.g. ["--epochs", "100"]
TIME_BUDGET_H = 11.5
'''
    c2 = '''
OUT, RES = "/kaggle/working/runs", "/kaggle/working/results.csv"
os.makedirs(OUT, exist_ok=True)
rows = {}
for f in glob.glob("/kaggle/input/**/results.csv", recursive=True) + ([RES] if os.path.exists(RES) else []):
    for r in pd.read_csv(f).to_dict("records"):
        rows[(r["group"], int(r["seed"]), r["variant"])] = r
queue = [r for r in RUNS if r not in rows]
print(len(RUNS) - len(queue), "runs already done,", len(queue), "to train")
gpus, running, T0, last = list(range(max(torch.cuda.device_count(), 1))), {}, time.time(), 0
def save():
    pd.DataFrame(list(rows.values())).to_csv(RES, index=False)
while queue or running:
    for g in gpus:
        if g not in running and queue:
            run = queue.pop(0); d = f"{OUT}/{run[0]}_{run[1]}_{run[2]}"; os.makedirs(d, exist_ok=True)
            left = TIME_BUDGET_H * 60 - (time.time() - T0) / 60 - 5
            cmd = ["python", "/kaggle/working/dqnet.py", "--features", FEATURES, "--group", run[0], "--seed", str(run[1]),
                   "--variant", run[2], "--out", d, "--max_minutes", f"{left:.0f}"] + EXTRA_ARGS
            running[g] = (run, subprocess.Popen(cmd, stdout=open(f"{d}/log.txt", "w"), stderr=subprocess.STDOUT,
                                                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}), d)
            print(time.strftime("%H:%M"), "GPU", g, "start", run, flush=True)
    for g, (run, p, d) in list(running.items()):
        if p.poll() is not None:
            del running[g]
            if p.returncode == 0:
                r = json.load(open(f"{d}/result.json")); rows[run] = r; save()
                print(time.strftime("%H:%M"), "done", run, f"test MAPE {r['test_mape']:.4f} acc15 {r['test_acc15']:.3f} | {r['minutes']} min", flush=True)
            else:
                print("FAILED", run, "\\n" + "".join(open(f"{d}/log.txt").readlines()[-25:]), flush=True)
    if time.time() - last > 600 and running:
        last = time.time()
        for g, (run, p, d) in running.items():
            tail = [l for l in open(f"{d}/log.txt").readlines() if l.startswith("ep")]
            print("   ", run, tail[-1].strip() if tail else "loading", flush=True)
    if (time.time() - T0) / 3600 > TIME_BUDGET_H:
        for g, (run, p, d) in running.items():
            p.kill()
        print("time budget reached; commit again with this output as input to continue"); break
    time.sleep(10)
save(); print("results:", RES)
'''
    c3 = PHASE1 + '''
import numpy as np
R = pd.read_csv(RES)
for f in glob.glob("/kaggle/input/**/results.csv", recursive=True):
    R = pd.concat([R, pd.read_csv(f)]).drop_duplicates(["group", "seed", "variant"], keep="first")
m = R.groupby(["model", "group"]).agg(n=("seed", "count"), mape=("test_mape", "mean"), mape_std=("test_mape", "std"), acc15=("test_acc15", "mean"),
                                       acc15_std=("test_acc15", "std"), seen_mape=("test_seen_mape", "mean"), unseen_mape=("test_unseen_mape", "mean")).reset_index()
for ref in ["CPMLP", "CPTransformer"]:
    m[f"{ref}_p1_mape"] = [PHASE1.get((ref, g), [np.nan] * 6)[0] for g in m.group]
    m[f"{ref}_p1_acc15"] = [PHASE1.get((ref, g), [np.nan] * 6)[1] for g in m.group]
m["paper_best_mape"] = [min(PHASE1[(x, g)][4] for x in ["CPMLP", "CPTransformer", "MLP"]) for g in m.group]
m["beats_phase1_CPMLP_mape"] = m.mape < m.CPMLP_p1_mape
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(m.round(4).to_string(index=False))
m.to_csv("/kaggle/working/summary_vs_phase1.csv", index=False)
print("note: Phase 1 and paper numbers are on BatteryLife v4, these runs are on v12 (labels changed for Zn-ion/CALB), so the comparison is indicative")
'''
    return nb([c0, c1, c2, c3], gpu=True)


ALL = ["Li-ion", "Zn-ion", "Na-ion", "CALB"]
for name, obj in {
    "P2_00_prepare_v12.ipynb": prep(ALL, "single"),
    "P2_01_DQNet.ipynb": train(ALL, "single"),
}.items():
    json.dump(obj, open(f"{OUTDIR}/{name}", "w"), indent=1)
    print(name)


NET2 = open(f"{HERE}/dqnet2.py").read()
ROUND1 = '''ROUND1 = {  # round 1 single-model results on v12 (mean over 3 seeds): test MAPE, 15%-acc
    ("DQNet-CNN", "Li-ion"): (0.1694, 0.6228), ("DQNet-CNN", "Zn-ion"): (0.4459, 0.3973), ("DQNet-CNN", "Na-ion"): (0.1993, 0.3907), ("DQNet-CNN", "CALB"): (0.1460, 0.6685),
    ("DQNet-light", "Li-ion"): (0.1563, 0.6684), ("DQNet-light", "Zn-ion"): (0.3093, 0.5037), ("DQNet-light", "Na-ion"): (0.2493, 0.3280), ("DQNet-light", "CALB"): (0.1386, 0.7209),
}'''


def round2():
    G, seeds = ["Li-ion", "Zn-ion", "Na-ion", "CALB"], [2021, 42, 2024]
    runs = [(g, s, "full") for s in seeds for g in G] + [(g, s, v) for v in ["noDQ", "noAttnPool", "qvOnly"] for s in seeds for g in G]
    runs_txt = "RUNS = [\n" + "".join(f"    {r!r},\n" for r in runs) + "]"
    c0 = "%%writefile /kaggle/working/dqnet2.py\n" + NET2
    c1 = f'''
import os, glob, json, time, subprocess, torch, pandas as pd
FEATURES = sorted(glob.glob("/kaggle/input/**/dq_features.npz", recursive=True))[0]
print("features:", FEATURES, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
# (battery group, seed, variant): light encoder, 5-model ensemble per run. full = main model, the others are ablations
{runs_txt}
EXTRA_ARGS = ["--encoder", "mlp", "--n_models", "5"]
TIME_BUDGET_H = 11.5
'''
    c2 = train(G, "")["cells"][2]["source"]
    c2 = "".join(c2).replace('"/kaggle/working/dqnet.py"', '"/kaggle/working/dqnet2.py"').replace(
        'RES = "/kaggle/working/runs", "/kaggle/working/results.csv"', 'RES = "/kaggle/working/runs_round2", "/kaggle/working/results_round2.csv"').replace(
        'glob.glob("/kaggle/input/**/results.csv", recursive=True)', 'glob.glob("/kaggle/input/**/results_round2.csv", recursive=True)')
    assert "dqnet2" in c2 and "results_round2" in c2 and "runs_round2" in c2
    c3 = PHASE1 + "\n" + ROUND1 + '''
import numpy as np
R = pd.read_csv(RES)
m = R.groupby(["model", "group"]).agg(n=("seed", "count"), mape=("test_mape", "mean"), mape_std=("test_mape", "std"), acc15=("test_acc15", "mean"),
                                       acc15_std=("test_acc15", "std"), seen_mape=("test_seen_mape", "mean"), unseen_mape=("test_unseen_mape", "mean"),
                                       single_model_mape=("member_test_mape_mean", "mean"), init_std=("member_test_mape_std", "mean")).reset_index()
m["round1_light_mape"] = [ROUND1[("DQNet-light", g)][0] for g in m.group]
m["round1_cnn_mape"] = [ROUND1[("DQNet-CNN", g)][0] for g in m.group]
m["phase1_CPMLP_mape"] = [PHASE1[("CPMLP", g)][0] for g in m.group]
m["paper_best_mape"] = [min(PHASE1[(x, g)][4] for x in ["CPMLP", "CPTransformer", "MLP"]) for g in m.group]
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(m.round(4).to_string(index=False))
m.to_csv("/kaggle/working/summary_round2.csv", index=False)
print("ensemble = mean of 5 inits in log space; single_model_mape = average member; init_std = spread across the 5 inits")
print("note: Phase 1 and paper numbers are on BatteryLife v4, these runs are on v12 (labels changed for Zn-ion/CALB), so the comparison is indicative")
'''
    return nb([c0, c1, c2, c3], gpu=True)


def cpmlp_v12():
    src = json.load(open(f"{HERE}/phase1_01_train_LiIon_accountA.ipynb"))
    cells = ["".join(c["source"]) for c in src["cells"][:15]]
    def sub(i, old, new):
        assert cells[i].count(old) >= 1, (i, old); cells[i] = cells[i].replace(old, new)
    sub(2, "link the BatteryLife v4 data", "link the BatteryLife v12 data (101-cycle trimmed output of P2_00_prepare_v12)")
    cells[11] = '''# CPMLP baseline on BatteryLife v12 (authors' code and hyperparameters, as in Phase 1); small groups first
RUNS = [(\"CPMLP\", g, s) for g in [\"CALB\", \"Na-ion\", \"Zn-ion\", \"Li-ion\"] for s in [2021, 42, 2024]]
TIME_BUDGET_H = 11.5  # Kaggle stops a session at 12 h'''
    sub(12, 'CSV = "/kaggle/working/logs", "/kaggle/working/results.csv"', 'CSV = "/kaggle/working/logs", "/kaggle/working/cpmlp_v12_results.csv"')
    sub(12, 'glob.glob("/kaggle/input/**/*results*.csv", recursive=True)', 'glob.glob("/kaggle/input/**/cpmlp_v12_results.csv", recursive=True)')
    sub(14, 'glob.glob("/kaggle/input/**/*results*.csv", recursive=True)', 'glob.glob("/kaggle/input/**/cpmlp_v12_results.csv", recursive=True)')
    sub(14, "# comparison with paper Table 3", "# CPMLP on v12 vs paper Table 3 (v4)")
    return nb(cells, gpu=True)


json.dump(round2(), open(f"{OUTDIR}/P2_02_DQNet_round2.ipynb", "w"), indent=1); print("P2_02_DQNet_round2.ipynb")
json.dump(cpmlp_v12(), open(f"{OUTDIR}/P2_03_CPMLP_v12_baseline.ipynb", "w"), indent=1); print("P2_03_CPMLP_v12_baseline.ipynb")
