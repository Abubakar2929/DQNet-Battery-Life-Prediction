import os, sys, json, time, math, argparse, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--features", required=True)
p.add_argument("--group", required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--variant", default="full", choices=["full", "noDQ", "noAttnPool", "qvOnly"])
p.add_argument("--encoder", default="mlp", choices=["mlp", "cnn"])
p.add_argument("--n_models", type=int, default=5)
p.add_argument("--out", required=True)
p.add_argument("--epochs", type=int, default=80)
p.add_argument("--prefixes_per_battery", type=int, default=20)
p.add_argument("--min_steps", type=int, default=60)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--d", type=int, default=128)
p.add_argument("--cnn", type=int, default=48)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--dropout", type=float, default=0.15)
p.add_argument("--ema", type=float, default=0.998)
p.add_argument("--patience", type=int, default=25)
p.add_argument("--noise", type=float, default=0.05)
p.add_argument("--cycle_drop", type=float, default=0.1)
p.add_argument("--max_minutes", type=float, default=1e9)
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp = dev.type == "cuda"
os.makedirs(a.out, exist_ok=True)
T0 = time.time()

Z = np.load(a.features, allow_pickle=False)
names = list(Z["names"]); pos = {n: k for k, n in enumerate(names)}
sp = json.loads(str(Z["splits"]))[f"{a.group}|{a.seed}"]
ids = {k: np.array([pos[f] for f in sp[k]]) for k in ["train", "val", "test"]}
X = torch.tensor(Z["X"].astype(np.float32)); S = torch.tensor(Z["S"]); V = torch.tensor(Z["valid"])
NC = torch.tensor(Z["ncyc"]); EOL = torch.tensor(Z["eol"], dtype=torch.float32)
L = X.shape[1]
print(f"{a.group} seed {a.seed} {a.variant} ({a.encoder} encoder, {a.n_models}-model ensemble): train {len(ids['train'])} val {len(ids['val'])} test {len(ids['test'])} batteries | device {dev}", flush=True)


def pairs(bids):
    out = []
    for b in bids:
        n = int(min(NC[b].item(), L, EOL[b].item() - 1))
        out += [(b, i) for i in range(1, n + 1)]
    return torch.tensor(out, dtype=torch.long)


P = {k: pairs(v) for k, v in ids.items()}
seen = torch.tensor([sp["seen"][names[b]] for b in P["test"][:, 0].tolist()])
X, S, V, EOL = X.to(dev), S.to(dev), V.to(dev), EOL.to(dev)


def make_input(b, i, train=False):
    x, s, v = X[b], S[b], V[b]
    k = torch.arange(L, device=dev)
    m = (k[None] < i[:, None])
    w = ((k[None] >= 1) & (k[None] <= 3) & m & v)[:, :4].float()
    w0 = (w.sum(1) == 0).float()[:, None] * torch.tensor([1., 0, 0, 0], device=dev) * v[:, :1].float()
    w = w + w0
    w = w / w.sum(1, keepdim=True).clamp(min=1)
    ref = torch.einsum("bk,bkcg->bcg", w, x[:, :4, :2])
    sref = torch.einsum("bk,bks->bs", w, s[:, :4, :2])
    dq = (x[:, :, :2] - ref[:, None]) * v[:, :, None, None]
    ds = (s[:, :, :2] - sref[:, None]) * v[:, :, None]
    if a.variant == "noDQ":
        xin, sin = x, s
    elif a.variant == "qvOnly":
        xin, sin = torch.cat([x[:, :, :2], dq], 2), torch.cat([s, ds], 2)
    else:
        xin = torch.cat([x[:, :, :2], dq, x[:, :, 2:]], 2)
        sin = torch.cat([s, ds], 2)
    keep = m & v
    if train:
        if a.cycle_drop > 0:
            drop = torch.rand(keep.shape, device=dev) < a.cycle_drop
            drop &= k[None] != (i[:, None] - 1)
            keep = keep & ~drop
    keep[:, 0] |= ~keep.any(1)
    xin = xin * keep[:, :, None, None]; sin = sin * keep[:, :, None]
    return xin, sin, keep, i


with torch.no_grad():
    bb, ii = P["train"][:, 0].to(dev), P["train"][:, 1].to(dev)
    sel = torch.randperm(len(bb), generator=torch.Generator().manual_seed(0))[:4000].to(dev)
    xs, ss, ks, _ = make_input(bb[sel], ii[sel])
    kk = ks[:, :, None, None].float()
    XM = (xs * kk).sum((0, 1, 3)) / (kk.sum() * xs.shape[-1]); XS = (((xs - XM[None, None, :, None]) ** 2) * kk).sum((0, 1, 3)) / (kk.sum() * xs.shape[-1])
    XS = XS.sqrt().clamp(min=1e-3)
    k2 = ks[:, :, None].float()
    SM = (ss * k2).sum((0, 1)) / k2.sum(); SS = ((((ss - SM) ** 2) * k2).sum((0, 1)) / k2.sum()).sqrt().clamp(min=1e-3)
    ytr = torch.log(EOL[ids["train"]]); YM, YS = ytr.mean(), ytr.std().clamp(min=1e-3)


class DSBlock(nn.Module):
    def __init__(self, c, stride):
        super().__init__()
        self.dw = nn.Conv1d(c, c, 7, stride, 3, groups=c); self.pw = nn.Conv1d(c, c, 1)
        self.n1 = nn.GroupNorm(8, c); self.n2 = nn.GroupNorm(8, c)
        self.skip = nn.AvgPool1d(stride) if stride > 1 else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.n1(self.dw(x)))
        h = self.n2(self.pw(h))
        return F.gelu(h + self.skip(x))


class CurveEncoder(nn.Module):
    def __init__(self, cin, c, d):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, c, 7, 1, 3), nn.GroupNorm(8, c), nn.GELU())
        self.blocks = nn.Sequential(DSBlock(c, 1), DSBlock(c, 2), DSBlock(c, 1), DSBlock(c, 2), DSBlock(c, 2))
        self.proj = nn.Linear(2 * c, d)

    def forward(self, x):
        h = self.blocks(self.stem(x))
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], -1))


class FlatEncoder(nn.Module):
    def __init__(self, cin, g, d):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(1), nn.Linear(cin * g, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return self.net(x)


class DQNet(nn.Module):
    def __init__(self, cin, g, ns, d):
        super().__init__()
        self.enc = FlatEncoder(cin, g, d) if a.encoder == "mlp" else CurveEncoder(cin, a.cnn, d)
        self.sproj = nn.Sequential(nn.Linear(ns, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.zeros(1, L, d)); nn.init.normal_(self.pos, std=0.02)
        self.norm_in = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, a.heads, 2 * d, a.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, a.layers, enable_nested_tensor=False)
        self.query = nn.Parameter(torch.zeros(1, 1, d)); nn.init.normal_(self.query, std=0.02)
        self.pool = nn.MultiheadAttention(d, a.heads, dropout=a.dropout, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d + 1), nn.Linear(d + 1, d), nn.GELU(), nn.Dropout(a.dropout), nn.Linear(d, 1))

    def forward(self, x, s, keep, i, return_attn=False):
        B = x.shape[0]
        e = x.new_zeros(B, L, self.sproj[-1].out_features)
        e[keep] = self.enc(x[keep]).to(e.dtype)
        e = e + self.sproj(s)
        h = self.norm_in(e + self.pos)
        h = self.mixer(h, src_key_padding_mask=~keep)
        if a.variant == "noAttnPool":
            km = keep[:, :, None].float(); z = (h * km).sum(1) / km.sum(1); att = km[..., 0] / km.sum(1)
        else:
            z, att = self.pool(self.query.expand(B, -1, -1), h, h, key_padding_mask=~keep)
            z = z[:, 0]; att = att[:, 0]
        out = self.head(torch.cat([z, torch.log(i.float()[:, None]) / math.log(L)], 1))[:, 0]
        return (out, att) if return_attn else out


def norm(xin, sin):
    return (xin - XM[None, None, :, None]) / XS[None, None, :, None], (sin - SM) / SS



@torch.no_grad()
def predict(net, pr, bs=256):
    out = []
    for j in range(0, len(pr), bs):
        b, i = pr[j:j + bs, 0].to(dev), pr[j:j + bs, 1].to(dev)
        xin, sin, keep, i = make_input(b, i)
        xin, sin = norm(xin, sin)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            o = net(xin, sin, keep, i)
        out.append(o.float())
    return torch.exp(torch.cat(out) * YS + YM).cpu().numpy()


def metrics(pred, pr, seen_mask=None):
    y = EOL[pr[:, 0].to(dev)].cpu().numpy(); re = np.abs(pred - y) / y
    r = dict(mape=float(re.mean()), acc15=float((re <= 0.15).mean()), acc10=float((re <= 0.10).mean()),
             mae=float(np.abs(pred - y).mean()), rmse=float(np.sqrt(((pred - y) ** 2).mean())))
    if seen_mask is not None:
        sm = seen_mask.numpy().astype(bool)
        for nm, mk in [("seen", sm), ("unseen", ~sm)]:
            r[f"{nm}_mape"] = float(re[mk].mean()) if mk.any() else float("nan")
            r[f"{nm}_acc15"] = float((re[mk] <= 0.15).mean()) if mk.any() else float("nan")
    return r



steps_per_epoch = max(math.ceil(len(ids["train"]) * a.prefixes_per_battery / a.batch), a.min_steps)
total = steps_per_epoch * a.epochs; warm = max(total // 20, 1)
PV, PT, MEM, LOGS = [], [], [], []
for k in range(a.n_models):
    torch.manual_seed(a.seed * 1000 + k); np.random.seed(a.seed * 1000 + k)
    model = DQNet(XM.numel(), X.shape[-1], SM.numel(), a.d).to(dev)
    ema = copy.deepcopy(model).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    nparam = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))
    scaler = torch.amp.GradScaler(enabled=amp)
    if k == 0:
        print(f"params {nparam:,} | steps/epoch {steps_per_epoch} | pairs train {len(P['train'])} val {len(P['val'])} test {len(P['test'])}", flush=True)
    best, best_ep, bad, log, step = 1e9, -1, 0, [], 0
    ytrain_all = P["train"]
    for ep in range(a.epochs):
        model.train(); tl = 0
        for _ in range(steps_per_epoch):
            pr = ytrain_all[torch.randint(len(ytrain_all), (a.batch,))]
            b, i = pr[:, 0].to(dev), pr[:, 1].to(dev)
            xin, sin, keep, i = make_input(b, i, train=True)
            xin, sin = norm(xin, sin)
            if a.noise > 0:
                xin = (xin + a.noise * torch.randn_like(xin)) * keep[:, :, None, None]
            y = (torch.log(EOL[b]) - YM) / YS
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                out = model(xin, sin, keep, i)
            loss = F.huber_loss(out.float(), y, delta=1.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            dcy = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dcy).add_(pm.detach(), alpha=1 - dcy)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tl += loss.item()
        vm = metrics(predict(ema, P["val"]), P["val"])
        log.append(dict(epoch=ep + 1, train_loss=tl / steps_per_epoch, val_mape=vm["mape"], val_acc15=vm["acc15"], minutes=(time.time() - T0) / 60))
        flag = ""
        if vm["mape"] < best:
            best, best_ep, bad, flag = vm["mape"], ep + 1, 0, " *"
            torch.save(ema.state_dict(), f"{a.out}/best_{k}.pt")
        else:
            bad += 1
        print(f"m{k} ep {ep+1:3d} loss {tl/steps_per_epoch:.4f} val MAPE {vm['mape']:.4f} acc15 {vm['acc15']:.3f}{flag}", flush=True)
        if bad >= a.patience or (time.time() - T0) / 60 > a.max_minutes:
            break

    ema.load_state_dict(torch.load(f"{a.out}/best_{k}.pt", map_location=dev))
    pv, pt = predict(ema, P["val"]), predict(ema, P["test"])
    PV.append(pv); PT.append(pt); LOGS.append(log)
    MEM.append(dict(member=k, best_epoch=best_ep, epochs_run=len(log), **{f"test_{m}": v for m, v in metrics(pt, P["test"], seen).items()}))
    print(f"member {k}: val MAPE {best:.4f} | test MAPE {MEM[-1]['test_mape']:.4f} acc15 {MEM[-1]['test_acc15']:.3f}", flush=True)
    if (time.time() - T0) / 60 > a.max_minutes:
        break

pv = np.exp(np.mean(np.log(PV), 0)); pt = np.exp(np.mean(np.log(PT), 0))
vm, tm = metrics(pv, P["val"]), metrics(pt, P["test"], seen)
name = "DQNet" + ("" if a.encoder == "mlp" else "-CNN") + ("" if a.variant == "full" else f"-{a.variant}")
res = dict(model=name, group=a.group, seed=a.seed, variant=a.variant, encoder=a.encoder, n_models=len(PT),
           **{f"test_{m}": v for m, v in tm.items()}, val_mape=vm["mape"], val_acc15=vm["acc15"],
           member_test_mape_mean=float(np.mean([m["test_mape"] for m in MEM])), member_test_mape_std=float(np.std([m["test_mape"] for m in MEM])),
           member_test_acc15_mean=float(np.mean([m["test_acc15"] for m in MEM])),
           minutes=round((time.time() - T0) / 60, 1), params=nparam)
with open(f"{a.out}/test_predictions.csv", "w") as f:
    f.write("battery,cycles_seen,seen,label,pred," + ",".join(f"pred_m{k}" for k in range(len(PT))) + "\n")
    for j, ((b, i), s_) in enumerate(zip(P["test"].tolist(), seen.tolist())):
        f.write(f"{names[b]},{i},{s_},{EOL[b].item():.0f},{pt[j]:.2f}," + ",".join(f"{q[j]:.2f}" for q in PT) + "\n")
json.dump(dict(members=MEM, epochs=LOGS), open(f"{a.out}/members.json", "w"))
json.dump(res, open(f"{a.out}/result.json", "w"), indent=1)
print("RESULT", json.dumps(res), flush=True)
