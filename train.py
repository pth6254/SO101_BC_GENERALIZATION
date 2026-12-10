"""공통 학습/실험 실행기.

run_experiment(cfg) 한 번 = 데이터 생성 -> 학습(에폭별 Train/Test MSE 기록) -> 헤드리스 성공률 평가
-> 체크포인트/결과 저장. 모든 STEP 스크립트가 이것을 사용하므로 비교 조건이 같습니다.
"""
import json
import time

import numpy as np
import torch

import config as C
import sim
from models import BCPolicy, PolicyRunner, build_xy, save_policy

torch.set_num_threads(2)

DEFAULT_DATA = dict(start_mode="fixed", goal_mode="fixed", num_episodes=C.NUM_EPISODES,
                    steps=C.STEPS_PER_EP, hold=C.HOLD_STEPS, ctrl_noise=C.CTRL_NOISE,
                    start_jitter=0.0, seed=C.SEED)
DEFAULT_MODEL = dict(arch="mlp", goal_cond=False, residual=False, normalize=False, chunk=1)
DEFAULT_TRAIN = dict(epochs=C.EPOCHS, lr=C.LR, batch_size=C.BATCH_SIZE, weight_decay=0.0, seed=C.SEED)

_DATA_CACHE = {}


def get_data(**kw):
    key = json.dumps(kw, sort_keys=True)
    if key not in _DATA_CACHE:
        _DATA_CACHE[key] = sim.generate_episodes(**kw)
    return _DATA_CACHE[key]


def split_episodes(ep, ratio=C.TRAIN_RATIO):
    n = int(len(ep["states"]) * ratio)
    tr = {k: v[:n] for k, v in ep.items()}
    te = {k: v[n:] for k, v in ep.items()}
    return tr, te


@torch.no_grad()
def mse(model, X, Y, bs=4096):
    model.eval()
    tot = 0.0
    for i in range(0, len(X), bs):
        tot += ((model(X[i:i + bs]) - Y[i:i + bs]) ** 2).sum().item()
    return tot / Y.numel()


def run_experiment(name, data=None, model=None, train=None, eval_names=None, exec_mode="open_loop",
                   curve_every=0, ood_data=None, save=True, verbose=True):
    data = {**DEFAULT_DATA, **(data or {})}
    mcfg = {**DEFAULT_MODEL, **(model or {})}
    tcfg = {**DEFAULT_TRAIN, **(train or {})}
    eval_names = eval_names or ["train_start", "unseen_start", "wide_start", "wide_start_goal"]

    torch.manual_seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])

    t0 = time.time()
    ep = get_data(**data)
    tr, te = split_episodes(ep)
    net = BCPolicy(**mcfg)
    Xtr, Ytr = build_xy(tr, net.hp)
    Xte, Yte = build_xy(te, net.hp)
    ood = None
    if ood_data is not None:
        ood = build_xy(get_data(**{**DEFAULT_DATA, **ood_data}), net.hp)
    net.fit_normalizer(Xtr, Ytr)
    opt = torch.optim.Adam(net.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    data_time = time.time() - t0

    curve = dict(epoch=[], train_mse=[], test_mse=[], ood_mse=[], succ_epoch=[], succ=[])
    scen = sim.eval_scenarios()
    gen = torch.Generator().manual_seed(tcfg["seed"])
    t1 = time.time()
    for epoch in range(1, tcfg["epochs"] + 1):
        net.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        tot, cnt = 0.0, 0
        for i in range(0, len(perm), tcfg["batch_size"]):
            idx = perm[i:i + tcfg["batch_size"]]
            x, y = Xtr[idx], Ytr[idx]
            diff = net(x) - y
            # 정규화 공간 MSE로 학습 (normalize=False면 일반 MSE와 동일)
            loss = ((diff.reshape(len(x), -1) / net.out_std) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += (diff.detach() ** 2).mean().item() * len(idx)   # 기록은 원래 단위(rad^2)
            cnt += len(idx)
        curve["epoch"].append(epoch)
        curve["train_mse"].append(tot / cnt)
        curve["test_mse"].append(mse(net, Xte, Yte))
        if ood is not None:
            curve["ood_mse"].append(mse(net, *ood))
        if curve_every and (epoch % curve_every == 0 or epoch == 1):
            r = sim.evaluate_policy(PolicyRunner(net, exec_mode), scen, eval_names[-1:])
            curve["succ_epoch"].append(epoch)
            curve["succ"].append(r[eval_names[-1]]["success_rate"])
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == tcfg["epochs"]):
            print(f"  [{name}] epoch {epoch:3d} train {curve['train_mse'][-1]:.6f} "
                  f"test {curve['test_mse'][-1]:.6f}", flush=True)
    train_time = time.time() - t1

    t2 = time.time()
    res = sim.evaluate_policy(PolicyRunner(net, exec_mode), scen, eval_names)
    eval_time = time.time() - t2
    rec = dict(name=name, data=data, model=mcfg, train=tcfg, exec_mode=exec_mode,
               n_samples_train=len(Xtr), n_params=sum(p.numel() for p in net.parameters()),
               data_time=data_time, train_time=train_time, eval_time=eval_time,
               train_mse=curve["train_mse"][-1], test_mse=curve["test_mse"][-1], eval=res, curve=curve)
    if save:
        save_policy(net, C.CKPT_DIR / f"{name}.pt", extra=dict(data=data))
    if verbose:
        print(f"  [{name}] test MSE {rec['test_mse']:.6f} | train {train_time:.1f}s | " +
              " | ".join(f"{k} {v['success_rate'] * 100:.0f}%" for k, v in res.items()), flush=True)
    return rec, net


def save_records(records, fname):
    path = C.RESULT_DIR / fname
    with open(path, "w") as f:
        json.dump(records, f, indent=1, ensure_ascii=False, default=float)
    return path


def fmt_pct(x):
    return f"{x * 100:.0f}%"


# ------------------------------------------------------------------ 다중 시드 / 병렬 실행
SEEDS = [42, 43, 44]       # 학습 시드 3개 (데이터는 동일, 가중치 초기화·셔플만 다름)
N_WORKERS = 10


def _job(kw):
    rec, _ = run_experiment(**kw)
    return rec


def run_many(jobs, seeds=SEEDS, workers=N_WORKERS):
    """jobs: [(name, kwargs)] -> {name: [rec(seed1), rec(seed2), ...]} (병렬 실행)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    tasks = []
    for name, kw in jobs:
        for s in seeds:
            tr = {**(kw.get("train") or {}), "seed": s}
            tasks.append((name, {**kw, "name": f"{name}_s{s}", "train": tr, "verbose": False,
                                 "save": kw.get("save", s == seeds[0])}))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        recs = list(ex.map(_job, [kw for _, kw in tasks]))
    out = {}
    for (name, _), rec in zip(tasks, recs):
        out.setdefault(name, []).append(rec)
    for name, rs in out.items():
        a = aggregate(name, rs)
        print(f"  {name:40s} " + " | ".join(f"{k} {v['success_rate']['mean'] * 100:.0f}±{v['success_rate']['std'] * 100:.0f}%"
                                              for k, v in a["eval"].items()), flush=True)
    return out


def aggregate(name, recs):
    """시드별 결과 -> 평균/표준편차."""
    def ms(vals):
        v = np.array(vals, float)
        return dict(mean=float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"),
                    std=float(np.nanstd(v)) if np.isfinite(v).any() else float("nan"))
    scen = recs[0]["eval"].keys()
    return dict(
        name=name, n_seeds=len(recs), data=recs[0]["data"], model=recs[0]["model"], train=recs[0]["train"],
        exec_mode=recs[0]["exec_mode"], n_params=recs[0]["n_params"], n_samples_train=recs[0]["n_samples_train"],
        test_mse=ms([r["test_mse"] for r in recs]), train_mse=ms([r["train_mse"] for r in recs]),
        train_time=ms([r["train_time"] for r in recs]),
        eval={k: {m: ms([r["eval"][k][m] for r in recs]) for m in recs[0]["eval"][k]} for k in scen},
    )
