"""STEP 6. 학습 곡선: 에폭별 Train/Test MSE + 10에폭마다 성공률로 과적합 시점 찾기.

전 = 원본 조건 MLP (고정 시작·목표 데이터, 원본 하이퍼파라미터)
     Test MSE(같은 분포의 보류 에피소드)와 함께 OOD MSE(무작위 시작점 에피소드)도 기록
후 = STEP 5 최종 MLP 조건
EPOCHS를 150까지 늘려 학습 시드 3개 평균을 그립니다.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from train import run_many

MAX_EPOCHS = 150
CURVE_EVERY = 10
FINAL = json.load(open(C.RESULT_DIR / "step5_improve.json"))["final"]
FINAL_CFG = next(a for a in json.load(open(C.RESULT_DIR / "step5_improve.json"))["aggs"] if a["name"] == FINAL)

RUNS = {
    "before": dict(data=dict(start_mode="fixed", goal_mode="fixed"), model=dict(arch="mlp"),
                   train=dict(epochs=MAX_EPOCHS), eval_names=["wide_start"],
                   ood_data=dict(start_mode="wide", goal_mode="fixed", seed=7)),
    "after": dict(data=FINAL_CFG["data"], model=FINAL_CFG["model"],
                  train={**FINAL_CFG["train"], "epochs": MAX_EPOCHS}, eval_names=["wide_start_goal"]),
}
TITLES = {"before": "전: 원본 조건 MLP (고정 시작·목표 데이터)", "after": "후: STEP 5 최종 MLP (다양화 데이터 + 개선)"}
SUCC_LABEL = {"before": "성공률: 무작위 시작→고정 목표", "after": "성공률: 무작위 시작→무작위 목표"}

# 참조 팔레트 categorical 슬롯 1~3 (고정 순서), 텍스트/그리드 토큰
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Noto Sans CJK KR", "axes.unicode_minus": False, "font.size": 10,
                     "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})


def mean_std(recs, key):
    a = np.array([r["curve"][key] for r in recs], float)
    return a.mean(0), a.std(0)


def plot(tag, recs, path):
    ep = np.array(recs[0]["curve"]["epoch"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    series = [("train_mse", "Train MSE", BLUE), ("test_mse", "Test MSE (같은 분포 보류 에피소드)", ORANGE)]
    if recs[0]["curve"]["ood_mse"]:
        series.append(("ood_mse", "OOD MSE (무작위 시작점 에피소드)", AQUA))
    for key, label, col in series:
        m, s = mean_std(recs, key)
        ax1.plot(ep, m, color=col, lw=2, label=label)
        ax1.fill_between(ep, np.maximum(m - s, 1e-9), m + s, color=col, alpha=0.15, lw=0)
    te, _ = mean_std(recs, "test_mse")
    best_ep = int(ep[np.argmin(te)])
    ax1.axvline(best_ep, color=TEXT2, lw=1, ls="--")
    ax1.text(best_ep + 2, 0.97, f"Test MSE 최소: epoch {best_ep}", transform=ax1.get_xaxis_transform(),
             va="top", color=TEXT, fontsize=9)
    ax1.set_yscale("log")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("MSE [rad²] (log)")
    ax1.set_title("MSE (시드 3개 평균, 음영 = ±1 표준편차)", fontsize=10, color=TEXT)
    ax1.legend(frameon=False, fontsize=9, loc="center right")

    se = np.array(recs[0]["curve"]["succ_epoch"])
    sa = np.array([r["curve"]["succ"] for r in recs], float) * 100
    sm, ss = sa.mean(0), sa.std(0)
    ax2.plot(se, sm, color=BLUE, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.5)
    ax2.fill_between(se, sm - ss, sm + ss, color=BLUE, alpha=0.15, lw=0)
    bi = int(np.argmax(sm))
    ax2.plot([se[bi]], [sm[bi]], "o", ms=11, mfc="none", mec=TEXT, mew=1.2)
    ax2.text(0.98, 0.04, f"최고 {sm[bi]:.0f}% @ epoch {se[bi]}  /  epoch {se[-1]}: {sm[-1]:.0f}%",
             transform=ax2.transAxes, ha="right", color=TEXT, fontsize=9)
    ax2.set_ylim(-3, 108)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("성공률 [%]")
    ax2.set_title(SUCC_LABEL[tag] + " (N=100)", fontsize=10, color=TEXT)
    for ax in (ax1, ax2):
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(TITLES[tag], fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return dict(best_test_epoch=best_ep, best_test_mse=float(te.min()), final_test_mse=float(te[-1]),
                best_succ_epoch=int(se[bi]), best_succ=float(sm[bi]), succ_by_epoch=dict(zip(se.tolist(), sm.round(1).tolist())),
                ood_final=float(mean_std(recs, "ood_mse")[0][-1]) if recs[0]["curve"]["ood_mse"] else None,
                ood_min_epoch=int(ep[np.argmin(mean_std(recs, "ood_mse")[0])]) if recs[0]["curve"]["ood_mse"] else None)


def replot():
    """저장된 곡선으로 그림만 다시 그림 (재학습 없음)."""
    d = json.load(open(C.RESULT_DIR / "step6_learning_curve.json"))
    for k in RUNS:
        plot(k, [dict(curve=c) for c in d["curves"][f"s6_{k}"]], C.FIG_DIR / f"step6_curve_{k}.png")


def main():
    jobs = [(f"s6_{k}", {**v, "curve_every": CURVE_EVERY, "save": False}) for k, v in RUNS.items()]
    out = run_many(jobs)
    summary = {}
    for k in RUNS:
        summary[k] = plot(k, out[f"s6_{k}"], C.FIG_DIR / f"step6_curve_{k}.png")
        print(k, summary[k])
    json.dump(dict(summary=summary, curves={k: [r["curve"] for r in v] for k, v in out.items()}),
              open(C.RESULT_DIR / "step6_learning_curve.json", "w"), indent=1)


if __name__ == "__main__":
    main()
