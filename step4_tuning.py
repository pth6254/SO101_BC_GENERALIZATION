"""STEP 4. 하이퍼파라미터 튜닝 — 한 번에 하나씩 변경.

기준: STEP 2-E MLP (무작위 시작·목표 + 목표 입력 + 유지 구간, EPOCHS 40 / LR 1e-3 / BATCH 64 / HIDDEN 128)
판단 지표: '무작위 시작→무작위 목표' 성공률(시드 3개 평균). 동률이면 최종오차 중앙값이 작은 쪽.
마지막에 축별 최고값을 모은 조합을 한 번 더 학습해 확인합니다.
"""
import config as C
from report import agg_table
from train import aggregate, run_many, save_records

BASE_DATA = dict(start_mode="wide", goal_mode="wide", hold=100)
BASE_MODEL = dict(arch="mlp", goal_cond=True)
BASE_TRAIN = dict(epochs=40, lr=1e-3, batch_size=64)

# ---- 한 번에 하나씩 바꾸는 실험 (축, 값) ----
VARIANTS = [
    ("epochs", 20), ("epochs", 80),
    ("lr", 3e-4), ("lr", 3e-3),
    ("batch_size", 16), ("batch_size", 256),
    ("hidden", 256), ("weight_decay", 1e-4),
]
TARGET = "wide_start_goal"


def job(name, train=None, model=None):
    return (name, dict(data=BASE_DATA, model={**BASE_MODEL, **(model or {})},
                       train={**BASE_TRAIN, **(train or {})}, save=False))


def key(a):
    e = a["eval"][TARGET]
    return (e["success_rate"]["mean"], -e["final_err_median"]["mean"])


def main():
    jobs = [job("s4_base")]
    for ax, v in VARIANTS:
        if ax == "hidden":
            jobs.append(job(f"s4_{ax}={v}", model={ax: v}))
        else:
            jobs.append(job(f"s4_{ax}={v}", train={ax: v}))
    out = run_many(jobs)
    aggs = {n: aggregate(n, rs) for n, rs in out.items()}
    base = aggs["s4_base"]

    # 축별로 기준보다 좋아진 값만 골라 조합
    best = {}
    for ax, v in VARIANTS:
        a = aggs[f"s4_{ax}={v}"]
        if key(a) > key(base) and (ax not in best or key(a) > key(aggs[f"s4_{ax}={best[ax]}"])):
            best[ax] = v
    print("[*] 축별 최고값:", best)
    combo_train = {k: v for k, v in best.items() if k != "hidden"}
    combo_model = {"hidden": best["hidden"]} if "hidden" in best else {}
    cname = "s4_combo(" + ",".join(f"{k}={v}" for k, v in best.items()) + ")"
    out2 = run_many([job(cname, train=combo_train, model=combo_model)])
    aggs[cname] = aggregate(cname, out2[cname])

    ranked = sorted(aggs.values(), key=key, reverse=True)
    best_name = ranked[0]["name"]
    save_records(dict(aggs=list(aggs.values()), best_axis=best, best_name=best_name), "step4_tuning.json")
    hp = [("EPOCHS", lambda a: a["train"]["epochs"]), ("LR", lambda a: a["train"]["lr"]),
          ("BATCH", lambda a: a["train"]["batch_size"]), ("HIDDEN", lambda a: a["model"].get("hidden", C.HIDDEN)),
          ("WD", lambda a: a["train"]["weight_decay"])]
    md = ["# STEP 4 — 튜닝 (한 번에 하나씩)", "",
          "기준 = STEP 2-E MLP. 표의 각 행은 기준에서 값 하나만 바꾼 실험입니다(마지막 행은 축별 최고값 조합).",
          f"판단 지표 = 무작위 시작→무작위 목표 성공률 (시드 3개 평균±표준편차), 동률이면 최종오차 중앙값.", "",
          agg_table(list(aggs.values()), cols=("wide_start", "wide_start_goal"), extra=hp, mark_best=best_name), "",
          f"**최고 조합: `{best_name}`** — 무작위 시작+목표 성공률 "
          f"{ranked[0]['eval'][TARGET]['success_rate']['mean'] * 100:.0f}% (기준 {base['eval'][TARGET]['success_rate']['mean'] * 100:.0f}%)"]
    (C.RESULT_DIR / "step4_tuning.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
