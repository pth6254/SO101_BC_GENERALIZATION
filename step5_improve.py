"""STEP 5. AI와 찾은 개선 기법 적용.

기준: STEP 4 최고 조합 (STEP 2-E 데이터 + HIDDEN 256)
  normalize : 입력·출력 z-score 정규화. 관절별 범위 차이(그리퍼 0~0.5 vs 다른 관절 ±1)를 맞춤
  residual  : 절대 목표각 a 대신 변화량 Δ = a - s 를 예측 (출력 = s + Δ). 시작 자세에 따른 큰 오프셋을 제거
  goal_rel  : 목표를 절대값 g 대신 '남은 거리' g - s 로 입력. "목표에 도착하면 Δ=0"이 단순한 규칙이 됨
각각 단독 효과와 누적 효과를 측정하고, 최종 후보에 LR 재확인/데이터 5배를 추가 실험합니다.
"""
import shutil

import config as C
from report import agg_table
from train import aggregate, run_many, save_records

BASE_DATA = dict(start_mode="wide", goal_mode="wide", hold=100)
BASE_MODEL = dict(arch="mlp", goal_cond=True, hidden=256)
BASE_TRAIN = dict(epochs=40, lr=1e-3, batch_size=64)

EXPERIMENTS = [
    ("s5_base(STEP4 best)", {}, {}, {}),
    ("s5_+norm", dict(normalize=True), {}, {}),
    ("s5_+resid", dict(residual=True), {}, {}),
    ("s5_+goalrel", dict(goal_rel=True), {}, {}),
    ("s5_+norm+resid", dict(normalize=True, residual=True), {}, {}),
    ("s5_+norm+resid+goalrel", dict(normalize=True, residual=True, goal_rel=True), {}, {}),
    ("s5_+norm+resid+goalrel,lr=3e-3", dict(normalize=True, residual=True, goal_rel=True), dict(lr=3e-3), {}),
    ("s5_+norm+resid+goalrel,data x5", dict(normalize=True, residual=True, goal_rel=True), {}, dict(num_episodes=500)),
]
TARGET = "wide_start_goal"


def main():
    jobs = [(n, dict(data={**BASE_DATA, **d}, model={**BASE_MODEL, **m}, train={**BASE_TRAIN, **t}))
            for n, m, t, d in EXPERIMENTS]
    out = run_many(jobs)
    aggs = [aggregate(n, rs) for n, rs in out.items()]
    # 데이터 양을 원본과 같게 유지한 실험 중 최고를 '최종 MLP'로 지정 (데이터 x5는 참고)
    same_data = [a for a in aggs if a["data"]["num_episodes"] == C.NUM_EPISODES]
    best = max(same_data, key=lambda a: (a["eval"][TARGET]["success_rate"]["mean"],
                                          -a["eval"][TARGET]["final_err_median"]["mean"]))
    shutil.copy(C.CKPT_DIR / f"{best['name']}_s42.pt", C.CKPT_DIR / "s5_final_mlp_s42.pt")
    save_records(dict(aggs=aggs, final=best["name"]), "step5_improve.json")

    flags = [("정규화", lambda a: "O" if a["model"]["normalize"] else ""),
             ("잔차", lambda a: "O" if a["model"]["residual"] else ""),
             ("상대목표", lambda a: "O" if a["model"].get("goal_rel") else ""),
             ("LR", lambda a: a["train"]["lr"]), ("에피소드", lambda a: a["data"]["num_episodes"])]
    base = aggs[0]["eval"][TARGET]["success_rate"]["mean"]
    fin = best["eval"][TARGET]["success_rate"]["mean"]
    md = ["# STEP 5 — 개선 기법 적용", "",
          "기준 = STEP 4 최고 조합(HIDDEN 256). 시드 3개 평균±표준편차.", "",
          agg_table(aggs, cols=("unseen_start", "wide_start", "wide_start_goal"), extra=flags, mark_best=best["name"]), "",
          f"**최종 MLP = `{best['name']}`**: 무작위 시작+목표 성공률 {base * 100:.0f}% → {fin * 100:.0f}% "
          f"(데이터 양은 원본과 동일). 체크포인트: `checkpoints/s5_final_mlp_s42.pt`"]
    (C.RESULT_DIR / "step5_improve.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
