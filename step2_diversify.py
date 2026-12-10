"""STEP 2. 데이터 다양화 후 재학습 (데이터 양은 원본과 같은 100 에피소드).

모델 구조·하이퍼파라미터는 원본과 같게 두고 '데이터'만 바꿉니다 (MLP, RNN 각각, 학습 시드 3개).
  A. 원본과 같은 데이터 (고정 시작 → 고정 목표)               : 다양화 '전'
  B. 시작점만 넓힘 (무작위 시작 → 고정 목표)
  C. 시작·목표 넓힘, 목표는 입력에 없음                         : 과제의 '함정' 재현
  D. 시작·목표 넓힘 + 목표를 입력에 추가 (6 → 12차원)
  E. D + 목표 도달 후 유지 구간 100스텝 (목표 근처 상태를 데이터에 포함)
"""
import json

import config as C
from report import agg_table
from train import aggregate, run_many, save_records

# ---- 실험 목록 (설정은 여기 상수를 수정) ----
DATA_VARIANTS = [
    ("A_fixed", dict(start_mode="fixed", goal_mode="fixed"), False),
    ("B_wideStart", dict(start_mode="wide", goal_mode="fixed"), False),
    ("C_wideStartGoal_noGoalIn", dict(start_mode="wide", goal_mode="wide"), False),
    ("D_wideStartGoal_goalIn", dict(start_mode="wide", goal_mode="wide"), True),
    ("E_D+hold100", dict(start_mode="wide", goal_mode="wide", hold=100), True),
]
ARCHS = [("mlp", 40), ("rnn", 35)]   # 원본 201/202의 EPOCHS
COLS = ("train_start", "unseen_start", "wide_start", "wide_start_goal")


def main():
    jobs = [(f"s2_{arch}_{tag}", dict(data=data, model=dict(arch=arch, goal_cond=gc), train=dict(epochs=ep)))
            for arch, ep in ARCHS for tag, data, gc in DATA_VARIANTS]
    out = run_many(jobs)
    aggs = [aggregate(n, rs) for n, rs in out.items()]
    save_records(aggs, "step2_diversify.json")

    step1 = json.load(open(C.RESULT_DIR / "step1_baseline.json"))
    s1 = ["| 원본 모델 (STEP 1, 단일 실행) | Test MSE | " + " | ".join(f"성공률: {c}" for c in COLS) + " |",
          "|---|---|" + "---|" * len(COLS)]
    for r in step1[:2]:
        s1.append(f"| {r['name']} | {r['test_mse']:.2e} | " +
                  " | ".join(f"{r['eval'][c]['success_rate'] * 100:.0f}%" for c in COLS) + " |")
    before = [a for a in aggs if a["name"].endswith("A_fixed")]
    after = [a for a in aggs if not a["name"].endswith("A_fixed")]
    data_col = [("데이터 수", lambda a: a["n_samples_train"])]
    md = ["# STEP 2 — 데이터 다양화 전/후 관찰표", "",
          "모델 구조·EPOCHS·LR·BATCH는 원본과 같고 데이터만 바꿨습니다. 학습 시드 3개(42/43/44)의 평균±표준편차이고,",
          "평가는 시나리오마다 같은 시작/목표 100개(무작위 시나리오)로 했습니다. 성공 = 최종 관절 최대 오차 ≤ 0.1 rad.", "",
          "## 관찰표 1 — 다양화 전", "", "\n".join(s1), "", agg_table(before, cols=COLS, extra=data_col), "",
          "## 관찰표 2 — 다양화 후", "", agg_table(after, cols=COLS, extra=data_col), ""]
    (C.RESULT_DIR / "step2_diversify.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
