"""STEP 8. 액션 청킹 — 한 번에 1개 예측 vs 10개 예측.

STEP 5 최종 MLP 조건에서 출력 개수만 바꿉니다 (출력층 6 → 60).
실행 방식 3가지:
  K=1                 : 매 스텝 1개 예측 (기존)
  K=10, open_loop     : 10개 예측 → 10스텝 동안 그대로 실행 → 다시 예측 (추론 횟수 1/10)
  K=10, temporal_ens  : 매 스텝 10개 예측, 같은 시점을 겨냥한 겹친 예측을 가중 평균 (ACT 방식)
외란 시나리오(60스텝째 관절 속도 ±10 rad/s)로 반응성도 비교합니다.
"""
import json

import config as C
from report import agg_table
from train import aggregate, run_many, save_records

FINAL = next(a for a in json.load(open(C.RESULT_DIR / "step5_improve.json"))["aggs"]
             if a["name"] == json.load(open(C.RESULT_DIR / "step5_improve.json"))["final"])
CHUNK = 10
EVAL = ["wide_start", "wide_start_goal", "wide_start_goal_push"]
VARIANTS = [("s8_K1", 1, "open_loop"), (f"s8_K{CHUNK}_open_loop", CHUNK, "open_loop"),
            (f"s8_K{CHUNK}_temporal_ens", CHUNK, "temporal_ensemble")]


def main():
    jobs = [(n, dict(data=FINAL["data"], model={**FINAL["model"], "chunk": k}, train=FINAL["train"],
                     exec_mode=mode, eval_names=EVAL)) for n, k, mode in VARIANTS]
    out = run_many(jobs)
    aggs = [aggregate(n, rs) for n, rs in out.items()]
    save_records(aggs, "step8_chunking.json")
    calls = {1: C.EVAL_STEPS}
    ex = [("K", lambda a: a["model"]["chunk"]), ("실행 방식", lambda a: a["exec_mode"] if a["model"]["chunk"] > 1 else "-"),
          ("에피소드당 추론 횟수", lambda a: C.EVAL_STEPS // a["model"]["chunk"] if a["exec_mode"] == "open_loop" else C.EVAL_STEPS)]
    rows = ["| 실험 | 성공률(외란 없음) | 성공률(외란) | 도달 스텝 | 전문가 궤적 오차 [rad] | 부드러움 Δ²a (x1e-4) | 최대 튐 Δa [rad] |",
            "|---|---|---|---|---|---|---|"]
    for a in aggs:
        e, p = a["eval"]["wide_start_goal"], a["eval"]["wide_start_goal_push"]
        rows.append(f"| {a['name']} | {e['success_rate']['mean'] * 100:.0f}% | {p['success_rate']['mean'] * 100:.0f}% | "
                    f"{e['reach_step']['mean']:.0f} | {e['track_err']['mean']:.3f} | {e['smooth_d2']['mean'] * 1e4:.2f} | "
                    f"{e['jump_max']['mean']:.3f} |")
    md = ["# STEP 8 — 액션 청킹 (K=1 vs K=10, 시드 3개)", "", agg_table(aggs, cols=tuple(EVAL), extra=ex), "",
          "## 움직임 품질 (무작위 시작·목표)", "", "\n".join(rows)]
    (C.RESULT_DIR / "step8_chunking.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
