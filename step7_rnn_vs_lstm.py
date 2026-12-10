"""STEP 7. RNN vs LSTM — nn.RNN만 nn.LSTM으로 바꾸고 나머지 조건은 동일.

LSTM은 (hidden, cell)을 반환하므로 models.BCPolicy._core에서 `_, (hidden, _) = self.rnn(emb)` 로 받습니다.
두 조건에서 비교:
  원본 조건 : 고정 시작·목표 데이터, 원본 202 하이퍼파라미터 (EPOCHS 35, LR 1e-3)
  최종 조건 : STEP 5 최종 데이터·기법(정규화+잔차+상대목표) + 원본 202 하이퍼파라미터
"""
import config as C
from report import agg_table
from train import aggregate, run_many, save_records

ORIG = dict(data=dict(start_mode="fixed", goal_mode="fixed"), model=dict(), train=dict(epochs=35, lr=1e-3))
FINAL = dict(data=dict(start_mode="wide", goal_mode="wide", hold=100),
             model=dict(goal_cond=True, goal_rel=True, residual=True, normalize=True), train=dict(epochs=35, lr=1e-3))
COLS = ("unseen_start", "wide_start", "wide_start_goal")


def main():
    jobs = []
    for cond, cfg in (("orig", ORIG), ("final", FINAL)):
        for arch in ("rnn", "lstm"):
            jobs.append((f"s7_{cond}_{arch}", dict(data=cfg["data"], model={**cfg["model"], "arch": arch},
                                                   train=cfg["train"])))
    out = run_many(jobs)
    aggs = [aggregate(n, rs) for n, rs in out.items()]
    save_records(aggs, "step7_rnn_vs_lstm.json")
    ex = [("셀", lambda a: a["model"]["arch"].upper()), ("파라미터 수", lambda a: f"{a['n_params']:,}")]
    md = ["# STEP 7 — RNN vs LSTM (같은 조건, 시드 3개)", "",
          "## 원본 조건 (고정 데이터)", "", agg_table(aggs[:2], cols=COLS, extra=ex), "",
          "## 최종 조건 (다양화 데이터 + 정규화·잔차·상대목표)", "", agg_table(aggs[2:], cols=COLS, extra=ex)]
    (C.RESULT_DIR / "step7_rnn_vs_lstm.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
