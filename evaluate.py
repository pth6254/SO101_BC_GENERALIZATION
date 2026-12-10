"""STEP 3. 화면 없이 N회 롤아웃해 성공률을 숫자로 내는 평가 스크립트.

설정은 아래 상수를 직접 수정합니다 (명령줄 옵션 없음).
  CHECKPOINTS : (표시 이름, 체크포인트 경로) 목록. 원본 201/202 가중치(.pt state_dict)도 그대로 읽습니다.
  N_EPISODES  : 무작위 시나리오의 롤아웃 수 N
  SCENARIOS   : 평가할 시나리오
성공 = EVAL_STEPS 뒤 최종 관절 오차(6관절 최대 절대 오차) ≤ 0.1 rad.
"""
import json
import time

import torch

import config as C
import sim
from models import BCPolicy, PolicyRunner, load_policy
from report import SCEN_LABEL

# ---- 설정 상수 ----
CHECKPOINTS = [
    ("전: 201 MLP 원본", C.ORIG_DIR / "so101_mlp_bc_p2p_v2.pt"),
    ("전: 202 RNN 원본", C.ORIG_DIR / "so101_rnn_bc_p2p_v2.pt"),
    ("후(STEP2-E): MLP 다양화+목표입력+유지구간", C.CKPT_DIR / "s2_mlp_E_D+hold100_s42.pt"),
    ("후(STEP2-E): RNN 다양화+목표입력+유지구간", C.CKPT_DIR / "s2_rnn_E_D+hold100_s42.pt"),
    ("후(STEP5 최종): MLP", C.CKPT_DIR / "s5_final_mlp_s42.pt"),
    ("후(STEP7): LSTM", C.CKPT_DIR / "s7_final_lstm_s42.pt"),
]
N_EPISODES = 100
SCENARIOS = ["train_start", "unseen_start", "wide_start", "wide_start_goal"]
OUT_NAME = "step3_eval"


def load_any(path):
    """우리 형식({'hp', 'state_dict'}) 또는 원본 state_dict를 BCPolicy로 로드."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "hp" in ck:
        return load_policy(path)
    arch = "mlp" if any(k.startswith("net.") for k in ck) else "rnn"
    m = BCPolicy(arch=arch)                     # 원본 201/202와 같은 층 구성·이름
    missing, unexpected = m.load_state_dict(ck, strict=False)
    assert not unexpected and all(k.split(".")[-1] in ("in_mean", "in_std", "out_mean", "out_std") for k in missing)
    return m.eval()


def main():
    scen = sim.eval_scenarios(n=N_EPISODES)
    rows = []
    for label, path in CHECKPOINTS:
        if not path.exists():
            print(f"[건너뜀] {label}: {path.name} 없음 (해당 STEP을 먼저 실행)")
            continue
        t0 = time.time()
        res = sim.evaluate_policy(PolicyRunner(load_any(path)), scen, SCENARIOS)
        rows.append(dict(label=label, ckpt=path.name, eval=res, sec=time.time() - t0))
        print(f"{label:45s} " + " | ".join(f"{k} {v['success_rate'] * 100:5.1f}%" for k, v in res.items()) +
              f"  ({time.time() - t0:.1f}s)", flush=True)
    with open(C.RESULT_DIR / f"{OUT_NAME}.json", "w") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    n_of = {k: len(scen[k][0]) for k in SCENARIOS}
    md = [f"# STEP 3 — 헤드리스 자동 평가 (N = {N_EPISODES})", "",
          "| 모델 | " + " | ".join(f"{SCEN_LABEL[k]} (n={n_of[k]})" for k in SCENARIOS) + " |",
          "|---|" + "---|" * len(SCENARIOS)]
    for r in rows:
        md.append(f"| {r['label']} | " + " | ".join(
            f"{r['eval'][k]['success_rate'] * 100:.0f}% (오차 {r['eval'][k]['final_err_median']:.3f})" for k in SCENARIOS) + " |")
    md += ["", "괄호 안은 최종 관절 오차 중앙값 [rad]. 체크포인트는 학습 시드 42 모델."]
    (C.RESULT_DIR / f"{OUT_NAME}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
