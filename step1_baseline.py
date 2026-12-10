"""STEP 1. 기준선: 원본 201(MLP)·202(RNN)를 수정 없이 학습하고 추론(헤드리스 평가)한다.

- baseline_original/ 의 원본 파일을 그대로 import 해서 main()을 호출합니다.
- 원본 main()은 학습 후 GLFW 창을 띄우고 창을 닫을 때까지 멈추므로, 그 함수 하나만
  실행 시점에 무해한 함수로 바꿔치기합니다(파일 자체는 수정하지 않음).
- 저장된 원본 가중치(…_v2.pt)를 원본 모델 클래스로 불러와 공통 평가기로 성공률을 잽니다.
"""
import contextlib
import importlib.util
import io
import re
import sys
import time

import numpy as np
import torch

import config as C
import sim
from report import scenario_table
from train import save_records


def load_module(fname, modname):
    spec = importlib.util.spec_from_file_location(modname, C.ORIG_DIR / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class OrigMLPRunner:
    def __init__(self, model):
        self.m = model.eval()

    def reset(self, starts, goals):
        pass

    @torch.no_grad()
    def act(self, q):
        return self.m(torch.from_numpy(q)).numpy()


class OrigRNNRunner:
    """원본 202 inference와 같은 방식: 시작 자세를 HISTORY번 복사해 버퍼를 채우고 매 스텝 밀어 넣음."""
    def __init__(self, model, history):
        self.m, self.H = model.eval(), history

    def reset(self, starts, goals):
        self.buf = [starts.copy() for _ in range(self.H)]
        self.first = True

    @torch.no_grad()
    def act(self, q):
        if not self.first:
            self.buf = self.buf[1:] + [q.copy()]
        self.first = False
        return self.m(torch.from_numpy(np.stack(self.buf, 1))).numpy()


def run_original(fname, modname):
    mod = load_module(fname, modname)
    mod.run_glfw_simulation = lambda *a, **k: None      # 뷰어만 끔
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    t0 = time.time()
    with contextlib.redirect_stdout(Tee()):
        mod.main()
    elapsed = time.time() - t0
    log = buf.getvalue()
    test_mse = float(re.search(r"\[Test MSE Loss\]:\s*([0-9.eE+-]+)", log).group(1))
    return mod, log, test_mse, elapsed


def main():
    records = []
    scen = sim.eval_scenarios()

    print("=" * 70, "\n[STEP 1] 201_MLP_MUJOCO.py (원본 그대로)\n" + "=" * 70)
    mlp_mod, log1, mse1, t1 = run_original("201_MLP_MUJOCO.py", "orig201")
    mlp = mlp_mod.BehaviorCloningMLP()
    mlp.load_state_dict(torch.load(mlp_mod.MODEL_PATH, map_location="cpu", weights_only=True))
    ev1 = sim.evaluate_policy(OrigMLPRunner(mlp), scen)
    records.append(dict(name="201 MLP (원본)", test_mse=mse1, train_time=t1, eval=ev1, log=log1,
                        epochs=mlp_mod.EPOCHS, lr=mlp_mod.LR, batch=mlp_mod.BATCH_SIZE))

    print("=" * 70, "\n[STEP 1] 202_RNN_MUJOCO.py (원본 그대로)\n" + "=" * 70)
    rnn_mod, log2, mse2, t2 = run_original("202_RNN_MUJOCO.py", "orig202")
    rnn = rnn_mod.VanillaRNN_BC()
    rnn.load_state_dict(torch.load(rnn_mod.MODEL_PATH, map_location="cpu", weights_only=True))
    ev2 = sim.evaluate_policy(OrigRNNRunner(rnn, rnn_mod.HISTORY), scen)
    records.append(dict(name="202 RNN (원본)", test_mse=mse2, train_time=t2, eval=ev2, log=log2,
                        epochs=rnn_mod.EPOCHS, lr=rnn_mod.LR, batch=rnn_mod.BATCH_SIZE))

    print("\n[참고] 전문가(smoothstep) 정책의 같은 평가")
    ev_exp = sim.evaluate_policy(sim.ExpertPolicy(), scen)
    records.append(dict(name="전문가(참고)", test_mse=0.0, train_time=0.0, eval=ev_exp))

    save_records(records, "step1_baseline.json")
    md = ["# STEP 1 관찰표 — 기준선 (원본 코드 수정 없음)", "",
          "| 모델 | Test MSE | 학습 시간 [s] (데이터 생성 포함) | 학습 시작점 도달 | 미학습 시작점 도달 | 무작위 시작 성공률 | 무작위 시작+목표 성공률 | 부드러움 Δ²a (무작위 시작) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in records[:2]:
        e = r["eval"]
        yn = lambda k: ("O" if e[k]["success_rate"] == 1 else "X") + f" (오차 {e[k]['final_err_mean']:.3f})"
        md.append(f"| {r['name']} | {r['test_mse']:.2e} | {r['train_time']:.1f} | {yn('train_start')} | {yn('unseen_start')} | "
                  f"{e['wide_start']['success_rate'] * 100:.0f}% | {e['wide_start_goal']['success_rate'] * 100:.0f}% | "
                  f"{e['wide_start']['smooth_d2']:.5f} |")
    md += ["", "## 시나리오별 상세", "", scenario_table(records)]
    (C.RESULT_DIR / "step1_baseline.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
