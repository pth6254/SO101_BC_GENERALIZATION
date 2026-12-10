"""BC 정책 모델 + 추론 러너.

BCPolicy 한 클래스로 모든 실험 변형을 표현합니다.
  arch       : 'mlp' (원본 201 구조) | 'rnn' (원본 202 구조) | 'lstm' (STEP 7)
  goal_cond  : 입력에 목표 관절각을 붙임 (6 -> 12차원)
  goal_rel   : goal_cond일 때 목표를 절대값 g 대신 상대값 (g - s)로 넣음
  residual   : 절대 각도 대신 a - s (현재 자세 대비 변화량)을 예측 (STEP 5)
  normalize  : 입력/출력 z-score 정규화 (STEP 5, 통계는 학습 데이터에서 계산)
  chunk      : 한 번에 예측하는 미래 액션 수 K (STEP 8)
"""
import numpy as np
import torch
import torch.nn as nn

import config as C


class BCPolicy(nn.Module):
    def __init__(self, arch="mlp", goal_cond=False, goal_rel=False, residual=False, normalize=False, chunk=1,
                 hidden=C.HIDDEN, history=C.HISTORY, embed=64, rnn_hidden=64, dropout=0.0):
        super().__init__()
        self.hp = dict(arch=arch, goal_cond=goal_cond, goal_rel=goal_rel, residual=residual, normalize=normalize,
                       chunk=chunk, hidden=hidden, history=history, embed=embed,
                       rnn_hidden=rnn_hidden, dropout=dropout)
        in_dim = C.DOF * (2 if goal_cond else 1)
        out_dim = C.DOF * chunk
        if arch == "mlp":
            layers = [nn.Linear(in_dim, hidden), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden, out_dim))
            self.net = nn.Sequential(*layers)
        else:
            self.projector = nn.Linear(in_dim, embed)
            rnn_cls = nn.RNN if arch == "rnn" else nn.LSTM
            self.rnn = rnn_cls(input_size=embed, hidden_size=rnn_hidden, batch_first=True)
            self.head = nn.Linear(rnn_hidden, out_dim)
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.register_buffer("out_mean", torch.zeros(out_dim))
        self.register_buffer("out_std", torch.ones(out_dim))

    @property
    def is_seq(self):
        return self.hp["arch"] != "mlp"

    def _core(self, xn):
        if not self.is_seq:
            return self.net(xn)
        emb = torch.relu(self.projector(xn))
        if self.hp["arch"] == "lstm":
            _, (hidden, _) = self.rnn(emb)       # LSTM은 (hidden, cell)을 반환
        else:
            _, hidden = self.rnn(emb)
        return self.head(hidden[-1])

    def _last_state(self, x):
        return (x[:, -1] if self.is_seq else x)[..., :C.DOF]

    def target_space(self, x, y):
        """y: 절대 액션 [B,K,6] -> 네트워크가 맞춰야 하는 값 [B,K*6] (정규화 전)."""
        if self.hp["residual"]:
            y = y - self._last_state(x).unsqueeze(1)
        return y.reshape(len(y), -1)

    def fit_normalizer(self, x, y):
        if not self.hp["normalize"]:
            return
        xf = x.reshape(-1, x.shape[-1])
        t = self.target_space(x, y)
        self.in_mean.copy_(xf.mean(0))
        self.in_std.copy_(xf.std(0).clamp_min(1e-2))
        self.out_mean.copy_(t.mean(0))
        self.out_std.copy_(t.std(0).clamp_min(1e-3))

    def forward(self, x):
        """x: [B,in] 또는 [B,H,in] (원래 단위) -> 절대 액션 [B,K,6]."""
        xn = (x - self.in_mean) / self.in_std
        t = self._core(xn) * self.out_std + self.out_mean
        y = t.view(len(x), self.hp["chunk"], C.DOF)
        if self.hp["residual"]:
            y = y + self._last_state(x).unsqueeze(1)
        return y

    def loss(self, x, y):
        """정규화 공간에서의 MSE (normalize=False면 일반 MSE와 같음)."""
        diff = (self(x) - y).reshape(len(x), -1) / self.out_std
        return (diff ** 2).mean()


def save_policy(model, path, extra=None):
    torch.save({"hp": model.hp, "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_policy(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = BCPolicy(**ck["hp"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


# ------------------------------------------------------------------ 데이터 -> 텐서
def build_xy(ep, model_hp):
    """에피소드 dict -> (X, Y).  X: [N,in] 또는 [N,H,in], Y: [N,K,6]."""
    S, A, G = ep["states"], ep["actions"], ep["goals"]
    E, T, _ = S.shape
    inp = S
    if model_hp["goal_cond"]:
        Gt = np.repeat(G[:, None], T, 1)
        inp = np.concatenate([S, Gt - S if model_hp.get("goal_rel") else Gt], axis=2)
    K = model_hp["chunk"]
    # Y: a_t ... a_{t+K-1} (에피소드 끝을 넘으면 마지막 액션 반복)
    idx = np.minimum(np.arange(T)[:, None] + np.arange(K)[None], T - 1)
    Y = A[:, idx]                                        # [E,T,K,6]
    if model_hp["arch"] == "mlp":
        X = inp
    else:
        H = model_hp["history"]
        # 앞쪽은 첫 상태 반복으로 패딩 (추론 시 버퍼 초기화 방식과 동일)
        hidx = np.maximum(np.arange(T)[:, None] - (H - 1) + np.arange(H)[None], 0)
        X = inp[:, hidx]                                 # [E,T,H,in]
    X = torch.tensor(X.reshape(E * T, *X.shape[2:]), dtype=torch.float32)
    Y = torch.tensor(Y.reshape(E * T, K, C.DOF), dtype=torch.float32)
    return X, Y


# ------------------------------------------------------------------ 추론 러너
class PolicyRunner:
    """sim.rollout()에서 쓰는 배치 추론기.

    exec_mode (chunk>1일 때):
      'open_loop'      : K개를 예측해 K스텝 동안 그대로 실행 후 다시 예측
      'temporal_ensemble': 매 스텝 예측하고 겹치는 예측을 지수 가중 평균 (ACT 방식)
    """
    def __init__(self, model, exec_mode="open_loop", ens_k=0.1):
        self.m = model.eval()
        self.hp = model.hp
        self.exec_mode = exec_mode
        self.ens_k = ens_k

    def reset(self, starts, goals):
        self.goals = goals
        self.t = 0
        self.queue = []
        self.buf = None
        self.preds = {}

    def _inp(self, q):
        x = q
        if self.hp["goal_cond"]:
            x = np.concatenate([q, self.goals - q if self.hp.get("goal_rel") else self.goals], 1)
        if not self.m.is_seq:
            return x
        if self.buf is None:
            self.buf = [x] * self.hp["history"]
        else:
            self.buf = self.buf[1:] + [x]
        return np.stack(self.buf, 1)

    @torch.no_grad()
    def _predict(self, x):
        return self.m(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).numpy()

    def act(self, q):
        x = self._inp(q)  # RNN 버퍼는 매 스텝 갱신
        K = self.hp["chunk"]
        if K == 1:
            a = self._predict(x)[:, 0]
        elif self.exec_mode == "open_loop":
            if not self.queue:
                chunk = self._predict(x)
                self.queue = [chunk[:, k] for k in range(K)]
            a = self.queue.pop(0)
        else:
            self.preds[self.t] = self._predict(x)
            acts, ws = [], []
            for t0, ch in self.preds.items():
                k = self.t - t0
                if 0 <= k < K:
                    acts.append(ch[:, k])
                    ws.append(np.exp(-self.ens_k * k))  # k=0이 방금 한 예측. 오래된 예측일수록 가중치를 작게
            self.preds = {t0: ch for t0, ch in self.preds.items() if self.t - t0 < K - 1}
            ws = np.array(ws)[:, None, None]
            a = (np.stack(acts) * ws).sum(0) / ws.sum()
        self.t += 1
        return a
