"""MuJoCo 시뮬레이션 유틸: 데모 데이터 생성, 화면 없는(headless) 배치 롤아웃, 평가 지표."""
import mujoco
import numpy as np

import config as C

_MODEL = None


def mj_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = mujoco.MjModel.from_xml_path(C.XML_PATH)
    return _MODEL


def smoothstep(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 3.0 * tau ** 2 - 2.0 * tau ** 3


_CHECK_DATA = None


def pose_is_free(q):
    """자세 q에서 접촉(바닥 관통/자기 충돌)이 하나도 없으면 True."""
    global _CHECK_DATA
    model = mj_model()
    if _CHECK_DATA is None:
        _CHECK_DATA = mujoco.MjData(model)
    d = _CHECK_DATA
    d.qpos[:C.DOF] = q
    mujoco.mj_forward(model, d)
    return d.ncon == 0


def path_is_free(q0, q1, n_check=12):
    """관절공간 직선 보간 경로 위 n_check개 점이 모두 충돌 없음."""
    return all(pose_is_free(q0 + (q1 - q0) * a) for a in np.linspace(0, 1, n_check))


def sample_poses(mode, n, rng, low, high, fixed, jitter=0.0):
    """mode: 'fixed' -> 고정 자세(+선택적 jitter), 'wide' -> [low, high] 균등 샘플(충돌 자세 제외)."""
    if mode == "fixed":
        poses = np.repeat(fixed[None], n, axis=0).astype(np.float32)
        if jitter > 0:
            poses = poses + (rng.random((n, C.DOF)) - 0.5) * jitter
        return poses.astype(np.float32)
    if mode == "wide":
        out = []
        while len(out) < n:
            q = rng.uniform(low, high).astype(np.float32)
            if pose_is_free(q):
                out.append(q)
        return np.stack(out)
    raise ValueError(mode)


def sample_pairs(start_mode, goal_mode, n, rng, start_jitter=0.0):
    """시작/목표 쌍 샘플. 보간 경로가 바닥을 지나는 쌍은 다시 뽑는다."""
    starts, goals = [], []
    while len(starts) < n:
        s = sample_poses(start_mode, 1, rng, C.START_LOW, C.START_HIGH, C.FIXED_POS1, start_jitter)[0]
        g = sample_poses(goal_mode, 1, rng, C.GOAL_LOW, C.GOAL_HIGH, C.FIXED_POS2)[0]
        if start_mode == goal_mode == "fixed" or path_is_free(s, g):
            starts.append(s)
            goals.append(g)
    return np.stack(starts), np.stack(goals)


def generate_episodes(start_mode="fixed", goal_mode="fixed", num_episodes=C.NUM_EPISODES,
                      steps=C.STEPS_PER_EP, hold=C.HOLD_STEPS, ctrl_noise=C.CTRL_NOISE,
                      start_jitter=0.0, seed=C.SEED):
    """원본 201/202와 같은 방식(smoothstep 보간 + 미세 노이즈)의 전문가 데모.

    반환: states [E,T,6], actions [E,T,6], starts [E,6], goals [E,6]  (T = steps + hold)
    states[t]는 actions[t]를 적용하기 직전의 관절각 (원본과 같은 s_t -> a_t 정렬)
    """
    rng = np.random.default_rng(seed)
    model = mj_model()
    data = mujoco.MjData(model)
    starts, goals = sample_pairs(start_mode, goal_mode, num_episodes, rng, start_jitter)
    T = steps + hold
    S = np.zeros((num_episodes, T, C.DOF), np.float32)
    A = np.zeros((num_episodes, T, C.DOF), np.float32)
    for e in range(num_episodes):
        mujoco.mj_resetData(model, data)
        data.qpos[:C.DOF] = starts[e]
        data.qvel[:C.DOF] = 0.0
        mujoco.mj_forward(model, data)
        for t in range(T):
            s = smoothstep(t / (steps - 1))
            noise = (rng.random(C.DOF) - 0.5) * ctrl_noise
            ctrl = (1 - s) * starts[e] + s * goals[e] + noise
            S[e, t] = data.qpos[:C.DOF]
            A[e, t] = ctrl
            data.ctrl[:C.DOF] = ctrl
            mujoco.mj_step(model, data)
    return dict(states=S, actions=A, starts=starts, goals=goals)


# ---------------------------------------------------------------- 평가 시나리오
def eval_scenarios(n=C.EVAL_EPISODES, seed=C.EVAL_SEED):
    """평가용 시작/목표 집합. 모든 실험에서 동일한 시드로 같은 문제를 풉니다."""
    rng = np.random.default_rng(seed)
    ws_starts, fixed_goal = sample_pairs("wide", "fixed", n, rng)
    wide_starts, wide_goals = sample_pairs("wide", "wide", n, rng)
    return {
        # 학습 시작점 그대로 (외운 경로 재현)
        "train_start": (C.FIXED_POS1[None].copy(), C.FIXED_POS2[None].copy()),
        # 원본 inference 스크립트의 미학습 시작점
        "unseen_start": (C.UNSEEN_START_POS[None].copy(), C.FIXED_POS2[None].copy()),
        # 넓은 범위의 무작위 시작점 -> 고정 목표
        "wide_start": (ws_starts, fixed_goal),
        # 무작위 시작점 -> 무작위 목표 (목표 입력이 있어야 풀 수 있음)
        "wide_start_goal": (wide_starts, wide_goals),
    }


class ExpertPolicy:
    """참고용 전문가(시간 인덱스 기반 smoothstep). 평가 프로토콜이 공정한지 확인할 때 사용."""
    def reset(self, starts, goals):
        self.starts, self.goals, self.t = starts, goals, 0

    def act(self, q):
        s = smoothstep(self.t / (C.STEPS_PER_EP - 1))
        self.t += 1
        return (1 - s) * self.starts + s * self.goals


def rollout(policy, starts, goals, steps=C.EVAL_STEPS, push_step=None, push_qvel=None, keep_traj=False):
    """N개 환경을 동시에 굴리고 정책 추론은 배치로 수행 (화면 없음)."""
    model = mj_model()
    n = len(starts)
    datas = [mujoco.MjData(model) for _ in range(n)]
    for d, s in zip(datas, starts):
        mujoco.mj_resetData(model, d)
        d.qpos[:C.DOF] = s
        mujoco.mj_forward(model, d)
    policy.reset(starts.astype(np.float32), goals.astype(np.float32))
    ctrls = np.zeros((steps, n, C.DOF), np.float32)
    qs = np.zeros((steps + 1, n, C.DOF), np.float32)
    for t in range(steps):
        if push_step is not None and t == push_step:
            for d in datas:
                d.qvel[:C.DOF] += push_qvel
        q = np.stack([d.qpos[:C.DOF] for d in datas]).astype(np.float32)
        qs[t] = q
        a = np.asarray(policy.act(q), np.float32)
        a = np.nan_to_num(a)
        ctrls[t] = a
        for d, ai in zip(datas, a):
            d.ctrl[:C.DOF] = ai
            mujoco.mj_step(model, d)
    qs[steps] = np.stack([d.qpos[:C.DOF] for d in datas])
    err_t = np.abs(qs - goals[None]).max(axis=2)                     # [T+1, N]
    final_err = err_t[-1]
    # 도달 스텝: 오차가 tol 이하로 들어온 뒤 끝까지 유지된 첫 스텝 (도달 못하면 nan)
    inside = err_t <= C.SUCCESS_TOL
    stay = np.flip(np.cumprod(np.flip(inside, 0), 0), 0).astype(bool)
    reach = np.where(stay.any(0), stay.argmax(0), np.nan).astype(float)
    # 부드러움: 명령의 2차 차분 크기 평균 (작을수록 부드러움), 최대 1차 차분(튐)
    d2 = np.abs(np.diff(ctrls, n=2, axis=0)).mean(axis=(0, 2))
    d1max = np.abs(np.diff(ctrls, n=1, axis=0)).max(axis=(0, 2))
    out = dict(final_err=final_err, success=final_err <= C.SUCCESS_TOL, smooth_d2=d2, jump_max=d1max,
               reach_step=reach, qs=qs)
    if keep_traj:
        out.update(ctrls=ctrls)
    return out


def summarize(res, expert_qs=None):
    succ = res["success"]
    reach = res["reach_step"][succ]
    out = dict(
        success_rate=float(succ.mean()),
        final_err_mean=float(res["final_err"].mean()),
        final_err_median=float(np.median(res["final_err"])),
        reach_step=float(np.mean(reach)) if len(reach) else float("nan"),   # 성공한 에피소드 평균
        smooth_d2=float(res["smooth_d2"].mean()),
        jump_max=float(res["jump_max"].mean()),
        n=int(len(succ)),
    )
    if expert_qs is not None:
        # 궤적 충실도: 같은 시작/목표에서 전문가 궤적과의 평균 관절 오차 [rad]
        out["track_err"] = float(np.abs(res["qs"] - expert_qs).mean())
    return out


_EXPERT_CACHE = {}


def expert_traj(key, starts, goals, steps):
    ck = (key, steps, starts.tobytes(), goals.tobytes())
    if ck not in _EXPERT_CACHE:
        _EXPERT_CACHE[ck] = rollout(ExpertPolicy(), starts, goals, steps=steps)["qs"]
    return _EXPERT_CACHE[ck]


def evaluate_policy(policy, scenarios=None, names=None, steps=C.EVAL_STEPS):
    scenarios = scenarios or eval_scenarios()
    names = names or list(scenarios)
    out = {}
    for k in names:
        push = k.endswith("_push")          # 예: 'wide_start_goal_push' = 같은 문제 + 60스텝째 외란
        s, g = scenarios[k[:-5] if push else k]
        kw = dict(push_step=C.PUSH_STEP, push_qvel=C.PUSH_QVEL) if push else {}
        exp_qs = None if push else expert_traj(k, s, g, steps)
        out[k] = summarize(rollout(policy, s, g, steps=steps, **kw), exp_qs)
    return out


def site_pos(qpos, site="gripperframe"):
    """관절각 -> 그리퍼 끝 위치 (뷰어 마커용 FK)."""
    model = mj_model()
    d = mujoco.MjData(model)
    d.qpos[:C.DOF] = qpos
    mujoco.mj_forward(model, d)
    return d.site(site).xpos.copy()
