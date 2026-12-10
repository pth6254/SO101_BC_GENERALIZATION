"""STEP 3. 시작/목표를 화면에 표시하는 GLFW 뷰어.

표시 내용
  - 초록 반투명 로봇 + 초록 구 : 시작 자세와 그때의 그리퍼 끝 위치
  - 빨강 반투명 로봇 + 빨강 구 : 목표 자세와 그때의 그리퍼 끝 위치
  - 노란 점                  : 실제 그리퍼 끝이 지나간 궤적
  - 좌상단 글자              : 스텝, 현재 최대 관절 오차, 성공/실패, 누적 성공률
조작: R = 새 에피소드, SPACE = 일시정지, 마우스 = 카메라 (원본과 동일)

설정은 아래 상수를 직접 수정합니다.
  SNAPSHOT=True 이면 창을 띄우지 않고 figures/에 PNG 한 장을 저장합니다(화면 없는 환경 확인용).
"""
import time

import glfw
import mujoco
import numpy as np

import config as C
import sim
from evaluate import load_any
from models import PolicyRunner

# ---- 설정 상수 ----
CHECKPOINT = C.CKPT_DIR / "s5_final_mlp_s42.pt"      # 원본: C.ORIG_DIR / "so101_mlp_bc_p2p_v2.pt"
START_MODE = "random"      # 'train'(원본 시작점) | 'unseen'(원본 inference 시작점) | 'random'
GOAL_MODE = "random"       # 'fixed'(원본 목표) | 'random'
EPISODE_STEPS = C.EVAL_STEPS
HOLD_AFTER = 60            # 에피소드 끝에서 결과를 보여 주는 정지 스텝 수
SNAPSHOT = False
SNAPSHOT_SEED = 7
SNAPSHOT_FILE = C.FIG_DIR / "viewer_snapshot.png"

GREEN = (0.1, 0.9, 0.2)
RED = (0.95, 0.15, 0.15)


def sample_task(rng, start_mode=None, goal_mode=None):
    start = {"train": C.FIXED_POS1, "unseen": C.UNSEEN_START_POS}.get(start_mode or START_MODE)
    goal = C.FIXED_POS2 if (goal_mode or GOAL_MODE) == "fixed" else None
    while True:
        s = start if start is not None else sim.sample_poses("wide", 1, rng, C.START_LOW, C.START_HIGH, None)[0]
        g = goal if goal is not None else sim.sample_poses("wide", 1, rng, C.GOAL_LOW, C.GOAL_HIGH, None)[0]
        if sim.path_is_free(s, g) or (start is not None and goal is not None):
            return s.astype(np.float32), g.astype(np.float32)


def add_sphere(scn, pos, rgb, size=0.018, alpha=0.9):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                        np.asarray(pos, float), np.eye(3).flatten(), np.array([*rgb, alpha], np.float32))
    scn.ngeom += 1


def add_ghost(model, ghost_data, opt, scn, rgb, alpha=0.22):
    """다른 MjData(시작/목표 자세)의 로봇 형상을 반투명 색으로 장면에 추가."""
    n0 = scn.ngeom
    mujoco.mjv_addGeoms(model, ghost_data, opt, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
    for i in range(n0, scn.ngeom):
        scn.geoms[i].rgba[:] = (*rgb, alpha)
        scn.geoms[i].segid = -1


class Episode:
    def __init__(self, model, policy, rng, start_mode=None, goal_mode=None):
        self.model, self.policy, self.rng = model, policy, rng
        self.modes = (start_mode, goal_mode)
        self.data = mujoco.MjData(model)
        self.g_start, self.g_goal = mujoco.MjData(model), mujoco.MjData(model)
        self.n_done = self.n_succ = 0
        self.new()

    def new(self):
        self.start, self.goal = sample_task(self.rng, *self.modes)
        for d, q in ((self.data, self.start), (self.g_start, self.start), (self.g_goal, self.goal)):
            mujoco.mj_resetData(self.model, d)
            d.qpos[:C.DOF] = q
            mujoco.mj_forward(self.model, d)
        self.p_start = self.g_start.site("gripperframe").xpos.copy()
        self.p_goal = self.g_goal.site("gripperframe").xpos.copy()
        self.policy.reset(self.start[None], self.goal[None])
        self.t, self.trail, self.result = 0, [], None

    def step(self):
        if self.t < EPISODE_STEPS:
            a = self.policy.act(self.data.qpos[:C.DOF].astype(np.float32)[None])[0]
            self.data.ctrl[:C.DOF] = a
            mujoco.mj_step(self.model, self.data)
            if self.t % 4 == 0:
                self.trail.append(self.data.site("gripperframe").xpos.copy())
        self.t += 1
        if self.t == EPISODE_STEPS:
            ok = self.err() <= C.SUCCESS_TOL
            self.result = "SUCCESS" if ok else "FAIL"
            self.n_done += 1
            self.n_succ += ok
        if self.t >= EPISODE_STEPS + HOLD_AFTER:
            self.new()

    def err(self):
        return float(np.abs(self.data.qpos[:C.DOF] - self.goal).max())

    def decorate(self, scn, opt):
        add_ghost(self.model, self.g_start, opt, scn, GREEN)
        add_ghost(self.model, self.g_goal, opt, scn, RED)
        add_sphere(scn, self.p_start, GREEN)
        add_sphere(scn, self.p_goal, RED)
        for p in self.trail[-150:]:
            add_sphere(scn, p, (1.0, 0.85, 0.1), size=0.004, alpha=0.8)

    def text(self):
        left = "Step\nMax joint err\nTolerance\nStatus\nSuccess so far\nStart (green)\nGoal (red)"
        status = self.result or "running"
        rate = f"{self.n_succ}/{self.n_done}" if self.n_done else "-"
        right = (f"{min(self.t, EPISODE_STEPS)}/{EPISODE_STEPS}\n{self.err():.3f} rad\n{C.SUCCESS_TOL} rad\n{status}\n{rate}\n"
                 f"{np.round(self.start, 2).tolist()}\n{np.round(self.goal, 2).tolist()}")
        return left, right


def setup_camera(cam):
    cam.azimuth, cam.elevation, cam.distance = 120.0, -25.0, 1.0
    cam.lookat[:] = [0.0, 0.0, 0.15]


def snapshot(checkpoint=None, out_file=None, start_mode=None, goal_mode=None, seed=None, title=""):
    """창 없이 한 에피소드를 끝까지 굴린 뒤 마커가 그려진 마지막 장면을 PNG로 저장."""
    model = sim.mj_model()
    policy = PolicyRunner(load_any(checkpoint or CHECKPOINT))
    ep = Episode(model, policy, np.random.default_rng(SNAPSHOT_SEED if seed is None else seed), start_mode, goal_mode)
    for _ in range(EPISODE_STEPS):
        ep.step()
    r = mujoco.Renderer(model, 480, 640)
    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    setup_camera(cam)
    r.update_scene(ep.data, cam, opt)
    ep.decorate(r.scene, opt)
    img = r.render()
    import matplotlib.pyplot as plt
    out_file = out_file or SNAPSHOT_FILE
    fig = plt.figure(figsize=(6.4, 5.0), dpi=110)
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"{title}\nstart(green) -> goal(red) | final max joint err {ep.err():.3f} rad -> {ep.result}", fontsize=9)
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] 스냅샷 저장: {out_file} (오차 {ep.err():.3f} rad, {ep.result})")
    return ep.err()


def main():
    print(f"[*] 체크포인트: {CHECKPOINT.name}  시작={START_MODE}  목표={GOAL_MODE}")
    if SNAPSHOT:
        return snapshot()
    model = sim.mj_model()
    policy = PolicyRunner(load_any(CHECKPOINT))

    if not glfw.init():
        raise RuntimeError("GLFW 초기화 실패")
    window = glfw.create_window(1200, 900, "SO101 BC viewer - start(green) / goal(red)", None, None)
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    scn = mujoco.MjvScene(model, maxgeom=3000)
    con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    setup_camera(cam)
    ep = Episode(model, policy, np.random.default_rng())
    state = dict(paused=False, lx=0.0, ly=0.0)

    def on_key(win, key, sc, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_R:
            ep.new()
        elif key == glfw.KEY_SPACE:
            state["paused"] = not state["paused"]

    def on_move(win, x, y):
        dx, dy = x - state["lx"], y - state["ly"]
        state["lx"], state["ly"] = x, y
        l = glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        rgt = glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        mid = glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
        if not (l or rgt or mid):
            return
        _, h = glfw.get_window_size(win)
        shift = glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
        act = (mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V) if rgt else \
              (mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V) if l else \
              mujoco.mjtMouse.mjMOUSE_ZOOM
        mujoco.mjv_moveCamera(model, act, dx / h, dy / h, cam)   # MuJoCo 4: scn 인자 없음

    glfw.set_key_callback(window, on_key)
    glfw.set_cursor_pos_callback(window, on_move)
    glfw.set_scroll_callback(window, lambda w, xo, yo: mujoco.mjv_moveCamera(
        model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * yo, cam))

    while not glfw.window_should_close(window):
        t0 = time.time()
        if not state["paused"]:
            ep.step()
        w, h = glfw.get_framebuffer_size(window)
        vp = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjv_updateScene(model, ep.data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
        ep.decorate(scn, opt)
        mujoco.mjr_render(vp, scn, con)
        left, right = ep.text()
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp, left, right, con)
        glfw.swap_buffers(window)
        glfw.poll_events()
        dt = model.opt.timestep - (time.time() - t0)
        if dt > 0:
            time.sleep(dt)
    glfw.terminate()


if __name__ == "__main__":
    main()
