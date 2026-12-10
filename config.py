"""공통 설정 상수.

과제 규칙: 명령줄 옵션은 없고, 설정을 바꿀 때는 이 파일(또는 각 step 스크립트 맨 위의
실험 목록)의 상수를 직접 수정합니다.
"""
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
ORIG_DIR = BASE_DIR / "baseline_original"          # 원본 201/202 코드와 XML (수정하지 않음)
XML_PATH = str(ORIG_DIR / "scene.xml")
CKPT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"

SEED = 42
DOF = 6
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# ---- 원본 코드의 고정 시작/목표 자세 ----
FIXED_POS1 = np.array([-0.6, -0.4, 0.5, -0.3, 0.2, 0.01], dtype=np.float32)
FIXED_POS2 = np.array([0.7, 0.5, -0.4, 0.6, -0.5, 0.035], dtype=np.float32)
# 원본 *_inference.py에 쓰인 "미학습 시작 자세"
UNSEEN_START_POS = np.array([-0.10, -0.80, 0.15, 0.20, -0.10, 0.000], dtype=np.float32)

# ---- 다양화에 쓰는 관절 범위 [rad] (관절 한계 안쪽, 바닥 충돌 없는 범위) ----
START_LOW = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, 0.0], dtype=np.float32)
START_HIGH = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.5], dtype=np.float32)
GOAL_LOW = START_LOW.copy()
GOAL_HIGH = START_HIGH.copy()

# ---- 데이터 생성 기본값 (원본과 동일: 100 에피소드 x 100 스텝 = 10,000개) ----
NUM_EPISODES = 100
STEPS_PER_EP = 100       # smoothstep 보간 구간 길이
HOLD_STEPS = 0           # 보간 후 목표를 유지하는 추가 스텝 (원본은 0)
CTRL_NOISE = 0.006       # 원본 201의 미세 제어 노이즈 폭
TRAIN_RATIO = 0.8        # 에피소드 단위 분할

# ---- 학습 기본값 (원본 201과 동일) ----
EPOCHS = 40
LR = 1e-3
BATCH_SIZE = 64
HIDDEN = 128
HISTORY = 10             # RNN/LSTM 입력 프레임 수 (원본 202와 동일)

# ---- 평가 ----
EVAL_EPISODES = 100      # 화면 없이 반복할 롤아웃 수 N
EVAL_STEPS = 300         # 0.6 s. 전문가 궤적은 이 시간 안에 오차 0.1 rad 이하로 수렴
SUCCESS_TOL = 0.1        # 성공 = 최종 관절 오차(6관절 중 최대 절대 오차) <= 0.1 rad
EVAL_SEED = 2026         # 평가용 시작/목표 샘플 시드 (학습 시드와 다름)

# ---- 외란 시나리오 (STEP 8): PUSH_STEP 스텝째에 관절 속도를 순간적으로 더함 ----
PUSH_STEP = 60
PUSH_QVEL = np.array([10.0, -10.0, 10.0, -10.0, 10.0, 0.0], dtype=np.float32)   # [rad/s], 자세가 약 0.5 rad 밀림
