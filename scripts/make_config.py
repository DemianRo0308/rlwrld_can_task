"""2단계: 두 정책(직접 선정 100개 / 무작위 100개)의 학습 설정 파일을 만든다.

두 설정은 hdf5_filter_key(어떤 시연 목록으로 학습할지)와 실험 이름만 다르고
모델, 시드, 업데이트 수는 전부 같다.

모델: BC-RNN (LSTM 2층 x 400, 10스텝 시퀀스, GMM 5모드)
  - robomimic 논문에서 Multi-Human 데이터에 가장 잘 맞았던 BC 계열 설정.
  - GMM: 여러 사람이 서로 다른 방식으로 조작하므로, 행동을 정규분포 하나가 아니라
    여러 개의 섞임으로 표현한다.
"""
import argparse
import json
import os

import robomimic
from robomimic.config import config_factory

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=300)        # 1 epoch = 100 업데이트
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
os.makedirs(f"{root}/configs", exist_ok=True)

for name, key in [("selected", "path_top100"), ("random", "random100")]:
    cfg = config_factory("bc")
    with cfg.values_unlocked():
        cfg.experiment.name = f"bc_rnn_{name}"
        cfg.experiment.validate = False
        cfg.experiment.rollout.enabled = False          # 평가는 scripts/evaluate.py에서 따로, 같은 초기 상태로
        cfg.experiment.save.enabled = True
        cfg.experiment.save.every_n_epochs = 100
        cfg.experiment.epoch_every_n_steps = 100
        cfg.experiment.logging.log_tb = True

        cfg.train.data = [{"path": f"{root}/data/can/mh/low_dim_v15.hdf5"}]
        cfg.train.output_dir = f"{root}/trained_models"
        cfg.train.hdf5_filter_key = key
        cfg.train.num_epochs = args.epochs
        cfg.train.seed = args.seed
        cfg.train.cuda = False
        cfg.train.batch_size = 100
        cfg.train.seq_length = 10

        cfg.observation.modalities.obs.low_dim = [
            "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]

        cfg.algo.optim_params.policy.learning_rate.initial = 1e-4
        cfg.algo.actor_layer_dims = []
        cfg.algo.rnn.enabled = True
        cfg.algo.rnn.horizon = 10
        cfg.algo.rnn.hidden_dim = 400
        cfg.algo.rnn.num_layers = 2
        cfg.algo.gmm.enabled = True
        cfg.algo.gmm.num_modes = 5

    out = f"{root}/configs/bc_rnn_{name}.json"
    with open(out, "w") as f:
        json.dump(json.loads(cfg.dump()), f, indent=2)
    print("wrote", out, "| filter:", key, "| epochs:", args.epochs, "| seed:", args.seed)

print("robomimic", robomimic.__version__)
