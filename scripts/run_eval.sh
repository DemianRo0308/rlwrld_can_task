#!/usr/bin/env bash
# 2·3단계 평가 전체 실행 (학습이 끝난 뒤).
# 같은 초기 상태 100개(results/init_states.npz), 같은 종료 규칙(400스텝 / 성공 시 종료).
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/compat
PY=${PY:-python}
EPOCH=${EPOCH:-400}
SEL=$(ls trained_models/bc_rnn_selected/*/models/model_epoch_${EPOCH}.pth | tail -1)
RND=$(ls trained_models/bc_rnn_random/*/models/model_epoch_${EPOCH}.pth | tail -1)
REC="0 1 2 3 4 5 6 7 8 9"
mkdir -p logs results/videos

# 초기 상태 목록을 먼저 한 번 만든다 (이후 모든 평가가 같은 파일을 읽음)
$PY -c "
import robomimic.utils.file_utils as F, robomimic.utils.env_utils as E, sys
sys.path.insert(0, 'scripts'); import evaluate as ev
_, ck = F.policy_from_checkpoint(ckpt_path='$SEL', verbose=False)
env = E.create_env_from_metadata(ck['env_metadata'], render=False, render_offscreen=False, use_image_obs=False)
ev.get_init_states(env, 100, 'results/init_states.npz')"

$PY scripts/evaluate.py --ckpt "$SEL" --name selected       --record $REC > logs/eval_selected.log 2>&1 &
$PY scripts/evaluate.py --ckpt "$RND" --name random                       > logs/eval_random.log 2>&1 &
$PY scripts/evaluate.py --ckpt "$SEL" --name selected_delay --delay 1 --record $REC > logs/eval_selected_delay.log 2>&1 &
wait
grep "==" logs/eval_*.log
