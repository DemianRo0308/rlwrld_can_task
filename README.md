# RLWRLD RD Intern 기술 과제: Can 시연 선정과 한 스텝 지연

robomimic **Can** task, Multi-Human(MH) low_dim 데이터셋(300개 시연)을 사용한다.
1. 궤적 기준으로 학습용 시연 100개를 고른다.
2. 고른 100개와 무작위 100개로 학습한 BC-RNN 정책을 같은 조건에서 비교한다.
3. 제어가 한 스텝 늦어질 때 어느 구간에서 문제가 생기는지 본다.

리포트: `report.pdf`

## 환경

| 패키지 | 버전 |
|---|---|
| Python | 3.10.21 (macOS arm64, Apple M1, CPU only) |
| robomimic | 0.5.0 |
| robosuite | 1.5.1 |
| mujoco | 3.3.0 |
| torch | 2.5.1 |
| numpy | 2.2.6 |
| h5py | 3.16.0 |
| reportlab (리포트용) | 5.1.0 |

```bash
conda create -n rlwrld python=3.10 -y && conda activate rlwrld
# robomimic 0.5.0은 PyPI에 없어(최신 0.3.0) GitHub 태그로 설치한다.
# 의존성 egl_probe는 macOS에서 빌드되지 않아 --no-deps로 설치하고 나머지를 직접 설치한다.
pip install --no-deps "git+https://github.com/ARISE-Initiative/robomimic.git@v0.5.0"
pip install robosuite==1.5.1 mujoco==3.3.0 torch==2.5.1 torchvision==0.20.1 \
    diffusers==0.11.1 huggingface_hub==0.23.4 transformers==4.41.2 \
    h5py matplotlib "imageio[ffmpeg]" reportlab psutil tqdm termcolor tensorboard tensorboardX
# mujoco는 3.3.0으로 고정: 최신(3.17)에서는 robosuite 1.5.1의 관절 타입 assert가 실패한다.
export PYTHONPATH=$PWD/compat    # macOS에는 EGL이 없어 robomimic의 egl_probe 호출을 빈 함수로 대체
```

데이터: [robomimic v0.1 datasets](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html)의 Multi-Human 표 → Can → low_dim (`low_dim_v15.hdf5`)를 `data/can/mh/`에 둔다.

## 실행 순서

```bash
# 1단계: 기준 계산, 100개 선정, 무작위 100개 추출 (hdf5에 mask/path_top100, mask/random100 추가)
python scripts/select_demos.py
python scripts/plot_demo.py demo_67 demo_15            # 사례 그림
python -m robomimic.scripts.playback_dataset --dataset data/can/mh/low_dim_v15.hdf5 \
    --filter_key viz67 --video_path results/videos/demo_67.mp4 --render_image_names agentview

# 2단계: 학습 설정 생성 → 학습 (두 정책은 데이터 목록만 다름)
python scripts/make_config.py --epochs 400 --seed 1
OMP_NUM_THREADS=4 python -m robomimic.scripts.train --config configs/bc_rnn_selected.json
OMP_NUM_THREADS=4 python -m robomimic.scripts.train --config configs/bc_rnn_random.json

# 2·3단계: 평가 (같은 초기 상태 100개, 기본 2개 + 지연 1개)
bash scripts/run_eval.sh

# 3단계 확인: 정책 샘플링 시드만 바꿔 기본/지연 재평가 (노이즈 크기 확인)
SEL=$(ls trained_models/bc_rnn_selected/*/models/model_epoch_400.pth | tail -1)
python scripts/evaluate.py --ckpt $SEL --name selected_s2       --seed_base 2000
python scripts/evaluate.py --ckpt $SEL --name selected_delay_s2 --seed_base 2000 --delay 1

# 결과표, 롤아웃 한 쌍 비교 (리포트는 초기 상태 #6 사용)
python scripts/analyze.py --pair selected selected_delay --ep 6

# 리포트 (macOS 한글 폰트 /Library/Fonts/Arial Unicode.ttf 사용)
python scripts/make_report.py
```

## 결과 요약

| 평가 | 성공 (100개 초기 상태) |
|---|---|
| 선정 100 / 무작위 100 (2단계) | 64 / 62 |
| 기본 / 1스텝 지연, 샘플링 시드 A (3단계) | 64 / 72 |
| 기본 / 1스텝 지연, 샘플링 시드 B | 67 / 69 |

전체 지표: `results/summary_table.md`. 해석은 `report.pdf`.

## 고정한 조건과 시드

| 항목 | 값 |
|---|---|
| 1단계 기준 | 손끝(eef) 총 이동거리 (`obs/robot0_eef_pos` 인접 스텝 거리 합). 짧은 순 100개. 숙련도 라벨, 데모 번호 미사용 |
| 무작위 100개 | `numpy.random.default_rng(0)` (선정 목록과 41개 겹침) |
| 모델 | BC-RNN: LSTM 2층 × 400, 시퀀스 10, GMM 5모드, 관측 = eef 위치·자세, 그리퍼 상태, 캔 상태 (low_dim) |
| 학습 | 400 epoch × 100 업데이트 = 4만 업데이트, batch 100, lr 1e-4, **학습 시드 1** (두 정책 동일) |
| 평가 초기 상태 | `results/init_states.npz`: `np.random.seed(0)` 후 `env.reset()` 100번 → 시뮬레이터 상태 저장, 모든 평가가 재사용 |
| 종료 규칙 | 최대 400스텝(20초, 20Hz). 시뮬레이터 성공 판정(`env.is_success()["task"]`) 시 즉시 종료 |
| 정책 샘플링 시드 | 에피소드 i마다 `1000 + i` (3단계 재확인은 `2000 + i`) |
| 지연 | 매 스텝 직전 스텝의 정책 액션을 적용. 에피소드 시작 시 버퍼 = `[0,0,0,0,0,0,-1]`(정지 + 그리퍼 열림), 첫 스텝에 이 액션 적용 |

## 파일

| 경로 | 내용 |
|---|---|
| `scripts/select_demos.py` | 1단계 기준 계산과 선정 |
| `scripts/plot_demo.py` | 시연 궤적 그림 |
| `scripts/make_config.py` | 2단계 학습 설정 (BC-RNN) |
| `scripts/evaluate.py` | 평가, 한 스텝 지연, 실패 유형 기록, 궤적과 영상 저장 |
| `scripts/run_eval.sh` | 평가 3종 실행 |
| `scripts/analyze.py` | 결과표, 롤아웃 한 쌍 비교 그림 |
| `scripts/make_report.py` | `report.pdf` 생성 |
| `notes/step3_prediction.md` | 지연 실험 전에 적은 예측 |
| `results/` | 지표 CSV, 그림, 영상, 평가 JSON |
