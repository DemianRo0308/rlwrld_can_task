"""1단계: 300개 시연 중 학습용 100개 선정.

기준: 로봇 손끝(end-effector, eef)의 총 이동거리. 짧을수록 좋다고 본다.
  - eef 위치는 매 스텝 obs/robot0_eef_pos (x, y, z, 단위 m)에 기록되어 있다.
  - 총 이동거리 = 인접 스텝 사이 거리의 합.
선정에는 숙련도 라벨(mask/better 등)과 데모 번호를 쓰지 않는다.
숙련도 라벨은 선정이 끝난 뒤 '확인용'으로만 읽는다.

출력:
  - results/demo_metrics.csv : 데모별 이동거리, 길이, 그리퍼 닫힘 횟수, 숙련도
  - hdf5 mask에 두 목록을 추가: 'path_top100', 'random100'
    (robomimic은 config의 train.hdf5_filter_key로 이 목록만 골라 학습한다)
"""
import argparse
import csv
import os

import h5py
import numpy as np

RANDOM_SEED = 0  # 무작위 100개 추출용 시드


def path_length(pos):
    return float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())


def gripper_closes(actions):
    # 액션 마지막 차원: -1 = 열기, +1 = 닫기. 열림->닫힘으로 바뀐 횟수를 센다.
    closed = actions[:, 6] > 0
    return int(np.sum(~closed[:-1] & closed[1:]) + closed[0])


def main(path):
    with h5py.File(path, "a") as f:
        data = f["data"]
        demos = sorted(data.keys(), key=lambda k: int(k.split("_")[1]))

        metrics = {}
        for k in demos:
            pos = data[k]["obs"]["robot0_eef_pos"][:]
            act = data[k]["actions"][:]
            metrics[k] = dict(path=path_length(pos), length=len(act), closes=gripper_closes(act))

        # --- 선정: 이동거리 짧은 순 100개 (숙련도 미사용) ---
        chosen = sorted(demos, key=lambda k: metrics[k]["path"])[:100]
        # --- 비교군: 무작위 100개 ---
        rng = np.random.default_rng(RANDOM_SEED)
        random100 = sorted(rng.choice(demos, size=100, replace=False).tolist(),
                           key=lambda k: int(k.split("_")[1]))

        for name, keys in [("path_top100", chosen), ("random100", random100)]:
            mpath = f"mask/{name}"
            if mpath in f:
                del f[mpath]
            f[mpath] = np.array(keys, dtype="S")

        # --- 선정 후 확인: 숙련도 그룹 ---
        group = {}
        for g in ["better", "okay", "worse"]:
            for k in f["mask"][g][:]:
                group[k.decode()] = g

    os.makedirs("results", exist_ok=True)
    chosen_set, random_set = set(chosen), set(random100)
    with open("results/demo_metrics.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["demo", "path_m", "length_steps", "gripper_closes", "skill", "in_path_top100", "in_random100"])
        for k in demos:
            m = metrics[k]
            w.writerow([k, f"{m['path']:.4f}", m["length"], m["closes"], group[k],
                        int(k in chosen_set), int(k in random_set)])

    cut = metrics[chosen[-1]]["path"]
    print(f"선정 컷오프 이동거리: {cut:.3f} m")
    for name, keys in [("path_top100", chosen), ("random100", random100)]:
        cnt = {g: sum(group[k] == g for k in keys) for g in ["better", "okay", "worse"]}
        print(f"{name}: {cnt}  겹침={len(set(keys) & chosen_set)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/can/mh/low_dim_v15.hdf5")
    main(ap.parse_args().dataset)
