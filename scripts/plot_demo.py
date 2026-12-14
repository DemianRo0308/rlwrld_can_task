"""1단계 사례 그림: 시연의 손끝 궤적과 그리퍼 상태를 그린다.

사용: python scripts/plot_demo.py demo_67 demo_15
  왼쪽  : 위에서 본 손끝 경로 (x-y 평면)
  가운데: 시간에 따른 손끝 높이(z)
  오른쪽: 시간에 따른 손끝 속도, 회색 음영 = 그리퍼 닫힌 구간(캔을 쥔 상태)
"""
import csv
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATASET = "data/can/mh/low_dim_v15.hdf5"
HZ = 20  # 제어 주기 20Hz -> 1스텝 = 0.05초

meta = {r["demo"]: r for r in csv.DictReader(open("results/demo_metrics.csv"))}
demos = sys.argv[1:] or ["demo_67", "demo_15"]
colors = ["tab:blue", "tab:orange", "tab:green"]

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
with h5py.File(DATASET, "r") as f:
    for c, k in zip(colors, demos):
        pos = f[f"data/{k}/obs/robot0_eef_pos"][:]
        closed = f[f"data/{k}/actions"][:, 6] > 0
        t = np.arange(len(pos)) / HZ
        speed = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1) * HZ]
        m = meta[k]
        label = f"{k} ({m['skill']}, {float(m['path_m']):.2f} m, {m['length_steps']} steps, " \
                f"{'selected' if m['in_path_top100'] == '1' else 'not selected'})"

        ax[0].plot(pos[:, 0], pos[:, 1], color=c, label=label)
        ax[0].scatter(*pos[0, :2], color=c, marker="o")
        ax[0].scatter(*pos[-1, :2], color=c, marker="x")
        ax[1].plot(t, pos[:, 2], color=c)
        ax[2].plot(t, speed, color=c)
        ax[2].fill_between(t, 0, speed.max() * 1.05, where=closed, color=c, alpha=0.12, step="mid")

ax[0].set(title="End-effector path, top view (o start, x end)", xlabel="x [m]", ylabel="y [m]")
ax[0].axis("equal")
ax[1].set(title="End-effector height", xlabel="time [s]", ylabel="z [m]")
ax[2].set(title="End-effector speed (shade = gripper closed)", xlabel="time [s]", ylabel="speed [m/s]")
fig.legend(loc="lower center", ncol=len(demos), fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = f"results/traj_{'_'.join(demos)}.png"
fig.savefig(out, dpi=130)
print("saved", out)
