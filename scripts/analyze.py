"""결과 정리.

1) 결과표: results/eval_*.json -> 성공 횟수, 실패 유형, 첫 잡기 시점, 닫기 명령 횟수
2) 롤아웃 한 쌍 비교: 같은 초기 상태(ep)의 기본/지연 궤적을 겹쳐 그리고,
   두 궤적이 처음 달라진 스텝(손끝 위치 차이 > 1 cm)을 찾는다.

사용: python scripts/analyze.py --pair selected selected_delay --ep 7
"""
import argparse
import glob
import json
import os

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
HZ = 20
DIVERGE_M = 0.01


def table():
    rows = []
    for p in sorted(glob.glob(f"{ROOT}/results/eval_*.json")):
        s = json.load(open(p))
        eps = s["episodes"]
        fg = [e["first_grasp"] for e in eps if e["first_grasp"] >= 0]
        succ_steps = [e["steps"] for e in eps if e["success"]]
        rows.append(dict(
            name=s["name"], success=f"{s['success']}/{s['n']}",
            no_grasp=s["outcomes"]["no_grasp"], dropped=s["outcomes"]["dropped"],
            timeout_holding=s["outcomes"]["timeout_holding"],
            first_grasp_med=int(np.median(fg)) if fg else None,
            close_cmds_mean=round(float(np.mean([e["close_cmds"] for e in eps])), 2),
            success_steps_med=int(np.median(succ_steps)) if succ_steps else None))
    keys = list(rows[0].keys())
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    md = "\n".join(lines)
    open(f"{ROOT}/results/summary_table.md", "w").write(md + "\n")
    print(md)


def pair(base, delay, ep):
    A = np.load(f"{ROOT}/results/traces/{base}_ep{ep}.npz")
    B = np.load(f"{ROOT}/results/traces/{delay}_ep{ep}.npz")
    n = min(len(A["eef"]), len(B["eef"]))
    d = np.linalg.norm(A["eef"][:n] - B["eef"][:n], axis=1)
    div = int(np.argmax(d > DIVERGE_M)) if (d > DIVERGE_M).any() else -1

    def first(x):
        idx = np.where(x)[0]
        return int(idx[0]) if len(idx) else -1
    info = dict(ep=ep, diverge_step=div, diverge_time_s=div / HZ if div >= 0 else None,
                base_first_grasp=first(A["grasp"]), delay_first_grasp=first(B["grasp"]),
                base_len=len(A["eef"]), delay_len=len(B["eef"]),
                base_close_cmd=first(A["act_policy"][:, 6] > 0),
                delay_close_cmd=first(B["act_policy"][:, 6] > 0))
    print(json.dumps(info, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for tr, c, lab in [(A, "tab:blue", f"base ({len(A['eef'])} steps)"),
                       (B, "tab:red", f"1-step delay ({len(B['eef'])} steps)")]:
        t = np.arange(len(tr["eef"])) / HZ
        dist = np.linalg.norm(tr["eef"] - tr["can"], axis=1)
        ax[0].plot(t, dist, color=c, label=lab)
        ax[1].plot(t, tr["eef"][:, 2], color=c, label=lab)
        ax[1].plot(t, tr["can"][:, 2], color=c, ls="--", alpha=0.6)
        ax[2].plot(t, tr["act_applied"][:, 6], color=c, label=lab, drawstyle="steps-post")
        ax[2].fill_between(t, -1.1, 1.1, where=tr["grasp"].astype(bool), color=c, alpha=0.12, step="post")
    for a in ax:
        if div >= 0:
            a.axvline(div / HZ, color="k", ls=":", lw=1)
    ax[0].set(title="Gripper-to-can distance", xlabel="time [s]", ylabel="m")
    ax[1].set(title="Height: gripper (solid), can (dashed)", xlabel="time [s]", ylabel="z [m]")
    ax[2].set(title="Applied gripper cmd (+1 close), shade = grasping", xlabel="time [s]")
    ax[0].legend()
    fig.suptitle(f"Initial state #{ep}: dotted line = first divergence (> 1 cm) at "
                 f"{info['diverge_time_s']} s")
    fig.tight_layout()
    out = f"{ROOT}/results/pair_ep{ep}.png"
    fig.savefig(out, dpi=120)

    # 장면 비교: 처음 달라진 순간 / 기본의 첫 잡기 / 각자 마지막
    va = imageio.mimread(f"{ROOT}/results/videos/{base}_ep{ep}.mp4", memtest=False)
    vb = imageio.mimread(f"{ROOT}/results/videos/{delay}_ep{ep}.mp4", memtest=False)
    keys = [k for k in [div, info["base_first_grasp"], info["delay_first_grasp"]] if k >= 0]
    keys = sorted(set(keys)) + [None]
    cols = []
    for k in keys:
        fa = va[min(k, len(va) - 1)] if k is not None else va[-1]
        fb = vb[min(k, len(vb) - 1)] if k is not None else vb[-1]
        cols.append(np.concatenate([fa, fb], axis=0))
    strip = np.concatenate(cols, axis=1)
    imageio.imwrite(f"{ROOT}/results/pair_ep{ep}_frames.png", strip)
    print("saved", out, "and frames at steps", keys, "(top = base, bottom = delay)")
    json.dump(info, open(f"{ROOT}/results/pair_ep{ep}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2)
    ap.add_argument("--ep", type=int)
    a = ap.parse_args()
    table()
    if a.pair:
        pair(a.pair[0], a.pair[1], a.ep)
