"""2·3단계 평가: 학습된 정책을 고정된 초기 상태 목록에서 돌려 성공 횟수를 센다.

사용 예:
  python scripts/evaluate.py --ckpt <model.pth> --name selected            # 기본 환경
  python scripts/evaluate.py --ckpt <model.pth> --name selected_delay --delay 1   # 한 스텝 지연

공정한 비교를 위한 고정 사항
  - 초기 상태: results/init_states.npz (처음 실행 때 시드 0으로 N개 생성, 이후 재사용)
  - 종료 규칙: 최대 HORIZON(400) 스텝, 시뮬레이터 성공 판정(env.is_success()["task"])이 나오면 즉시 종료
  - 에피소드마다 같은 난수 시드(정책의 GMM 샘플링용)

한 스텝 지연(--delay 1)
  - 매 스텝 정책이 새 액션 a_t를 내지만, 환경에는 버퍼에 있던 직전 액션 a_{t-1}을 적용한다.
  - 에피소드 시작 시 버퍼 = INIT_ACTION (팔 정지 + 그리퍼 열림). 첫 스텝에는 이 액션이 적용된다.

에피소드별 기록 (구간 분석용)
  - first_grasp: 처음 캔을 쥔 스텝 (없으면 -1)
  - close_cmds: 정책이 그리퍼 '닫기'를 새로 명령한 횟수 (다시 잡기 시도 횟수)
  - dropped: 한 번 쥔 뒤 캔을 놓쳤는데 성공하지 못함
  - outcome: success / no_grasp(접근·잡기 실패) / dropped(옮기다 떨어뜨림) / timeout_holding(쥔 채 시간 초과)
"""
import argparse
import json
import os

import numpy as np
import torch

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils

HORIZON = 400
INIT_ACTION = np.array([0, 0, 0, 0, 0, 0, -1.0])   # 정지 + 그리퍼 열림
ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))


def grasping(env):
    e = env.env
    g = e.robots[0].gripper
    g = g["right"] if isinstance(g, dict) else g
    return bool(e._check_grasp(gripper=g, object_geoms=e.objects[e.object_id]))


def can_pos(env):
    e = env.env
    return e.sim.data.body_xpos[e.obj_body_id["Can"]].copy()


def get_init_states(env, n, path):
    if os.path.exists(path):
        s = np.load(path)["states"]
        assert len(s) >= n, f"{path}에 초기 상태가 {len(s)}개뿐"
        return s[:n]
    np.random.seed(0)
    states = []
    for _ in range(max(n, 100)):   # 항상 최소 100개를 만들어 두고 앞에서부터 사용
        env.reset()
        states.append(env.get_state()["states"])
    np.savez(path, states=np.array(states))
    print("초기 상태", len(states), "개 생성 ->", path)
    return np.array(states)[:n]


def rollout(policy, env, state, ep_seed, delay, record=False):
    np.random.seed(ep_seed)
    torch.manual_seed(ep_seed)
    env.reset()
    obs = env.reset_to({"states": state})
    policy.start_episode()

    buf = INIT_ACTION.copy()
    trace = {k: [] for k in ["eef", "can", "act_policy", "act_applied", "grasp", "frames"]}
    first_grasp, ever, close_cmds, prev_close = -1, False, 0, False
    success, t = False, 0
    for t in range(HORIZON):
        a = policy(ob=obs)
        applied = buf if delay else a
        if delay:
            buf = a.copy()

        close = a[6] > 0
        close_cmds += int(close and not prev_close)
        prev_close = close

        obs, _, _, _ = env.step(applied)
        g = grasping(env)
        if g and first_grasp < 0:
            first_grasp = t
        ever |= g
        if record:
            trace["eef"].append(obs["robot0_eef_pos"].copy())
            trace["can"].append(can_pos(env))
            trace["act_policy"].append(a.copy())
            trace["act_applied"].append(np.array(applied).copy())
            trace["grasp"].append(g)
            trace["frames"].append(env.render(mode="rgb_array", height=256, width=256, camera_name="agentview"))
        if env.is_success()["task"]:
            success = True
            break

    holding = grasping(env)
    if success:
        outcome = "success"
    elif not ever:
        outcome = "no_grasp"
    elif holding:
        outcome = "timeout_holding"
    else:
        outcome = "dropped"
    info = dict(success=success, steps=t + 1, first_grasp=first_grasp,
                close_cmds=close_cmds, outcome=outcome)
    return info, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--delay", type=int, default=0, choices=[0, 1])
    ap.add_argument("--record", type=int, nargs="*", default=[], help="궤적/영상을 저장할 에피소드 번호")
    ap.add_argument("--seed_base", type=int, default=1000, help="에피소드 i의 정책 샘플링 시드 = seed_base + i")
    args = ap.parse_args()

    torch.set_num_threads(2)
    policy, ckpt = FileUtils.policy_from_checkpoint(ckpt_path=args.ckpt, device=torch.device("cpu"), verbose=False)
    env = EnvUtils.create_env_from_metadata(ckpt["env_metadata"], render=False,
                                            render_offscreen=bool(args.record), use_image_obs=False)
    states = get_init_states(env, args.n, f"{ROOT}/results/init_states.npz")

    results = []
    os.makedirs(f"{ROOT}/results/traces", exist_ok=True)
    for i, s in enumerate(states):
        rec = i in args.record
        info, trace = rollout(policy, env, s, ep_seed=args.seed_base + i, delay=args.delay, record=rec)
        info["episode"] = i
        results.append(info)
        if rec:
            frames = trace.pop("frames")
            np.savez(f"{ROOT}/results/traces/{args.name}_ep{i}.npz",
                     **{k: np.array(v) for k, v in trace.items()})
            import imageio
            imageio.mimsave(f"{ROOT}/results/videos/{args.name}_ep{i}.mp4", frames, fps=20)
        print(f"[{args.name}] ep {i:3d} {info['outcome']:16s} steps={info['steps']:3d} "
              f"first_grasp={info['first_grasp']:3d} close_cmds={info['close_cmds']}", flush=True)

    n_succ = sum(r["success"] for r in results)
    outcomes = {k: sum(r["outcome"] == k for r in results)
                for k in ["success", "no_grasp", "dropped", "timeout_holding"]}
    summary = dict(name=args.name, ckpt=os.path.relpath(args.ckpt, ROOT), delay=args.delay,
                   init_action=INIT_ACTION.tolist() if args.delay else None,
                   horizon=HORIZON, seed_base=args.seed_base, n=len(results), success=n_succ, outcomes=outcomes,
                   episodes=results)
    with open(f"{ROOT}/results/eval_{args.name}.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"== {args.name}: success {n_succ}/{len(results)}  {outcomes}")


if __name__ == "__main__":
    main()
