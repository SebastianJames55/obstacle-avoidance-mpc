# runs 100-seed NMPC evaluation & plots
import os
import time
import pickle
import matplotlib.pyplot as plt
from multiprocessing import Pool
import numpy as np
import gymnasium as gym
import bluesky as bs
import bluesky_gym

from safe_rl.rl.wrapper import SafeEnv
from safe_rl.mpc import AircraftNMPC
from safe_rl.geometry import latlon_to_xy, hdg_to_psi, psi_to_hdg

use_safety_filter = False   # False: pure NMPC, True: NMPC + CBF safety filter
n_episodes = 10 # 100
first_seed = 1000
local_ram_gb = float(os.environ.get("NMPC_RAM_GB", "16"))
max_workers_by_ram = 4 if local_ram_gb <= 16 else 8
n_workers = min(max_workers_by_ram, os.cpu_count() or 4)


def run_mpc_seeds(seeds, max_decisions=None, log_steps=False):
    bluesky_gym.register_envs()
    env = SafeEnv(gym.make("StaticObstacleEnv-v0"))
    mpc = AircraftNMPC(env.p, N=15, dt_mpc=8.0, max_edges=8)
    episodes = []

    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        mpc.reset()
        ep_start_fallbacks = mpc.fallback_count
        sum_progress = sum_barrier = 0.0
        sum_corrections = 0
        solve_times = []
        last_status = ""
        min_goal_dist = float("inf")

        s = env.read_state()
        lat0, lon0 = s["lat"][0], s["lon"][0]
        path = [latlon_to_xy(lat0, lon0, lat0, lon0)]
        done = False

        while not done:
            t0 = time.perf_counter()
            action = mpc.act(env)
            solve_ms = (time.perf_counter() - t0) * 1e3
            solve_times.append(solve_ms)

            last_status = getattr(mpc, "last_status", "")
            last_ok = getattr(mpc, "last_ok", True)
            if log_steps:
                print(
                    f"[probe seed={seed} k={env.k}] ok={last_ok} "
                    f"fallbacks={mpc.fallback_count} ms={solve_ms:.1f} status={last_status!r}"
                )

            if use_safety_filter:
                obs, reward, terminated, truncated, info = env.step(action)
                sum_progress += info["r_progress"]
                sum_barrier += info["r_barrier"]
                sum_corrections += info["corrections"]
                done = terminated or truncated
            else:
                omega = float(env.p.omega_max * action[0])
                reached = False
                entered = False
                for _ in range(env.p.K):
                    st = env.read_state()
                    psi = hdg_to_psi(st["hdg"][0])
                    hdg_cmd = psi_to_hdg(psi + omega * env.p.dt)
                    bs.stack.stack(f"HDG {st['id'][0]} {hdg_cmd:.6f}")
                    bs.sim.step()
                    entered = bool(env.unwrapped._check_intrusion()[1])
                    d = float(env._local()[5])
                    min_goal_dist = min(min_goal_dist, d)
                    reached = d < env.p.d_goal
                    if entered or reached:
                        break
                env.k += 1
                done = reached or entered or (env.k >= env.p.max_decisions)
                info = {"reached": reached, "entered": entered}

            if max_decisions is not None and env.k >= max_decisions:
                break

            s = env.read_state()
            path.append(latlon_to_xy(s["lat"][0], s["lon"][0], lat0, lon0))

        outcome = "reached" if info["reached"] else ("entered" if info["entered"] else "timeout")
        polygons = [
            np.array([latlon_to_xy(lat, lon, lat0, lon0) for lat, lon in poly])
            for poly in s["polygons"]
        ]
        wpt = latlon_to_xy(s["wpt_lat"][0], s["wpt_lon"][0], lat0, lon0)
        ep_fallbacks = mpc.fallback_count - ep_start_fallbacks
        final_dist = float(
            np.linalg.norm(
                np.asarray(path[-1], dtype=np.float64) - np.asarray(wpt, dtype=np.float64)
            )
        )
        print(
            f"[worker seed={seed}] {outcome} decisions={len(path)-1} "
            f"ms={(np.mean(solve_times) if solve_times else 0.0):.1f} "
            f"fallbacks={ep_fallbacks} min_d={min_goal_dist:.2f} end_d={final_dist:.2f}",
            flush=True,
        )
        episodes.append({
            "seed": seed,
            "outcome": outcome,
            "path": np.array(path),
            "polygons": polygons,
            "wpt": wpt,
            "progress": sum_progress,
            "barrier": sum_barrier,
            "corrections": sum_corrections,
            "decisions": len(path) - 1,
            "solve_ms": float(np.mean(solve_times)) if solve_times else 0.0,
            "fallbacks": ep_fallbacks,
            "cum_fallbacks": mpc.fallback_count,
            "min_goal_dist": min_goal_dist,
            "final_goal_dist": final_dist,
            "last_status": last_status,
            "last_error": getattr(mpc, "last_error", ""),
        })
    return episodes


def plot_episodes_no_tex(eps, prefix, max_plots=6):
    for ep in eps[:max_plots]:
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
        for poly in ep["polygons"]:
            ax.fill(poly[:, 0], poly[:, 1], color="0.75", linewidth=0)
        path = ep["path"]
        ax.plot(path[:, 0], path[:, 1], color="k", linestyle="-")
        ax.plot(path[0, 0], path[0, 1], "k^", ms=5)
        ax.plot(ep["wpt"][0], ep["wpt"][1], "*", color="tab:red", ms=8)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("East (km)")
        ax.set_ylabel("North (km)")
        fig.tight_layout()
        fig.savefig(f"{prefix}_seed{ep['seed']}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    name = "nmpc_cbf" if use_safety_filter else "nmpc"
    seeds = list(range(first_seed, first_seed + n_episodes))

    # Single-seed preflight probe before spawning workers
    probe_eps = run_mpc_seeds([seeds[0]], max_decisions=3, log_steps=True)
    p0 = probe_eps[0]
    print("Probe summary:", p0["seed"], p0["outcome"], p0.get("last_status", ""), p0.get("last_error", ""))
    if p0["fallbacks"] == p0["decisions"]:
        print("Aborting pool run: NMPC failed every probe step.")
        raise SystemExit(1)

    groups = [seeds[i::n_workers] for i in range(n_workers)]

    with Pool(n_workers) as pool:
        results = pool.map(run_mpc_seeds, groups, chunksize=1)
    episodes = sorted([e for group in results for e in group], key=lambda e: e["seed"])

    os.makedirs("results", exist_ok=True)
    with open(f"results/episodes_{name}.pkl", "wb") as f:
        pickle.dump(episodes, f)

    counts = {"reached": 0, "entered": 0, "timeout": 0}
    for e in episodes:
        counts[e["outcome"]] += 1
    print(name, counts)
    print("Mean solve time:", round(np.mean([e["solve_ms"] for e in episodes]), 2), "ms")

    reached = [ep for ep in episodes if ep["outcome"] == "reached"]
    failed = [ep for ep in episodes if ep["outcome"] != "reached"]
    print("Failed seeds:", [e["seed"] for e in failed])
    plot_episodes_no_tex(reached, f"results/reached_{name}")
    plot_episodes_no_tex(failed, f"results/failed_{name}")
    print("Total IPOPT fallbacks:", sum(e.get("fallbacks", 0) for e in episodes))
    status_counts = {}
    for e in episodes:
        st = e.get("last_status", "") or "ok"
        status_counts[st] = status_counts.get(st, 0) + 1
    print("Last statuses:", status_counts, flush=True)

    for e in episodes:
        if e["outcome"] != "reached" or e.get("fallbacks", 0) > 10:
            print(
                f"  seed={e['seed']} outcome={e['outcome']} decisions={e['decisions']} "
                f"ms={e['solve_ms']:.1f} fallbacks={e.get('fallbacks', 0)} status={e.get('last_status', '')}",
                flush=True,
            )

    if os.path.exists("results/episodes_ppo.pkl"):
        with open("results/episodes_ppo.pkl", "rb") as f:
            ppo_eps = pickle.load(f)
        if len(ppo_eps) == len(episodes) and len(episodes) >= 100:
            by_seed = {e["seed"]: e for e in ppo_eps}
            overlap = [s for s in [e["seed"] for e in failed] if s in by_seed and by_seed[s]["outcome"] != "reached"]
            fig, ax = plt.subplots(figsize=(5, 3.5))
            labels = ["PPO+CBF", f"NMPC ({name})"]
            reached_vals = [sum(e["outcome"] == "reached" for e in ppo_eps), counts["reached"]]
            entered_vals = [sum(e["outcome"] == "entered" for e in ppo_eps), counts["entered"]]
            x = np.arange(2)
            ax.bar(x - 0.18, reached_vals, width=0.35, label="Reached")
            ax.bar(x + 0.18, entered_vals, width=0.35, label="Entered")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylabel("Episodes")
            ax.set_title(f"Overlap failed seeds: {overlap}")
            ax.legend()
            fig.tight_layout()
            fig.savefig("results/comparison_ppo_vs_nmpc.png", dpi=200)
            plt.close(fig)