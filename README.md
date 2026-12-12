# Reinforcement learning with control barrier functions

Code for the paper "Reinforcement Learning with Control Barrier Functions" (Fall School on MPC and RL, 2026).

A PPO agent flies an aircraft to a waypoint through a field of polygonal obstacles in BlueSky-Gym. The agent only proposes a turning rate. A safety filter built from a control barrier function (CBF) then clips that proposal so the aircraft always keeps at least one safe manoeuvre available: a full-rate turn, or a short straight leg followed by one.

## How it works

1. **Obstacle barrier.** `h^O(q)` is a smooth minimum over the signed distances to all polygons, minus the safety margin `r`.
2. **Turning-circle barriers.** `B_L` and `B_R` evaluate `h^O` at the centres of the left and right full-rate turning circles, minus the turning radius `R = v / omega_max`.
3. **Backup manoeuvres.** For each straight-flight duration `T_l`, `B_{L,l}` and `B_{R,l}` check sampled points along the straight leg plus the turning circle at its end.
4. **Combined barrier.** `B` is a smooth maximum over all of these pieces.
5. **Filter.** The constraint `L_f B + L_g B * omega + gamma * B >= 0` is linear in `omega`, so the filtered turning rate is the proposal clipped to an interval. If the interval is empty, the filter starts the manoeuvre with the largest barrier value.
6. **Reward.** Progress towards the waypoint, a small step cost, a goal bonus, and a barrier term that penalises proposals the filter had to correct.

Gradients of `B` come from JAX autodiff, so the Lie derivatives in the paper are not coded by hand.

## Layout

This is the layout the imports expect (`safe_rl` is a package next to the scripts). Adjust if your folders differ.

```
safe_rl/
  params.py                  all hyperparameters (frozen dataclass)
  dynamics.py                f(x) and g(x) of the control-affine model
  geometry.py                lat/lon <-> local km frame, polygon edge arrays
  barrier/
    obstacle.py              signed distance and h^O
    turning_circle.py        B_L, B_R, backup pieces, combined B
  safety_filter/
    closed_form.py           interval clipping and fallback
  rl/
    wrapper.py               SafeEnv, a gymnasium wrapper around StaticObstacleEnv-v0
    reward.py                barrier reward and decision reward
    observation.py           46-number observation
train.py                     PPO training and the training plots
evaluate.py                  evaluation over 100 seeds and the trajectory plots
explore_env.py               scratch script for poking at BlueSky speed commands
results/                     models, logs, pickled episodes, figures
```

## Setup

Python with these packages: numpy, pandas, matplotlib, SciencePlots, jax, gymnasium, stable-baselines3, bluesky-simulator and bluesky-gym. Pin the versions you actually used before publishing the repo.

```
pip install numpy pandas matplotlib SciencePlots jax gymnasium stable-baselines3 bluesky-simulator bluesky-gym
```

The `science` plot style uses LaTeX for text, so you need a LaTeX install. Without one, add `"no-latex"` to the style list in `train.py` and `evaluate.py`.

## Training

The training block in `train.py` is commented out. Uncomment it and run

```
python train.py
```

As written it uses 8 parallel environments, 2048 steps per update (256 per environment), 80,000 decisions in total, seed 0, and the Stable-Baselines3 defaults for everything else (MLP with two 64-unit tanh layers, learning rate 3e-4, GAE 0.95, clip 0.2). The model is saved to `results/ppo_duration_list`, the log to `results/ppo_duration_list_log/progress.csv`, and the two training plots next to the model.

With the block commented out, `train.py` only redraws the plots from the saved log.

## Evaluation

```
python evaluate.py
```

Evaluation runs seeds 1000 to 1099 on 8 worker processes and uses the deterministic (mean) action. Flags at the top of the file:

- `use_pilot`: `False` runs the trained PPO policy, `True` runs a simple proportional goal-seeking pilot, still behind the safety filter.
- `replot_only`: `True` loads `results/episodes_<name>.pkl` and only redraws the figures. Set it to `False` for the first run, since the pickle has to exist.

The script prints, for the reached and timed-out episodes, the mean progress reward, the mean summed barrier reward, the mean number of corrected steps and the mean number of decisions. It also prints outcome counts (reached, entered, timeout) and the failed seeds, and saves one trajectory PNG per episode.

## Parameter names

| Paper | Code | Value |
|---|---|---|
| `v` | `self.v` in `SafeEnv`, read from BlueSky at reset | about 0.1524 km/s |
| `Delta t`, `K`, `k_max` | `dt`, `K`, `max_decisions` | 1 s, 10, 250 |
| `d_goal` | `d_goal` | 5 km |
| `omega_max` | `omega_max` | 0.029 rad/s |
| `r` | `r` | 0.15 km |
| `kappa`, `eta` | `kappa`, `eta` | 6, 5 per km |
| `gamma` (barrier rate) | `beta` | 0.0073 per s |
| `T_1, ..., T_NT` | `T_switch` | see `params.py` |
| `N_s` | `N_s` | 40 |
| `d_scale`, `c_step`, `w`, `sigma`, `r_goal` | same names | 10, 0.01, 0.08, 0.5, 7 |

The discount factor `gamma_RL` is not in `Params`. It is set in `train.py`.

## Things worth knowing

- **Episodes end on obstacle entry.** `SafeEnv.step` terminates when BlueSky-Gym's intrusion check fires, as well as on reaching the waypoint or after `max_decisions`.
- **Starting states are filtered.** `reset` redraws the scenario until the initial barrier `B` is non-negative, because the guarantee only holds from inside the safe set.
- **Observation size.** The observation has 46 numbers: the 43 from BlueSky-Gym's `_get_obs()` followed by `B_L/R`, `B_R/R` and `B/R`.
- **The filter works on a model.** The CBF assumes the kinematic model with constant speed. In the simulator, the filtered turning rate is sent to the A320 as a heading command each second (`HDG`), so BlueSky's own autopilot and turn dynamics sit between the filter and the aircraft.
- **Reported barrier reward.** In `evaluate.py` the "barrier" value is the sum over decisions of `w` times the mean barrier reward of that decision, so it already includes the weight `w`.
- **Local frame.** Positions use a flat-earth approximation around the aircraft's current latitude and longitude, which is fine at the 100 to 170 km scale used here.