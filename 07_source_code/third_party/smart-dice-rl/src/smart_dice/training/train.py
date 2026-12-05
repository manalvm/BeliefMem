"""Training loop shared by static and dynamic experiments.

Conditions (never mixed in results):
* ``static``           -- one fixed board for the whole run.
* ``continual``        -- dynamic, episode-boundary layout changes; the SAME Q-table (and epsilon
                          schedule) is carried across changes: ordinary RL adaptation, not ICRL.
* ``reset_on_change``  -- dynamic baseline: Q-table and epsilon are explicitly re-initialised at each
                          change (uses oracle knowledge of the change point).
* ``fixed_policy``     -- dynamic no-adaptation baseline: learns on layout A only, then acts greedily
                          with frozen Q-values (no updates) on later layouts.
* ``continual_step``   -- OPTIONAL within-lifetime test: layouts change at configured global step
                          indices (StepBoundarySchedule), Q-table carried over. Disabled by default.

The agent only ever receives the current square. Layout ids are taken from the environment
for logging purposes only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..agents import make_agent
from ..agents.base import AgentConfig, TabularAgent
from ..board import BoardSpec
from ..environment import EpisodeBoundarySchedule, SmartDiceEnv, StepBoundarySchedule
from ..logs import ExperienceLogger
from ..planning import bfs_shortest_path, value_iteration
from ..rewards import RewardConfig
from ..rules import GameRules
from .evaluate import evaluate_policy

CONDITIONS = ("static", "continual", "reset_on_change", "fixed_policy", "continual_step")


@dataclass
class RunSpec:
    run_id: str
    algorithm: str
    seed: int
    condition: str
    layouts: list[BoardSpec]
    segment_lengths: list[int]  # episodes per layout (static: single entry = n_episodes)
    agent_config: AgentConfig = field(default_factory=AgentConfig)
    rules: GameRules = field(default_factory=GameRules)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    eval_interval: int = 25
    n_eval_episodes: int = 10
    log_transitions: bool = True
    change_steps: list[int] | None = None  # only for condition 'continual_step'

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        if self.condition == "static" and len(self.layouts) != 1:
            raise ValueError("static runs use exactly one layout")
        if self.condition == "continual_step":
            if not self.change_steps or len(self.segment_lengths) != 1:
                raise ValueError("continual_step needs change_steps and a single total episode count")
        elif len(self.segment_lengths) != len(self.layouts):
            raise ValueError("need one segment length per layout")

    @property
    def mode(self) -> str:
        return "static" if self.condition == "static" else "dynamic"

    @property
    def total_episodes(self) -> int:
        return int(sum(self.segment_lengths))


@dataclass
class RunResult:
    spec: RunSpec
    agent: TabularAgent
    logger: ExperienceLogger
    references: pd.DataFrame  # BFS/VI reference per layout
    q_snapshots: dict[str, np.ndarray]  # e.g. Q at the end of each layout segment

    @property
    def episodes(self) -> pd.DataFrame:
        return self.logger.episodes_df()

    @property
    def evaluations(self) -> pd.DataFrame:
        return self.logger.evaluations_df()


def compute_references(layouts: list[BoardSpec], rules: GameRules, rewards: RewardConfig,
                       gamma: float) -> pd.DataFrame:
    """Planning references (recomputed for every layout). Used for evaluation only."""
    rows = []
    for b in layouts:
        bfs = bfs_shortest_path(b, rules, rewards)
        vi = value_iteration(b, rules, rewards, gamma=gamma)
        rows.append({"layout_version": b.layout_version, "board_id": b.board_id, "board_size": b.board_size,
                     "bfs_reachable": bfs.reachable, "bfs_min_moves": bfs.min_moves,
                     "bfs_path": " ".join(map(str, bfs.path)), "bfs_actions": " ".join(map(str, bfs.actions)),
                     "vi_gamma": gamma, "vi_iterations": vi.iterations, "vi_reaches_goal": vi.greedy_reaches_goal,
                     "vi_greedy_moves": vi.greedy_rollout_moves, "vi_greedy_reward": vi.greedy_rollout_reward,
                     "vi_greedy_discounted": vi.greedy_rollout_discounted, "vi_v_start": float(vi.v[0]),
                     "vi_path": " ".join(map(str, vi.greedy_rollout_states))})
    return pd.DataFrame(rows)


def run_training(spec: RunSpec) -> RunResult:
    n = spec.layouts[0].board_size
    gamma = spec.agent_config.gamma
    if spec.condition == "static":
        env = SmartDiceEnv(spec.layouts[0], rules=spec.rules, rewards=spec.rewards)
    elif spec.condition == "continual_step":
        env = SmartDiceEnv(mode="dynamic", schedule=StepBoundarySchedule(spec.layouts, spec.change_steps),
                           rules=spec.rules, rewards=spec.rewards)
    else:
        env = SmartDiceEnv(mode="dynamic", schedule=EpisodeBoundarySchedule(spec.layouts, spec.segment_lengths),
                           rules=spec.rules, rewards=spec.rewards)
    agent = make_agent(spec.algorithm, n, spec.agent_config, seed=spec.seed)
    eval_rng = np.random.default_rng(np.random.SeedSequence([spec.seed, 7919]))  # tie-breaking only
    frozen_rng = np.random.default_rng(np.random.SeedSequence([spec.seed, 104729]))
    refs = compute_references(spec.layouts, spec.rules, spec.rewards, gamma)
    ref_by_lv = {int(r.layout_version): r for r in refs.itertuples()}
    log = ExperienceLogger(spec.log_transitions)
    base = {"run_id": spec.run_id, "mode": spec.mode, "condition": spec.condition, "algorithm": spec.algorithm,
            "seed": spec.seed}
    q_snapshots: dict[str, np.ndarray] = {}
    updates_enabled = agent.learns
    last_change_episode = 0

    def evaluate(layout_idx: int, episodes_done: int, phase: str) -> None:
        board = spec.layouts[layout_idx]
        summ = evaluate_policy(agent, board, spec.rules, spec.rewards, spec.n_eval_episodes, eval_rng, gamma)
        ref = ref_by_lv[board.layout_version]
        log.evaluation({**base, "board_id": board.board_id, "layout_version": board.layout_version, "board_size": n,
                        "checkpoint_episode": episodes_done,
                        "episodes_since_change": episodes_done - last_change_episode, "phase": phase,
                        **summ.as_row(), "bfs_min_moves": ref.bfs_min_moves, "vi_greedy_reward": ref.vi_greedy_reward,
                        "vi_greedy_moves": ref.vi_greedy_moves,
                        "moves_gap_vs_bfs": summ.mean_moves_success - ref.bfs_min_moves,
                        "reward_gap_vs_vi": summ.mean_reward - ref.vi_greedy_reward})

    evaluate(0, 0, "initial")
    total = spec.total_episodes
    for ep in range(total):
        obs, info = env.reset()
        lv = info["layout_version"]
        if ep > 0 and env.layout_change_events and env.layout_change_events[-1].episode_index == ep \
                and env.layout_change_events[-1].boundary_type == "episode":
            ev = env.layout_change_events[-1]
            log.layout_change({**base, **ev.to_dict()})
            q_snapshots[f"end_layout{ev.from_layout_version}"] = agent.q.copy()
            last_change_episode = ep
            if spec.condition == "reset_on_change":
                agent.reset_learning()  # explicit baseline: fresh Q-table + epsilon
            elif spec.condition == "fixed_policy":
                updates_enabled = False  # frozen Q-values from here on
            evaluate(lv, ep, "post_change")  # BEFORE any interaction with the new layout
        n_changes_before = len(env.layout_change_events)

        # ---------------------------------------------------------- one training episode
        s = obs
        eps_used = agent.epsilon if updates_enabled else 0.0
        a = agent.start_episode(s) if updates_enabled else agent.greedy(s, frozen_rng)
        total_r, disc, steps = 0.0, 0.0, 0
        counts = {"ladder": 0, "snake": 0, "overshoot": 0}
        while True:
            s2, r, term, trunc, info = env.step(a)
            if info["event_type"] in counts:
                counts[info["event_type"]] += 1
            log.transition((spec.run_id, info["board_id"], info["layout_version"], spec.mode, spec.condition,
                            spec.algorithm, spec.seed, ep, steps, info["global_step"] - 1, s, a,
                            info["target_square"], s2, r, info["event_type"], term, trunc, term, eps_used,
                            updates_enabled))
            total_r += r
            disc += (gamma ** steps) * r
            steps += 1
            if updates_enabled:
                nxt = agent.step(s, a, r, s2, term, trunc)
            else:
                nxt = None if (term or trunc) else agent.greedy(s2, frozen_rng)
            if term or trunc:
                break
            s, a = s2, nxt
        if updates_enabled:
            agent.end_episode()
        # step-boundary changes (optional test) are logged as they happen
        for ev in env.layout_change_events[n_changes_before:]:
            log.layout_change({**base, **ev.to_dict()})
            last_change_episode = ep
        cur_lv = env.layout_version
        log.episode({**base, "board_id": env.board.board_id, "layout_version": cur_lv, "board_size": n,
                     "episode_id": ep, "episodes_since_change": ep - last_change_episode, "steps": steps,
                     "total_reward": total_r, "discounted_return": disc, "success": bool(term),
                     "terminated": bool(term), "truncated": bool(trunc), "epsilon": eps_used,
                     "n_ladders": counts["ladder"], "n_snakes": counts["snake"],
                     "n_overshoots": counts["overshoot"], "updates_enabled": updates_enabled})

        done_eps = ep + 1
        next_change = (spec.condition not in ("static", "continual_step") and done_eps < total
                       and env.schedule.layout_for_episode(done_eps) != cur_lv)
        if next_change:
            evaluate(cur_lv, done_eps, "pre_change")  # performance right before the layout change
        elif done_eps == total:
            evaluate(cur_lv, done_eps, "final")
        elif done_eps % spec.eval_interval == 0:
            evaluate(cur_lv, done_eps, "periodic")
    q_snapshots[f"end_layout{env.layout_version}"] = agent.q.copy()
    return RunResult(spec, agent, log, refs, q_snapshots)
