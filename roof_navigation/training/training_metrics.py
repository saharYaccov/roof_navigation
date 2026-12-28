"""Independent greedy checks and measured, step-by-step evaluation of frozen policies."""

from collections import deque
from functools import lru_cache
from random import Random
from time import perf_counter_ns, sleep

from agents.model_catalog import NAMES, RL_NAMES
from agents.neural_policy import NeuralPolicy

WALK_INTERVAL = 0.55
MAX_WALK_SPEED = 1000

from agents.navigation import frozen_action, rollout
from environment.building import Frame, GodsCube, destination, roof_distances
from environment.missions import advance_frame, outcome


@lru_cache(maxsize=256)
def reference_steps(world, rules, seed):
    return len(rollout(world, "BFS", {}, rules, seed)) - 1


def convergence_check(agent, seed):
    """A greedy policy must reach the roof within the safe reference length on every test."""
    world, rules = agent.building, agent.rules
    seeds = (seed, seed + 1, seed + 2) if rules.random_clock else (seed,)
    checks = []
    for case in seeds:
        limit = reference_steps(world, rules, case)
        rng = Random(case)
        state = world.initial(rules, rng)
        for steps in range(1, limit + 1):
            options = world.actions(state)
            row = agent.q.get(state)
            if agent.method == "MCTS":
                from agents.mcts import search

                prior = agent.greedy(state)[0] if row and any(v != agent.initial_q for v in row) else None
                action = search(world, state, rules, case, prior).action
            else:
                action = options[0] if row is None else max(options, key=row.__getitem__)
            hop = world.step(state, action, rules, rng)
            state = hop.next_state
            if hop.done:
                break
        checks.append(dict(seed=case, reference=limit, steps=steps, outcome=hop.event))
        if hop.event != "success":
            return False, checks
    return True, checks


def measure_run(world, method, profile, rules, seed, *, transfer, speed_multiplier=None):
    if speed_multiplier is not None and not 1 <= speed_multiplier <= MAX_WALK_SPEED:
        raise ValueError(f"Walking speed must be between 1 and {MAX_WALK_SPEED}")
    if method == "Neural":
        profile = {method: NeuralPolicy.from_record(profile[method])}
    rng, queue = Random(seed), deque()
    state = world.initial(rules, rng)
    frames = [Frame(state)]
    times = [0.0]
    start = perf_counter_ns()
    for _ in range(world.limit):
        action = frozen_action(
            world, method, profile, state, queue, transfer=transfer, rules=rules, seed=seed
        )
        hop = world.step(state, action, rules, rng)
        if speed_multiplier is not None:
            due = (len(frames) * WALK_INTERVAL / speed_multiplier) - (perf_counter_ns() - start) / 1e9
            if due > 0:
                sleep(due)
        times.append((perf_counter_ns() - start) / 1e9)
        state = hop.next_state
        frames.append(advance_frame(action, hop))
        if hop.done:
            break
    remaining = []
    for frame in frames:
        if isinstance(world, GodsCube):
            remaining.append(world.distance(frame.state))
            continue
        holes = frozenset(c for c in world.lava_index if world.visits(c, frame.state.lava) >= 2)
        distances = roof_distances(world, holes)
        distance = distances.get(frame.cell)
        if frame.cell in holes:
            exits = [
                distances[nxt] + 1
                for action in world.candidates(frame.cell)
                if (nxt := destination(frame.cell, action)) in distances
            ]
            distance = min(exits, default=None)
        remaining.append(distance)
    result = dict(
        outcome=outcome(world, frames),
        seconds=times,
        distance=remaining,
        highest_floor=max(f.cell[0] for f in frames),
        final_cell=frames[-1].cell,
        blocked=sum(f.blocked for f in frames),
        waits=sum(f.action == 6 for f in frames),
        falls=sum(f.event in ("trap_fall", "lava_fall", "destroyed") for f in frames),
        steps=len(frames) - 1,
        seed=seed,
        trajectory=[(f.action, tuple(f.state), f.event) for f in frames],
    )
    if isinstance(world, GodsCube):
        result.update(
            lower_steps=state.lower_steps, roof_steps=state.roof_steps, roof_budget=state.roof_budget
        )
    return result


def sequential_comparison(world, rules, seed, policies, *, errors=None, progress=None):
    """One fresh environment per model, in catalogue order, with the same clock RNG."""
    runs, rows = {}, []
    for method, label in NAMES.items():
        if progress:
            progress(label)
        reason = (errors or {}).get(method, "Policy unavailable")
        if method in policies:
            policy, source, transfer = policies[method]
            try:
                run = measure_run(
                    world,
                    method,
                    {method: policy},
                    rules,
                    seed,
                    transfer=transfer,
                    speed_multiplier=MAX_WALK_SPEED,
                )
            except (ValueError, KeyError, IndexError) as exc:
                reason = f"Evaluation could not finish: {exc}"
            else:
                run["policy_source"] = source
                runs[method] = run
        if method not in runs:
            rows.append(
                dict(
                    method=method,
                    label=label,
                    passed=None,
                    outcome="unavailable",
                    error=reason,
                    explanation=f"No completed game was recorded. {reason}",
                    steps=None,
                    seconds=None,
                )
            )
            continue
        rows.append(
            dict(
                method=method,
                label=label,
                passed=run["outcome"] == "success",
                outcome=run["outcome"],
                steps=run["steps"],
                seconds=run["seconds"][-1],
                explanation=explain_run(world, run),
            )
        )
    return dict(
        building=world.name,
        rules=vars(rules),
        seed=seed,
        speed_multiplier=MAX_WALK_SPEED,
        runs=runs,
        results=rows,
    )


def explain_run(world, run):
    """Describe the measured terminal condition and events, without inferring a cause from training."""
    outcome = run["outcome"]
    offset = int(isinstance(world, GodsCube))
    if outcome == "success":
        reason = f"The agent reached the roof goal on floor {world.goal[0]+offset}."
    elif outcome == "step_limit":
        if isinstance(world, GodsCube):
            reason = "The cube step allowance expired before the agent reached the flag."
        else:
            reason = f"The agent used the {world.limit}-step allowance before reaching the roof goal."
    elif outcome == "destroyed":
        reason = "A ground-floor lava tile collapsed under the agent and ended the mission."
    elif outcome == "abandoned":
        reason = "The game was stopped before the agent reached the roof goal."
    else:
        return "No completed game is available for this model with these map settings."
    seconds = run["seconds"]
    if isinstance(seconds, list):
        seconds = seconds[-1]
    parts = [reason, f"Recorded steps: {run['steps']}. Elapsed time: {seconds:.3f} s."]
    if "roof_budget" in run:
        budget = run["roof_budget"]
        parts.append(f"Actions on layers 1 and 2: {run['lower_steps']}.")
        parts.append(
            f"Roof actions: {run['roof_steps']} of {budget}."
            if budget >= 0
            else "The roof budget was never activated."
        )
    if "final_cell" in run:
        floor, row, col = run["final_cell"]
        parts.append(
            f"Highest floor reached: {run['highest_floor']+offset}. Final position: floor {floor+offset}, row"
            f" {row+offset}, column {col+offset}."
            if floor >= 0
            else (
                f"Highest floor reached: {run['highest_floor']}. The final fall occurred at row {row}, column"
                f" {col}."
            )
        )
    if "blocked" in run:
        parts.append(f"Blocked stair attempts: {run['blocked']}. Wait actions: {run['waits']}.")
    if "falls" in run:
        parts.append(f"Recorded falls: {run['falls']}.")
    return " ".join(parts)


def weighted_scores(stats, outcomes=None):
    """Use the historical RL benchmark, gated by the outcome of the displayed test."""
    best = min(
        (steps for m, (_, wins, steps) in stats.items() if m in RL_NAMES and wins and steps), default=None
    )
    scores = {}
    for method in dict.fromkeys([*stats, *(outcomes or {})]):
        n, wins, steps = stats.get(method, (0, 0, None))
        status = outcomes.get(method) if outcomes is not None else None
        if status in ("step_limit", "destroyed", "abandoned"):
            score = 0.0
        elif outcomes is not None and status != "success":
            score = None
        elif method not in RL_NAMES or not n:
            score = None
        else:
            score = 70 * wins / n + 30 * best / steps if wins and steps and best else 0.0
        scores[method] = score
    return scores


def mean_rl_score(scores):
    values = [scores[m] for m in RL_NAMES if scores.get(m) is not None]
    return sum(values) / len(values) if values else None


def score_explanation(method, status, score, stats, population):
    if score == 0 and status in ("step_limit", "destroyed", "abandoned"):
        return "RL score: 0/100 because this run did not reach the roof goal."
    if status != "success":
        return "The RL score is pending until a game finishes."
    if method not in RL_NAMES:
        return (
            "This supervised model passed. The weighted success and efficiency score applies to the"
            " reinforcement-learning models."
        )
    if score is None:
        return f"There are no completed {population} to score."
    n, wins, steps = stats[method]
    if not wins:
        return f"RL score: 0/100. None of the {n} completed {population} reached the goal."
    best = min(s for m, (_, w, s) in stats.items() if m in RL_NAMES and w and s)
    return (
        f"RL score: {score:.1f}/100 = 70 × ({wins}/{n}) + 30 × ({best}/{steps}). "
        f"The first ratio counts successful {population}. The second compares the shortest "
        "successful RL route in those records with this model’s shortest successful route."
    )
