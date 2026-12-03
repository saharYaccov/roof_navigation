"""One real environment action followed by zero or more Dyna planning backups."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from model_catalog import RL_NAMES, PLANNERS
from dataclasses import dataclass
from random import Random

from mcts import search
from building import ACTIONS, DEFAULT, Rules, State, Transition

ALPHA, GAMMA, KAPPA = .20, .97, .002
PLANNING_STEPS = 10
REPLAY_CAPACITY = 2048


def epsilon(ticks):
    return .30 - .25 * min(ticks / 30000, 1)


@dataclass(frozen=True)
class PlannedBackup:
    state: State
    action: int
    next_state: State
    model_reward: float
    age: int
    bonus: float
    target: float


@dataclass(frozen=True)
class Update:
    tick: int
    state: State
    action: int
    hop: Transition
    exploring: bool
    eps: float
    next_eps: float
    before: tuple[float, ...]
    after: tuple[float, ...]
    prob_before: dict[int, float]
    prob_after: dict[int, float]
    target: float
    direct: float
    visits: int
    planned: PlannedBackup | None


class TabularLearner:
    def __init__(self, method, seed=7, building=DEFAULT, rules=Rules(), initial_q=0.):
        self.building = building
        self.rules = rules
        self.environment = Random(seed+30000)
        self.initial_q=initial_q
        if method not in RL_NAMES:
            raise ValueError(f"Unknown RL method {method}")
        self.method = method
        self.seed = seed
        self.actor = Random(seed)
        self.planner = Random(seed + 10000)
        self.q = defaultdict(lambda: [initial_q] * len(ACTIONS))
        self.model = {}
        self.modeled_states = []
        self.modeled_actions = {}
        self.last_real = {}
        self.visits = Counter()
        self.ticks = 0
        self.trace = None
        self.pending = None
        self.mc_episode = []
        self.tables = [defaultdict(lambda: [initial_q] * len(ACTIONS)) for _ in range(2)]
        self.memory = []
        self.memory_pos = 0

    def greedy(self, s):
        options = self.building.actions(s)
        maximum = max(self.q[s][a] for a in options)
        return [a for a in options if self.q[s][a] == maximum]

    def root_search(self, state):
        row = self.q.get(state)
        prior = self.greedy(state)[0] if row and any(v != self.initial_q for v in row) else None
        return search(self.building, state, self.rules, self.seed, prior)

    def policy(self, s, eps):
        options = self.building.actions(s)
        greedy = [self.root_search(s).action] if self.method == "MCTS" else self.greedy(s)
        return {a: eps/len(options) + ((1-eps)/len(greedy) if a in greedy else 0.)
                for a in options}

    def backup(self, s, a, nxt, reward, done):
        target = reward
        if not done:
            target += GAMMA * max(self.q[nxt][b] for b in self.building.actions(nxt))
        self.q[s][a] += ALPHA * (target - self.q[s][a])
        return target

    def update_model(self, s, a, hop):
        if s not in self.model:
            self.modeled_states.append(s)
            self.modeled_actions[s], self.model[s] = [], {}
            if self.method == "Plus":
                idle = self.building.idle_model_state(s,hop.next_state)
                for b in self.building.actions(s):
                    self.modeled_actions[s].append(b)
                    self.model[s][b] = (idle, 0., False)
                    self.last_real[s,b] = self.ticks
        if a not in self.model[s]:
            self.modeled_actions[s].append(a)
        self.model[s][a] = (hop.next_state, hop.reward, hop.done)
        self.last_real[s,a] = self.ticks

    def plan(self, capture):
        last = None
        for i in range(PLANNING_STEPS):
            s = self.planner.choice(self.modeled_states)
            a = self.planner.choice(self.modeled_actions[s])
            nxt, reward, done = self.model[s][a]
            age = self.ticks - self.last_real[s,a]
            bonus = KAPPA*math.sqrt(age) if self.method == "Plus" else 0.
            before = self.q[s][a]
            target = self.backup(s,a,nxt,reward+bonus,done)
            if self.trace is not None:
                self.trace.record("PLAN",self.ticks,s,a,nxt,reward,age,bonus,target,before,self.q[s][a],done)
            if capture and i == PLANNING_STEPS-1:
                last = PlannedBackup(s,a,nxt,reward,age,bonus,target)
        return last

    def choose(self, state, eps, guide=False):
        if guide:
            return self.building.teacher(state), False
        explore = self.actor.random() < eps
        if self.method == "MCTS" and not explore:
            return self.root_search(state).action, False
        options = self.building.actions(state) if explore else self.greedy(state)
        return self.actor.choice(options), explore

    def finish_episode(self):
        self.pending = None
        total = 0.
        for state, action, hop in reversed(self.mc_episode):
            total = hop.reward + GAMMA * total
            before = self.q[state][action]
            self.q[state][action] += ALPHA * (total - before)
            if self.trace:
                self.trace.record("MC_RETURN", self.ticks, state, action, hop.next_state, hop.reward,
                                  0, 0., total, before, self.q[state][action], hop.done)
        self.mc_episode.clear()

    def experience_replay(self, state, action, hop, capture):
        sample = (state, action, hop.next_state, hop.reward, hop.done)
        if len(self.memory) < REPLAY_CAPACITY:
            self.memory.append(sample)
        else:
            self.memory[self.memory_pos] = sample
        self.memory_pos = (self.memory_pos + 1) % REPLAY_CAPACITY
        for _ in range(PLANNING_STEPS):
            s, a, nxt, reward, done = self.planner.choice(self.memory)
            before = self.q[s][a]
            target = self.backup(s, a, nxt, reward, done)
            if self.trace:
                self.trace.record("REPLAY", self.ticks, s, a, nxt, reward, 0, 0., target, before, self.q[s][a], done)
        return PlannedBackup(s, a, nxt, reward, 0, 0., target) if capture else None

    def direct_update(self, state, action, hop, guide):
        nxt = hop.next_state
        if self.method in ("MC", "MCTS"):
            self.mc_episode.append((state, action, hop))
            return self.q[state][action]
        if self.method not in ("Double", "Sarsa", "Expected"):
            return self.backup(state, action, nxt, hop.reward, hop.done)
        target = hop.reward
        if self.method == "Double":
            index = self.planner.randrange(2)
            selected, other = self.tables[index], self.tables[1-index]
            if not hop.done:
                options = self.building.actions(nxt)
                best = max(options, key=selected[nxt].__getitem__)
                target += GAMMA * other[nxt][best]
            old = selected[state][action]
            selected[state][action] += ALPHA * (target-old)
            self.q[state][action] = (selected[state][action]+other[state][action])/2
            if self.trace:
                self.trace.record(f"TABLE_{index}", self.ticks, state, action, nxt, hop.reward,
                                  0, 0., target, old, selected[state][action], hop.done)
            return target
        if not hop.done:
            if self.method == "Sarsa":
                self.pending = self.choose(nxt, epsilon(self.ticks), guide)
                target += GAMMA * self.q[nxt][self.pending[0]]
            else:
                probs = self.policy(nxt, epsilon(self.ticks))
                target += GAMMA * sum(p*self.q[nxt][b] for b,p in probs.items())
        self.q[state][action] += ALPHA * (target-self.q[state][action])
        return target

    def interact(self, state, capture=True, guide=False, last_step=False):
        eps = epsilon(self.ticks)
        tracing = self.trace is not None
        if self.method == "MCTS" and tracing:
            searched = self.root_search(state)
        if capture or tracing:
            before = tuple(self.q[state])
            prob_before = self.policy(state, eps)
        a, exploring = self.pending if self.pending is not None else self.choose(state, eps, guide)
        self.pending = None
        hop = self.building.step(state, a, self.rules, self.environment)
        self.ticks += 1
        self.visits[state,a] += 1
        q_old = self.q[state][a]
        target = self.direct_update(state, a, hop, guide)
        direct = self.q[state][a]
        if tracing:
            self.trace.record("REAL",self.ticks,state,a,hop.next_state,hop.reward,hop.blocked,0.,target,q_old,direct,hop.done)
        last = None
        if self.method in ("Dyna","Plus"):
            self.update_model(state,a,hop)
            last = self.plan(capture)
        elif self.method == "ReplayQ":
            last = self.experience_replay(state, a, hop, capture)
        if hop.done or last_step:
            self.finish_episode()
        if not capture and not tracing:
            return a, hop, None
        next_eps = epsilon(self.ticks)
        update = Update(self.ticks,state,a,hop,exploring,eps,next_eps,before,tuple(self.q[state]),
                        prob_before,self.policy(state,next_eps),target,direct,self.visits[state,a],last)
        if tracing:
            if self.method == "MCTS":
                self.trace.event("UCT_ROOT", tick=self.ticks, visits=searched.visits,
                                 mean_search_returns=searched.means, recommended=searched.action)
            self.trace.decision(update, guide, self.pending)
        return a, hop, update if capture else None
