"""有限回合仓库调度。比较规则、离线模仿、表格 Q 与带可行性规则的 Q。
所有评估共用同一批任务流。训练用合成示范，无文件、网络与额外服务。
"""
import numpy as np

H, CAP, GAMMA = 8, 4, .97
FAST, SAVE, CHARGE = range(3)


def rule(state):
    # 一个按优先次序执行的选择节点。每次只发出一个原子动作。
    remaining, energy, busy = state
    if energy == 0:
        return CHARGE
    if busy and energy >= 2:
        return FAST
    return SAVE


def feasible(state):
    return ([FAST] if state[1] >= 2 else []) + ([SAVE] if state[1] else []) + [CHARGE]


def step(state, action, new_job):
    t, e, busy = state
    assert t > 0
    bad = action not in feasible(state)
    if bad:       # 游戏内违规动作会浪费这一拍
        delta, reward = 0, -3.
    elif action == CHARGE:
        delta, reward = CAP-e, -.4
    elif action == FAST:
        delta, reward = -2, 5. if busy else 1.2
    else:
        delta, reward = -1, 1.
    return (t-1, e+delta, int(new_job)), reward, int(bad)


def stream(rng, p):
    return (rng.random(H+1) < p).astype(int)


def play(jobs, actor):
    state = (H, CAP, int(jobs[0]))
    total = invalid = 0
    for i in range(H):
        action = actor(state)
        state, r, bad = step(state, action, jobs[i+1])
        total += GAMMA**i * r
        invalid += bad
    return total, invalid


def fit(demo_seed=17, train_seed=229, rounds=1200):
    labels = np.zeros((H+1, CAP+1, 2, 3), dtype=int)
    rng = np.random.default_rng(demo_seed)
    # 计数最大者是经验分类分布的众数；未见状态按约定只选慢速。
    def demonstrate(s):
        a = rule(s)
        labels[s][a] += 1
        return a
    for _ in range(24):
        play(stream(rng, .35), demonstrate)

    def bc(s):
        return int(labels[s].argmax()) if labels[s].sum() else SAVE

    def train(mask):
        q = np.zeros_like(labels, dtype=float)
        visits = np.zeros_like(labels, dtype=int)
        actions = lambda s: feasible(s) if mask else [FAST, SAVE, CHARGE]
        def greedy(s):
            return max(actions(s), key=lambda a: q[s][a])
        # 环境随机流和探索随机流分开。两个模式使用相同的外部任务。
        env = np.random.default_rng(train_seed)
        rng = np.random.default_rng(2*train_seed)
        for k in range(rounds):
            jobs = stream(env, .35)
            s = (H, CAP, int(jobs[0]))
            for i in range(H):
                a = int(rng.choice(actions(s))) if rng.random() < .25 else greedy(s)
                ns, r, _ = step(s, a, jobs[i+1])
                target = r + (GAMMA*q[ns][greedy(ns)] if ns[0] else 0.)
                visits[s][a] += 1
                q[s][a] += (target-q[s][a]) / visits[s][a]**.65
                s = ns
        return greedy
    return [rule, bc, train(False), train(True)]


def evaluate():
    assert step((1, 0, 1), FAST, 0)[1:] == (-3., 1)
    assert step((1, 0, 1), CHARGE, 0)[0][1] == 4
    actors = fit()
    results = []
    for p in [.35, .8]:
        rng = np.random.default_rng(902)
        streams = [stream(rng, p) for _ in range(500)]
        print("busy probability =", p)
        print("method     discounted return       invalid per episode")
        scores = np.array([[play(x, f) for x in streams] for f in actors])
        for name, (reward, bad) in zip(["rule", "BC", "Q", "masked-Q"], scores.mean(axis=1)):
            print(f"{name:10s} {reward:12.5f} {bad:20.5f}")
        diff = scores[3, :, 0] - scores[2, :, 0]
        print("masked minus plain, paired mean and SE:",
              round(diff.mean(), 5), round(diff.std(ddof=1)/np.sqrt(len(diff)), 5))
        assert scores[3, :, 1].sum() == 0
        results.append(scores.mean(axis=1))
    return np.array(results)


if __name__ == "__main__":
    evaluate()
