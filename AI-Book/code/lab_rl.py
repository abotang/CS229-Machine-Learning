"""AI 教材配套实验 · 强化学习与具身控制。

运行 python lab_rl.py 或 python lab_rl.py 5。只依赖 NumPy，数据均由脚本生成。
改变设置做实验时，别忘了修改相应的基准断言。所有控制参数仅用于这里的仿真。
"""
import argparse
from itertools import product
import numpy as np


DISCOUNT = 0.9


def planning():
    """A 行与 B 行共用同一份旧表，做同步价值迭代。"""
    print("\n[1] Value iteration: k, V(A), V(B)")
    v = np.zeros(2)
    g = DISCOUNT
    for k in range(1, 101):
        old = v.copy()
        v[0] = max(2, -1 + g * old[1])
        v[1] = max(1, 4 + 0.2 * g * old[1])
        if k <= 3:
            print(k, *v.round(6))
        if max(abs(v - old)) < 1e-12:
            break
    exact_b = 4 / (1 - 0.2 * g)
    exact = np.array([-1 + g * exact_b, exact_b])
    np.testing.assert_allclose(v, exact, rtol=0, atol=1e-10)
    print("fixed point", v.round(6))
    print("action values by state, rows A and B")
    reference = np.array([[2, exact[0]], [1, exact[1]]])
    print(reference.round(6))
    return reference


def transition(s, a, environment):
    """返回 (reward, next_state)。None 表示真正终止。"""
    if s == 0:
        return (2, None) if a == 0 else (-1, 1)
    if a == 0:
        return 1, None
    return (5, None) if environment.random() < 0.8 else (0, 1)


def train(seed, eps, episodes=6000):
    # 拆开动作随机数和环境随机数，避免多抽一次动作改变整个环境随机序列。
    policy, env = [np.random.default_rng(s)
                   for s in np.random.SeedSequence(seed).spawn(2)]
    q, visits = np.zeros((2, 2)), np.zeros((2, 2), dtype=int)
    for _ in range(episodes):
        s = 0
        while s is not None:
            # argmax 遇到并列最大值返回第一列，故 eps=0 时存在探索陷阱。
            a = policy.integers(2) if policy.random() < eps else q[s].argmax()
            r, nxt = transition(s, a, env)
            y = r if nxt is None else r + DISCOUNT * q[nxt].max()
            visits[s, a] += 1
            eta = visits[s, a] ** (-0.7)
            q[s, a] += eta * (y - q[s, a])
            s = nxt
    return q, visits


def explore():
    print("\n[2] Q-learning: q and visit count")
    for eps in (0.0, 0.2):
        q, n = train(42, eps)
        print("epsilon =", eps, "\n", q.round(5), "\n", n)
        if eps == 0:
            assert n[0, 1] == 0 and q[0].max() == 2
        else:
            assert np.all(n > 0) and np.all(q.argmax(axis=1) == 1)
            np.testing.assert_allclose(q[:, 1], [3.390244, 4.878049], atol=0.1)


def targets():
    print("\n[3] DQN and Double DQN")
    pairs = np.array(list(product((3., 5.), repeat=2)))
    print("mean by action", pairs.mean(axis=0))
    print("mean max", pairs.max(axis=1).mean())
    assert pairs.max(axis=1).mean() == 4.5
    online = np.array([[4., 6.], [1., 0.]])
    target = np.array([[5., 3.], [7., 9.]])
    # 第二条转移真正终止，任何下一状态估计都不能改变目标。
    r, done = np.array([0., 5.]), np.array([False, True])
    best = online.argmax(axis=1)
    dqn = r + DISCOUNT * (~done) * target.max(axis=1)
    ddqn = r + DISCOUNT * (~done) * target[np.arange(len(r)), best]
    print("DQN", dqn, "Double DQN", ddqn)
    np.testing.assert_allclose(dqn, [4.5, 5.0])
    np.testing.assert_allclose(ddqn, [2.7, 5.0])


def policy():
    print("\n[4] REINFORCE, GAE, PPO, GRPO")
    for baseline in (0., 3.):
        score = np.array([0.5, -0.5])
        gradient = (np.array([5., 1.]) - baseline) * score
        print("baseline", baseline, "mean", gradient.mean(), "var", gradient.var())
        assert gradient.mean() == 1
    # 只有一个回合，末端价值为零。多个回合要另加边界掩码。
    v, r = np.array([2., 3., 3., 0.]), np.array([-1., 0., 5.])
    delta = r + DISCOUNT * v[1:] - v[:-1]
    for lam, expected in ((0., -0.3), (0.8, 0.5208), (1., 1.05)):
        adv = np.zeros_like(delta)
        tail = 0.
        for t in range(len(delta) - 1, -1, -1):
            tail = delta[t] + DISCOUNT * lam * tail
            adv[t] = tail
        print("lambda", lam, "advantages", adv.round(4))
        np.testing.assert_allclose(adv[0], expected)
    ratio = np.array([1.5, 0.5, 0.5, 1.5])
    adv = np.array([2., 2., -2., -2.])
    surrogate = np.minimum(ratio * adv, np.clip(ratio, 0.8, 1.2) * adv)
    print("PPO surrogate", surrogate, "loss", round(-surrogate.mean(), 5))
    np.testing.assert_allclose(-surrogate.mean(), 0.3)
    for rewards in ([0., 0., 1., 1.], [1., 1., 1., 1.]):
        rr = np.array(rewards)
        advantages = (rr - rr.mean()) / (rr.std(ddof=0) + 1e-8)
        print("group", rr, "advantages", advantages.round(4))
        np.testing.assert_allclose(advantages.sum(), 0., atol=1e-7)


def simulate(kp, kd, delay, x0, disturbances, dt=0.05):
    """一维虚拟滑台。按行并行运行多组初值，共享给定扰动，返回每条轨迹的代价。"""
    x, v = x0.copy(), np.zeros_like(x0)
    cost = np.zeros_like(x0)
    history = []
    for k, noise in enumerate(disturbances):
        history.append((x, v))
        measured_x, measured_v = history[max(k - delay, 0)]
        u = np.clip(-kp * measured_x - kd * measured_v, -10, 10)
        cost += dt * (x**2 + 0.002 * u**2)
        x, v = x + dt * v, v + dt * (u - 0.3 * v + noise)
    return cost


def control():
    print("\n[5] Delayed feedback on a simulated linear stage, 64 paired trials")
    rng = np.random.default_rng(7)
    x0 = rng.uniform(0.5, 1.5, 64)
    disturbances = rng.normal(0, 0.2, (100, 64))
    for d in (0, 4, 8):
        fast = simulate(16, 4, d, x0, disturbances)
        slow = simulate(4, 3, d, x0, disturbances)
        diff = fast - slow
        # 以配对初值为单位抽样，保持两种方法接受相同扰动。
        ids = rng.integers(0, len(x0), size=(5000, len(x0)))
        low, high = np.quantile(diff[ids].mean(axis=1), [0.025, 0.975])
        print(f"delay {d}: fast={fast.mean():.5f}, slow={slow.mean():.5f}, "
              f"diff={diff.mean():.5f}, CI=({low:.5f}, {high:.5f})")
        assert np.isfinite(diff).all() and low <= diff.mean() <= high
        assert (high < 0) if d == 0 else (low > 0)


if __name__ == "__main__":
    labs = [planning, explore, targets, policy, control]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=int, choices=range(1, 6), nargs="?")
    arg = parser.parse_args()
    for i, run in enumerate(labs, 1):
        if arg.lab in (None, i):
            run()
    print("Checks passed.")
