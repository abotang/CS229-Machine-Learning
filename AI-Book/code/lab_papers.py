"""论文研读小实验。每段验证一个可独立检验的问题，未重训论文里的原模型。

运行 python lab_papers.py 或 python lab_papers.py 1（编号可取 1–4）。
仅第一段的四个数取自论文，其余例子用自造的简化数据与环境。
"""
import argparse
import numpy as np
from itertools import combinations


def interaction():
    """Mnih et al. 2015 Extended Data Table 3, Breakout, learning rate 0.00025.

    https://doi.org/10.1038/nature14236
    行按回放关、开排列，列按独立目标网络关、开排列。
    """
    score = np.array([[3.2, 6.5], [240.7, 316.8]])
    effect = score[:, 1] - score[:, 0]
    contrast = effect[1] - effect[0]
    print("[1] Target effect by replay status:", effect.round(2))
    print("    Difference in differences:", round(contrast, 2))
    np.testing.assert_allclose(contrast, 72.8)


def clip_demo():
    """固定旧策略 p=0.5，两个动作优势分别 +1 与 -1，按完整分布计算期望。"""
    print("[2] Bernoulli policy repeated updates")
    for eps in (0.1, 0.2, 0.3, np.inf):
        logit = 0.
        history = []
        for _ in range(10):
            p = 1 / (1 + np.exp(-logit))
            # 正优势动作的比率为 2p，负优势动作的比率为 2(1-p)。
            # 两者在 p >= (1+eps)/2 时同时进入平台，等号处取零次梯度。
            gradient = 2 * p * (1 - p) if 2 * p < 1 + eps else 0.
            logit += 0.5 * gradient
            history.append(1 / (1 + np.exp(-logit)))
        print(f"    eps={eps}: p={history[-1]:.5f}, trace={np.round(history, 3)}")
        if np.isfinite(eps):
            assert history[-1] >= 0.5 * (1 + eps)
        else:
            assert history[-1] > 0.8


def opponent_pool():
    """行是自己的动作，列是对手的动作，顺序为石头、布、剪刀。平局记 0.5。"""
    score = np.array([[.5, 0, 1], [1, .5, 0], [0, 1, .5]])
    current = np.array([1., 0., 0.])
    print("[3] Best response to the latest pure strategy")
    for _ in range(3):
        best = np.eye(3)[(score @ current).argmax()]
        print("    response:", best, "vs last:", best @ score @ current,
              "worst:", (best @ score).min())
        current = best
    np.testing.assert_allclose(current, [1, 0, 0])
    uniform = np.full(3, 1 / 3)
    print("    uniform vs each pure opponent:", uniform @ score)
    np.testing.assert_allclose(uniform @ score, 0.5)


def split_test():
    """随机拆分偏好对，统计验证集中有多少对的两个候选都曾在训练中出现。"""
    pairs = np.array(list(combinations(range(4), 2)))
    seen_both = []
    for train in combinations(range(6), 4):
        keep = np.zeros(6, dtype=bool)
        keep[list(train)] = True
        seen = np.unique(pairs[keep])
        seen_both.extend(np.isin(pairs[~keep], seen).all(axis=1))
    print("[4] Pair split, both candidates reused:",
          f"{sum(seen_both)}/{len(seen_both)}")
    assert all(seen_both)
    # 每条回答的唯一标识包括所属提示，假设不同提示不共享回复记录。
    train = {(0, idx) for idx in range(4)}
    test = {(1, idx) for idx in range(4)}
    assert not train.intersection(test)
    print("    Prompt split, record overlap:", len(train.intersection(test)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=int, choices=range(1, 5), nargs="?")
    arg = parser.parse_args()
    for i, f in enumerate((interaction, clip_demo, opponent_pool, split_test), 1):
        if arg.lab in (None, i):
            f()
    print("Checks passed.")
