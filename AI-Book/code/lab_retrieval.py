"""手写 IVF、残差乘积量化与精排。Python 3.9+，依赖 NumPy。

python lab_retrieval.py
python lab_retrieval.py --seed 17 --rerank 5
python lab_retrieval.py --seed 17 --rerank 80

数据全部合成，测的是近邻召回，不是用户问答正确率。
保留原始向量是为了计算真值和展示精排；程序不是紧凑内存实现。
"""
import argparse
from dataclasses import dataclass

import numpy as np

N, D = 2048, 16
N_QUERY, K = 80, 5
CELLS, BLOCKS, WORDS = 16, 4, 16
STEPS = 12


def squared_distances(x, centers):
    """行向量之间的平方欧氏距离，返回 (样本数, 中心数)。"""
    delta = x[:, None, :] - centers[None, :, :]
    return (delta * delta).sum(axis=2)


def kmeans(x, count, rng):
    """独立随机选样本为初值；若出现空簇则沿用旧中心。"""
    centers = x[rng.choice(len(x), count, replace=False)].copy()
    for _ in range(STEPS):
        labels = squared_distances(x, centers).argmin(axis=1)
        for j in range(count):
            members = x[labels == j]
            if len(members):
                centers[j] = members.mean(axis=0)
    # 最后一次更新中心后重新分配标签，保证标签与最终中心一致。
    labels = squared_distances(x, centers).argmin(axis=1)
    return centers, labels


@dataclass
class IVF:
    centers: np.ndarray   # 每个粗簇一个 D 维中心
    lists: list           # 从粗簇号到原始行号数组
    books: np.ndarray     # M 个码本，每个有 WORDS 个子向量
    codes: np.ndarray     # 每个样本每个子空间保存一个编码


def train(x, rng):
    assert D % BLOCKS == 0
    centers, labels = kmeans(x, CELLS, rng)
    lists = [np.flatnonzero(labels == i) for i in range(CELLS)]
    residual = x - centers[labels]
    pieces = np.split(residual, BLOCKS, axis=1)
    tables, ids = [], []
    for part in pieces:
        book, code = kmeans(part, WORDS, rng)
        tables.append(book)
        ids.append(code)
    # 每个子码只需要四位，这里整字节存储便于读取。
    return IVF(centers, lists, np.stack(tables),
               np.column_stack(ids).astype(np.uint8))


def ranked(ids, distances):
    """距离相同则按编号升序，使码字冲突时仍可复现。"""
    return ids[np.lexsort((ids, distances))]


def exact(q, x, candidates):
    diff = x[candidates] - q
    return ranked(candidates, (diff * diff).sum(axis=1))


def scan(index, q, cells):
    """距离查表。每个粗簇使用不同的查询残差。"""
    groups, scores = [], []
    for cell in cells:
        ids = index.lists[cell]
        if not len(ids):
            continue
        target = (q - index.centers[cell]).reshape(BLOCKS, -1)
        delta = index.books - target[:, None, :]
        table = (delta * delta).sum(axis=2)
        # table[m, j] 是查询残差第 m 块到其第 j 个码字的距离。
        # 下面的高级索引给出候选数 × BLOCKS 的二维表。
        approx = table[np.arange(BLOCKS), index.codes[ids]].sum(axis=1)
        groups.append(ids)
        scores.append(approx)
    return np.concatenate(groups), np.concatenate(scores)


def lookup_check(q, index, cell):
    """把压缩向量解码后直接算距离，核对查表实现。"""
    ids, score = scan(index, q, [cell])
    parts = index.books[np.arange(BLOCKS), index.codes[ids]]
    decoded = parts.reshape(len(ids), D) + index.centers[cell]
    assert np.allclose(score, ((decoded - q) ** 2).sum(axis=1))


def overlap(gold, order):
    return len(gold.intersection(order[:K])) / K


def benchmark(seed, rerank):
    rng = np.random.default_rng(seed)
    # 训练数据和查询取自各自独立的抽样，没有让查询等于库中的点。
    x = rng.standard_normal((N, D))
    queries = rng.standard_normal((N_QUERY, D))
    index = train(x, rng)
    all_ids = np.arange(N)
    assert np.array_equal(np.sort(np.concatenate(index.lists)), all_ids)
    assert index.books.shape == (BLOCKS, WORDS, D // BLOCKS)
    assert index.codes.shape == (N, BLOCKS)
    nonempty = [j for j, ids in enumerate(index.lists) if len(ids)]
    for cell in nonempty:
        lookup_check(queries[0], index, cell)
    print(f"seed={seed}, N={N}, d={D}, queries={N_QUERY}, k={K}")
    print(f"粗簇 {CELLS}，子空间 {BLOCKS}，每个码本 {WORDS} 个码字")
    print(f"候选精排上限 {rerank}，原始向量 {x.nbytes} 字节")
    print(f"实际编码 {index.codes.nbytes} 字节，"
          f"理想打包编码 {N * BLOCKS // 2} 字节")
    print("粗中心与码本字节数", index.centers.nbytes + index.books.nbytes)
    print("只报告指定数组，不含倒排编号和 Python 对象。")
    print("探查簇数  平均扫描数  IVF原向量  残差PQ  PQ后精排")
    truth = [set(exact(q, x, all_ids)[:K]) for q in queries]
    previous = 0.0
    for nprobe in (1, 2, 4, 8, 16):
        stats = []
        for q, gold in zip(queries, truth):
            cells = exact(q, index.centers, np.array(nonempty))[:nprobe]
            ids, scores = scan(index, q, cells)
            baseline = exact(q, x, ids)
            pq = ranked(ids, scores)
            refined = exact(q, x, pq[:rerank])
            a, b, c = [overlap(gold, v) for v in (baseline, pq, refined)]
            # 精排不会召回粗筛掉的候选，也不会失去已命中真值的前 K 项。
            assert b <= c <= a
            stats.append([len(ids), a, b, c])
        visited, a, b, c = np.mean(stats, axis=0)
        print(f"{nprobe:>6} {visited:>11.1f} {a:>11.4f} "
              f"{b:>9.4f} {c:>9.4f}")
        assert a >= previous - 1e-12
        previous = a
    assert visited == N and a == 1.0
    print("查表、覆盖与精排上界自检通过。")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请不要使用 -O，以便执行自检。")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rerank", type=int, default=40)
    args = parser.parse_args()
    if args.seed < 0 or not K <= args.rerank <= N:
        parser.error(f"seed 要非负，rerank 介于 {K} 和 {N} 之间")
    benchmark(args.seed, args.rerank)
