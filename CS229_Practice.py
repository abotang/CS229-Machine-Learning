# -*- coding: utf-8 -*-
"""
CS229 机器学习实验室配套练习 · 从方程到 NumPy
================================================

把脚本和 CS229_Interactive_Labs.html 放在一起方便对照。两份文件都可以单独运行。
这些小数据集专门用于推导和检验数值，训练准确率不能当成真实项目的泛化成绩。

第一次运行时，在脚本所在文件夹打开终端，按需输入下面的命令。

    python -m pip install numpy
    python CS229_Practice.py
    python CS229_Practice.py --lab 15
    python CS229_Practice.py --check
    python CS229_Practice.py --help

建议先打开网页相同编号，预测改变一个参数的结果，再用本文件验证。
每节的“动手”命令可直接复制。运行时不联网，不下载数据，不改写文件。
每次启动都会检查固定参考值，改动模型后可以用这些检查定位不一致的地方。
如果有意修改原始数据或模型假设，请同步审阅文件末尾的参考值。

约定
    X 的每一行是一个样本，每一列是一个特征。
    a @ b 表示矩阵或向量乘法，a * b 表示逐元素相乘。
    a.T 是转置，a[:, None] 把一维向量变成单列矩阵。
    mean(axis=0) 沿样本维求平均，sum(axis=1) 对每行求和。
    脚本默认展示多次迭代以方便比较，初始条件与对应网页一致。
"""

import argparse
import sys

try:
    import numpy as np
except ModuleNotFoundError:
    raise SystemExit("请先在终端运行 python -m pip install numpy，再执行本文件。")


# Windows 终端或重定向文件可能使用旧编码，确保公式和箭头能按 UTF-8 输出。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def checkpoints(n, *middle):
    """打印起点、指定的中间步骤、终点。只选本次实际执行的步骤。"""
    return sorted({0, n} | {i for i in middle if 0 <= i <= n})


def title(number, text):
    print("\n" + "=" * 60)
    print(f"实验 {number}    {text}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# 01 与 02    五点直线拟合 · Linear regression / Gradient descent
# ---------------------------------------------------------------------------
# 动手   python CS229_Practice.py --lab 01 --steps 15 --lr 0.60
#        python CS229_Practice.py --lab 01 --offset 4
# 先猜   最后一个读数增加 4，新的最小二乘解是斜率更大，还是截距更大？
# 提示   比较 [w,b] 两个分量的变化，并查看前四点是否仍都能落在直线上。


def least_squares(steps, lr, offset=0, slope=0, bias=0):
    x = np.arange(-2.0, 3.0)                 # [-2, -1, 0, 1, 2]
    y = 2 * x + 1                           # [-3, -1, 1, 3, 5]
    y[-1] += offset
    X = np.column_stack((x, np.ones_like(x)))  # 多加一列 1，把截距并入参数
    theta = np.array([slope, bias], dtype=float)
    # lstsq 返回使 ||Xθ−y||² 最小的解，无需手工求矩阵的逆。
    optimum = np.linalg.lstsq(X, y, rcond=None)[0]

    history = []
    for t in range(steps + 1):
        # 网页 01 把 y−预测 称为残差。这里为方便求导，取相反数。
        diff = X @ theta - y
        loss = np.mean(diff ** 2)
        # L = (1/n) Σ (wxᵢ+b−yᵢ)²。每项求导都带出 2，再分别乘 xᵢ 或 1。
        # 若教材把目标写成 1/(2n)，则梯度要再除以 2，学习率不能照搬。
        grad = (2 / len(y)) * X.T @ diff
        history.append((theta.copy(), loss, grad))
        if t < steps:
            theta -= lr * grad              # 用同一份旧参数计算两个分量的更新
    return X, y, optimum, history


def show_regression(args):
    title("01 / 02", "从五个残差到梯度下降")
    X, y, optimum, hist = least_squares(
        args.steps, args.lr, args.offset, args.slope, args.bias
    )
    print("观测 y =", y)
    print("起始残差 y−预测 =", y - X @ hist[0][0])
    print("步数          w          b          MSE       ∂L/∂w       ∂L/∂b")
    for i in checkpoints(args.steps, 1, 2, 5, 10):
        (w, b), loss, (dw, db) = hist[i]
        print(f"{i:4} {w:10.5g} {b:10.5g} {loss:12.6g} {dw:11.5g} {db:11.5g}")
    print("最小二乘解 [w, b] =", optimum)
    print("该解的五个残差 =", np.round(y - X @ optimum, 6))
    print(f"当前学习率 {args.lr:g}，本例斜率离最优点的偏差每步乘以 {1 - 4*args.lr:g}。")
    print("再试  --lab 01 --lr 0.5 --steps 6   比较每步斜率和损失。")


# ---------------------------------------------------------------------------
# 05    从概率到决策 · Logistic regression
# ---------------------------------------------------------------------------
# 动手   python CS229_Practice.py --lab 05 --threshold 0.2 --steps 0
#        python CS229_Practice.py --lab 05 --threshold 0.8 --steps 100
# 先猜   提高阈值，会重新训练模型吗？改变 w 和改变阈值各影响什么？


def sigmoid(z):
    # logaddexp(0, a) 精确表达 log(1+exp(a))，可避免先算巨大指数。
    return np.exp(-np.logaddexp(0.0, -z))


def bce(z, y):
    """二分类交叉熵，直接用未归一化得分 z 计算，避免 log(0)。"""
    # 当 y=1，单样本损失为 log(1+exp(−z))。当 y=0，改为 log(1+exp(z))。
    return np.mean(np.logaddexp(0.0, (1 - 2 * y) * z))


def logistic(steps, lr, slope=1, bias=0):
    x = (np.arange(13) - 6) * 0.6
    y = np.array([0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1])
    X = np.column_stack((x, np.ones_like(x)))
    theta = np.array([slope, bias], dtype=float)
    hist = []
    for t in range(steps + 1):
        z = X @ theta
        p = sigmoid(z)
        # 对单样本有 ∂ℓ/∂z = p−y。再求 z 对 θ 的导数，乘起来并取平均。
        grad = X.T @ (p - y) / len(y)
        hist.append((theta.copy(), p, bce(z, y), grad))
        if t < steps:
            theta -= lr * grad
    return y, hist


def confusion(p, y, threshold):
    pred = (p >= threshold).astype(int)
    # 2*y+pred 把 (0,0)、(0,1)、(1,0)、(1,1) 顺次编码为 0、1、2、3。
    tn, fp, fn, tp = np.bincount(2 * y + pred, minlength=4)
    return tp, fp, fn, tn


def show_logistic(args):
    title("05", "逻辑回归的得分、概率与阈值")
    y, hist = logistic(args.steps, args.lr, args.slope, args.bias)
    for i in checkpoints(args.steps, 1, 10):
        (w, b), p, loss, grad = hist[i]
        probe = sigmoid(w * args.probe + b)
        print(f"第 {i} 步    w={w:.4f}  b={b:.4f}  交叉熵={loss:.6f}")
        print(f"  x={args.probe:g} 时 p={probe:.4f}，当前阈值下判为 {int(probe >= args.threshold)}")
        print(f"  梯度 = [{grad[0]:.5f}, {grad[1]:.5f}]")
    print("固定第 0 步的概率，仅改变分类规则。* 标出你选择的阈值。")
    print("阈值       TP     FP     FN     TN     精确率     召回率")
    for cutoff in sorted({0.2, 0.5, 0.8, args.threshold}):
        tp, fp, fn, tn = confusion(hist[0][1], y, cutoff)
        precision = f"{tp/(tp+fp):.3f}" if tp + fp else "未定义"
        marker = "*" if cutoff == args.threshold else " "
        print(f"{marker}{cutoff:5.3f} {tp:5} {fp:6} {fn:6} {tn:6} {precision:>10} {tp/(tp+fn):10.3f}")
    print("精确率的分母是所有预测为正的样本数，召回率的分母是所有真实正类的样本数。")
    if args.steps:
        counts = confusion(hist[-1][1], y, args.threshold)
        print(f"训练 {args.steps} 步后，在阈值 {args.threshold:g} 下的 TP、FP、FN、TN 分别为",
              "、".join(str(int(x)) for x in counts))
    print("再试  --lab 05 --slope 0 --bias 0 --threshold 0.5 --steps 0")


# ---------------------------------------------------------------------------
# 15    两层网络与梯度校验 · XOR / Backpropagation
# ---------------------------------------------------------------------------
# 动手   python CS229_Practice.py --lab 15 --steps 1
#        python CS229_Practice.py --lab 15 --eps 0.1
# 先猜   把中心差分的 ε 调得很小，数值梯度一定更准吗？
# 提示   对比 0.1、1e-5、1e-12，分别观察截断误差和浮点数相减造成的误差。


XOR_X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
XOR_Y = np.array([0., 1., 1., 0.])
# 每行是一个隐藏单元的两个输入权重和偏置。最后一行是输出权重与偏置。
XOR_START = np.array([
    0.36, -0.84, 0.12,
    1.12,  0.74, -0.35,
    0.24,  1.17, 0.27,
   -1.21,  0.30, 0.53,
    0.82, -0.55, 0.81, 0.24, 0.0
])


def xor_stats(theta):
    """一次前向传播和反向传播，返回平均损失、四个预测、全部 17 个梯度。"""
    hidden = theta[:12].reshape(4, 3)
    W, b = hidden[:, :2], hidden[:, 2]      # (4, 2) 与 (4,)
    v, c = theta[12:16], theta[16]          # (4,) 与标量

    # 前向。样本按行存放，所以用 X @ W.T。每行共享同一个偏置 b。
    H = np.tanh(XOR_X @ W.T + b)            # 形状为 (样本数, 隐藏单元数)
    z = H @ v + c
    p = sigmoid(z)
    loss = bce(z, XOR_Y)

    # 反向。平均损失的 1/n 在这里处理一次，以后只需求和。
    dz = (p - XOR_Y) / len(XOR_Y)
    dv = H.T @ dz
    dc = dz.sum()
    # dz[:, None] * v 得到每个样本对每个隐藏单元的误差信号。
    # tanh 的导数为 1−tanh²，所以可以直接重用前向计算出的 H。
    da = dz[:, None] * v * (1 - H**2)
    dW = da.T @ XOR_X
    db = da.sum(axis=0)
    # 恢复为和 theta 一致的顺序，避免把一个权重的梯度用到另一个上。
    grad = np.concatenate((np.column_stack((dW, db)).ravel(), dv, [dc]))
    return loss, p, grad


def numerical_gradient(theta, eps):
    """每次只动一个参数，另外 16 个参数固定。全程只读取前向损失。"""
    result = np.empty_like(theta)
    for j in range(len(theta)):
        delta = np.zeros_like(theta)
        delta[j] = eps
        high = xor_stats(theta + delta)[0]
        low = xor_stats(theta - delta)[0]
        result[j] = (high - low) / (2 * eps)
    return result


def train_xor(steps, lr):
    theta = XOR_START.copy()
    # 线性基准使用与实验 15 一致的两个权重和偏置。
    X0 = np.column_stack((XOR_X, np.ones(4)))
    linear = np.array([0.3, -0.25, 0.08])
    hist = {}
    keep = checkpoints(steps, 1, 10, 100, 1000)
    for t in range(steps + 1):
        loss, p, grad = xor_stats(theta)
        z0 = X0 @ linear
        p0 = sigmoid(z0)
        if t in keep:
            hist[t] = (theta.copy(), loss, p, grad, bce(z0, XOR_Y), p0)
        if t < steps:
            theta -= lr * grad
            linear -= lr * X0.T @ (p0 - XOR_Y) / len(XOR_Y)
    return hist


def show_xor(args):
    title("15", "两层网络学习异或，逐个核对 17 个梯度")
    hist = train_xor(args.steps, args.lr)
    print("输入顺序为 00、01、10、11，目标为 0、1、1、0。")
    for t, (theta, loss, p, grad, ref_loss, p0) in hist.items():
        # 与网页一致，刚好等于 0.5 或浮点误差极小的平票判为 1。
        acc = np.mean((p >= 0.5 - 1e-10) == XOR_Y)
        acc0 = np.mean((p0 >= 0.5 - 1e-10) == XOR_Y)
        print(f"{t:4} 步    线性模型 {ref_loss:.5f} / {acc0:.0%}    两层网络 {loss:.5f} / {acc:.0%}")
        print("  网络预测概率", np.round(p, 4))
    for t in sorted({0, args.steps}):
        theta, loss, p, grad, _, _ = hist[t]
        estimate = numerical_gradient(theta, args.eps)
        print(f"第 {t} 步    第一个权重 {theta[0]:.6f}，解析梯度 {grad[0]:.8f}，差分 {estimate[0]:.8f}")
        print(f"  17 个分量中最大绝对误差 {np.max(np.abs(grad-estimate)):.3e}")
    print("再试  --lab 15 --eps 1e-12   仅改变差分精度，训练轨迹应保持不变。")


# ---------------------------------------------------------------------------
# 16    K 均值聚类 · K-means
# ---------------------------------------------------------------------------
# 动手   python CS229_Practice.py --lab 16 --init 1 --k 3 --steps 10
# 先猜   相同的数据与 K，不同起点是否会得到相同的最小值？
# 提示   网页中的一步是一次“分配”或一次“移动”，完整一轮共两步。


def kmeans(steps=10, k=3, init=0):
    # 用固定公式生成三团点，便于每次复现实验。训练阶段不使用类别标签。
    data = []
    for i in range(12):
        data.extend([
            [1.5 + np.sin(i * 2.1) * 0.7 + i % 3 * 0.35, 1.5 + np.cos(i * 1.7) * 0.6],
            [6.5 + np.sin(i * 1.8) * 0.8, 5.5 + np.cos(i * 2.2) * 0.7 + i % 2 * 0.4],
            [2.5 + np.sin(i * 2.3) * 0.8, 6.5 + np.cos(i * 1.4) * 0.6],
        ])
    X = np.array(data)
    starts = [
        [[1, 6], [5, 2], [8, 7], [2, 1], [3, 7]],
        [[1, 1], [2, 1], [2, 5], [3, 7], [6, 5]],
        [[2, 6], [6, 6], [2, 2], [7, 5], [3, 7]],
    ]
    centers = np.array(starts[init][:k], dtype=float)
    history = []
    for t in range(1, steps + 1):
        if t % 2 == 1:
            # 分配。每个样本同时减去 K 个中心，产生形状 (36, K, 2) 的差值。
            diff = X[:, None, :] - centers[None, :, :]
            dist2 = np.sum(diff ** 2, axis=2)
            labels = dist2.argmin(axis=1)   # 距离并列时选最靠前的簇
        else:
            # 更新。每个簇的均值是让簇内平方和最小的中心。
            for j in range(k):
                members = X[labels == j]
                if len(members):
                    centers[j] = members.mean(axis=0)
                # 空簇没有均值，保留原中心。不要对空数组求平均。
        objective = np.sum((X - centers[labels]) ** 2)
        counts = np.bincount(labels, minlength=k)
        history.append((objective, counts))
    return centers, history


def show_kmeans(args):
    title("16", "每一次分配与更新都检查簇内平方和")
    names = ["混合起点", "左侧密集", "分散起点"]
    centers, hist = kmeans(args.steps, args.k, args.init)
    print(f"K={args.k}，初始方式为{names[args.init]}。第 0 步还没有归属。")
    for t in checkpoints(args.steps, 1, 2, 3, 4, 5, 6):
        if t:
            loss, counts = hist[t-1]
            action = "分配" if t % 2 else "更新"
            print(f"第 {t:2} 步    {action}    J={loss:9.4f}    各簇点数 {counts}")
    print("当前中心，每行一个")
    print(np.round(centers, 3))
    if args.steps > 0:
        print("固定步数与 K，改变初始点")
        for j, name in enumerate(names):
            _, trace = kmeans(args.steps, args.k, j)
            print(f"  {name}    J={trace[-1][0]:.4f}")
    print("再试  --lab 16 --init 1 --steps 10   看两个中心是否留在了同一团点内。")


# ---------------------------------------------------------------------------
# 18    主成分分析 · PCA
# ---------------------------------------------------------------------------
# 动手   python CS229_Practice.py --lab 18 --angle 36.2 --scale 2
# 先猜   纵轴读数改为两倍，第一主成分的方向会保持不变吗？
# 提示   重构误差按样本平均，每个样本先把两个坐标的平方误差相加。


def pca(scale=1, angle=10):
    i = np.arange(35)
    x = -3 + 6 * i / 34
    raw = np.column_stack((x, scale * (0.72 * x + 0.45 * np.sin(i * 4.2))))
    center = raw.mean(axis=0)
    X = raw - center
    # 按 n 归一化，与网页一致。若用 n−1，特征值会等比变化，方向不变。
    cov = X.T @ X / len(X)
    values, vectors = np.linalg.eigh(cov)  # 对称矩阵的特征值从小到大排列
    first = vectors[:, -1]
    # 数值库可能返回反向的单位向量。统一取上半平面，使投影坐标与网页方向一致。
    if first[1] < 0:
        first = -first
    best_angle = np.degrees(np.arctan2(first[1], first[0])) % 180
    total = np.trace(cov)

    def project(u):
        z = X @ u                          # 每个二维样本现在只需一个坐标
        recovered = z[:, None] * u         # 沿单位向量 u 还原到二维
        retained = np.mean(z ** 2)
        mse = np.mean(np.sum((X - recovered) ** 2, axis=1))
        # 展示时还原到原始坐标。网页图中的点是减过均值的坐标。
        return retained, mse, z, recovered + center

    rad = np.radians(angle)
    chosen = project(np.array([np.cos(rad), np.sin(rad)]))
    optimal = project(first)
    return total, best_angle, chosen, optimal, values


def show_pca(args):
    title("18", "投影、重构与解释方差")
    total, best, chosen, optimal, values = pca(args.scale, args.angle)
    print(f"总方差 {total:.6f}，协方差特征值 {np.round(values, 6)}")
    for name, angle, result in [("手选方向", args.angle, chosen), ("第一主成分", best, optimal)]:
        retained, mse, z, recovered = result
        print(f"{name} {angle:.2f}°    保留方差 {retained:.6f}，重构 MSE {mse:.6f}")
        print(f"  两者之和 {retained+mse:.6f}，方差保留比例 {retained/total:.1%}")
        print(f"  第一个投影坐标 z={z[0]:.4f}，加回均值后的重构点 {np.round(recovered[0], 4)}")
    print("主成分向量的正负号可互换。方向翻转会让 z 变号，重构点保持不变。")
    print("再试  --lab 18 --angle 10 --scale 2   比较第一主成分的角度。")


# ---------------------------------------------------------------------------
# 21    网格世界 · Markov decision process / Value iteration
# ---------------------------------------------------------------------------
# 动手   python CS229_Practice.py --lab 21 --steps 5
#        python CS229_Practice.py --lab 21 --steps 6
#        python CS229_Practice.py --lab 21 --slip 0.2 --steps 100
# 先猜   终点奖励要经过几轮同步更新，才能第一次影响左上角？
# 地图   从左到右、从上到下编号 0 到 15。S 是起点，X 是陷阱，G 是终点。
#
#           S . . .
#           . X . .
#           . . X .
#           . . . G

ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # 上、右、下、左
TERMINALS = {5: -5.0, 10: -5.0, 15: 10.0}


def transition(state, action):
    """从非终止格执行实际动作，得到新格子及进入该格的即时奖励。"""
    row, col = divmod(state, 4)
    dr, dc = ACTIONS[action]
    # 撞墙后留在原地，仍支付一步成本。
    i = max(0, min(3, row + dr))
    j = max(0, min(3, col + dc))
    target = i * 4 + j
    return target, TERMINALS.get(target, -0.2)


def action_values(V, gamma, slip):
    """计算采取一个动作后再按 V 估价的期望回报。"""
    Q = np.zeros((16, 4))
    for s in range(16):
        if s in TERMINALS:
            continue                       # 进入时已支付终止奖励，之后价值为 0
        returns = []
        for actual in range(4):
            nxt, reward = transition(s, actual)
            returns.append(reward + gamma * V[nxt])
        for a in range(4):
            # 例如本想向上，发生滑移时向左、向右各占一半。
            left, right = (a - 1) % 4, (a + 1) % 4
            Q[s, a] = ((1 - slip) * returns[a]
                       + slip * 0.5 * (returns[left] + returns[right]))
    return Q


def value_iteration(steps, gamma=0.9, slip=0):
    V = np.zeros(16)
    history = [V]
    for _ in range(steps):
        # 同一轮所有格子都使用旧表。如果逐格写回，传播速度会不同。
        Q = action_values(V, gamma, slip)
        V = Q.max(axis=1)
        history.append(V)
    # 最后再看一步，以当前 V 推导策略。这一步不计入已执行的更新次数。
    return history, action_values(V, gamma, slip)


def show_grid(args):
    title("21", "4×4 网格中的价值迭代")
    hist, q = value_iteration(args.steps, args.gamma, args.slip)
    print(f"折扣系数 γ={args.gamma:g}，滑移概率={args.slip:g}。")
    for t in checkpoints(args.steps, 1, 2, 3, 4, 5, 6, 10):
        print(f"第 {t:3} 轮    起点价值 {hist[t][0]:.6f}")
    print("当前 V 表，陷阱与终点的后续价值均为 0")
    print(np.array2string(hist[-1].reshape(4, 4), precision=4, floatmode="fixed"))
    print("按当前 V 再看一步的动作价值，顺序为上、右、下、左")
    print("起点 Q =", np.round(q[0], 5))
    actions = ["↑", "→", "↓", "←"]
    best = [a for a in range(4) if abs(q[0, a] - q[0].max()) < 1e-8]
    print("当前并列最优动作" if len(best) > 1 else "当前最优动作", " ".join(actions[a] for a in best))
    if args.slip == 0:
        ret = -0.2 * sum(args.gamma**i for i in range(5)) + 10 * args.gamma**5
        print(f"无滑移时，沿六步最短路的折扣回报为 {ret:.6f}。")
    print("再试  --lab 21 --slip 0.2 --steps 100   观察起点价值和收敛速度。")


# ---------------------------------------------------------------------------
# 自动自检。统一使用初始参数，避免把你主动改参得到的新结果误判为错误。
# ---------------------------------------------------------------------------


def check_regression():
    X, y, optimum, hist = least_squares(1, 0.1)
    np.testing.assert_allclose(optimum, [2, 1])
    np.testing.assert_allclose(hist[0][1], 9)
    np.testing.assert_allclose(hist[0][2], [-8, -2])
    np.testing.assert_allclose(hist[1][0], [0.8, 0.2])
    np.testing.assert_allclose(hist[1][1], 3.52)
    np.testing.assert_allclose(least_squares(1, 0.1, offset=4)[2], [2.8, 1.8])


def check_logistic():
    y, hist = logistic(100, 0.1)
    np.testing.assert_allclose(hist[0][2], 0.440, atol=0.0005)
    np.testing.assert_equal(confusion(hist[0][1], y, 0.5), (6, 1, 1, 5))
    np.testing.assert_equal(confusion(hist[0][1], y, 0.2), (6, 3, 1, 3))
    np.testing.assert_equal(confusion(hist[0][1], y, 0.8), (4, 0, 3, 6))
    np.testing.assert_array_less(hist[-1][2], hist[0][2])


def check_xor():
    hist = train_xor(1000, 0.5)
    for t in (0, 1000):
        theta, loss, p, grad, baseline, _ = hist[t]
        np.testing.assert_allclose(grad, numerical_gradient(theta, 1e-5), atol=1e-8)
    np.testing.assert_allclose(hist[0][3][0], 0.013245, atol=0.0000005)
    np.testing.assert_allclose(loss, 0.00302, atol=0.000005)
    np.testing.assert_allclose(baseline, np.log(2), atol=1e-8)
    np.testing.assert_equal(p >= 0.5, XOR_Y.astype(bool))


def check_kmeans():
    for init, expected in enumerate([17.841, 117.557, 17.841]):
        _, hist = kmeans(10, 3, init)
        losses = [j for j, counts in hist]
        np.testing.assert_array_less(np.diff(losses), 1e-9)
        np.testing.assert_allclose(losses[-1], expected, atol=0.0005)
        np.testing.assert_equal([counts.sum() for j, counts in hist], [36] * 10)
    np.testing.assert_allclose(kmeans(1)[1][0][0], 214.109, atol=0.0005)


def check_pca():
    total, angle, chosen, optimal, eigenvalues = pca()
    np.testing.assert_allclose(chosen[:2], [3.912, 0.998], atol=0.0005)
    np.testing.assert_allclose(sum(chosen[:2]), total)
    np.testing.assert_allclose(optimal[:2], eigenvalues[::-1])
    np.testing.assert_allclose(angle, 36.2, atol=0.05)
    np.testing.assert_allclose(pca(angle=angle)[2][3], optimal[3], atol=1e-12)


def check_grid():
    hist, q = value_iteration(6)
    np.testing.assert_allclose(hist[5][0], -0.81902)
    np.testing.assert_allclose(hist[6][0], 5.08588)
    np.testing.assert_allclose(hist[6], q.max(axis=1))
    np.testing.assert_allclose(hist[6][[5, 10, 15]], 0)
    noisy, _ = value_iteration(100, 0.9, 0.2)
    np.testing.assert_allclose(noisy[-1][0], 2.3837, atol=0.00005)


# 编号与网页相同。各实验使用不同的默认学习率、步数和初始权重。
# 每项依次给出标题、演示函数、自检函数、演示步数、学习率、初始斜率。
LABS = {
    "01": ("五点线性回归", show_regression, check_regression, 15, 0.1, 0),
    "05": ("逻辑回归", show_logistic, check_logistic, 100, 0.1, 1),
    "15": ("两层网络与反传", show_xor, check_xor, 1000, 0.5, None),
    "16": ("K 均值", show_kmeans, check_kmeans, 10, None, None),
    "18": ("主成分分析", show_pca, check_pca, None, None, None),
    "21": ("网格价值迭代", show_grid, check_grid, 6, None, None),
}


def read_options():
    parser = argparse.ArgumentParser(
        description="CS229 的六个可复现实验。直接运行会先自检，再显示全部结果。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例
  python CS229_Practice.py --lab 01 --lr 0.6 --steps 15
  python CS229_Practice.py --lab 05 --threshold 0.2
  python CS229_Practice.py --lab 15 --steps 1000 --eps 1e-5
  python CS229_Practice.py --lab 16 --init 1
  python CS229_Practice.py --lab 18 --scale 2
  python CS229_Practice.py --lab 21 --slip 0.2 --steps 100
""",
    )
    parser.add_argument("--lab", default="all", choices=["all", *LABS],
                        type=lambda s: s.zfill(2), help="按网页编号选择，可省略前导 0")
    parser.add_argument("--check", action="store_true", help="只运行固定参考值自检")
    # 参数范围主要对齐网页。调参前选定实验，防止无关选项被忽略。
    options = [
        ("steps", int, 0, 3000, None, "01 05 15 16 21", "步数，01 最多 100 步，16 按分配或更新计步"),
        ("lr", float, 0, 2, None, "01 05 15", "学习率，01 最高 0.7"),
        ("slope", float, -4, 4, None, "01 05", "初始斜率 w"),
        ("bias", float, -4, 4, 0, "01 05", "初始截距 b"),
        ("offset", float, 0, 8, 0, "01", "末点偏移"),
        ("threshold", float, 0, 1, 0.5, "05", "分类阈值"),
        ("probe", float, -4, 4, 2, "05", "计算概率的输入值"),
        ("eps", float, 1e-14, 1, 1e-5, "15", "中心差分扰动量"),
        ("k", int, 2, 5, 3, "16", "簇数"),
        ("init", int, 0, 2, 0, "16", "0 混合起点，1 左侧密集，2 分散起点"),
        ("angle", float, 0, 180, 10, "18", "投影角度"),
        ("scale", float, 0.5, 3, 1, "18", "纵轴数值倍数"),
        ("gamma", float, 0, 0.99, 0.9, "21", "折扣系数"),
        ("slip", float, 0, 0.8, 0, "21", "滑移概率"),
    ]
    for key, kind, low, high, default, valid, text in options:
        parser.add_argument("--" + key, type=kind, help=f"{valid}    {text}，范围 [{low}, {high}]")
    args = parser.parse_args()
    for key, kind, low, high, default, valid, text in options:
        value = getattr(args, key)
        if value is None:
            setattr(args, key, default)
        elif args.check:
            parser.error("自检只用固定参考值。请去掉 --check 后再调参。")
        elif args.lab not in valid.split():
            parser.error(f"--{key} 适用于实验 {valid}。请用 --lab 选择其中一项。")
        elif not low <= value <= high:
            parser.error(f"--{key} 应在 [{low}, {high}] 范围内。")
    # 给会发散的学习率实验留出空间，同时保证有限精度下不会溢出。
    if args.lab == "01" and ((args.lr or 0) > 0.7 or (args.steps or 0) > 100):
        parser.error("实验 01 要求学习率不超过 0.7，最多演示 100 步。")
    return args


def main():
    args = read_options()
    selected = list(LABS) if args.lab == "all" else [args.lab]
    print(f"CS229  •  NumPy {np.__version__}  •  固定参考值自检")
    for number in selected:
        name, _, check, _, _, _ = LABS[number]
        try:
            check()
        except AssertionError as error:
            raise SystemExit(f"[未通过] 实验 {number} {name}\n{error}") from error
        print(f"[通过] {number}  {name}")
    if args.check:
        return
    for number in selected:
        name, show, _, steps, lr, slope = LABS[number]
        # 每节复制参数，防止前一节的默认值传到下一节。
        current = argparse.Namespace(**vars(args))
        if current.steps is None:
            current.steps = steps
        if current.lr is None:
            current.lr = lr
        if current.slope is None:
            current.slope = slope
        show(current)


if __name__ == "__main__":
    main()

