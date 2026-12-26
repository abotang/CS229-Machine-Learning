"""深度学习篇的五个数值实验。依赖 NumPy，无网络与 GPU 要求。"""
import numpy as np

def gradient_check():
    """01. 一个异或样本。检查所有参数的解析梯度与数值差分。"""
    x = np.array([1., 0.])
    target = 1.
    # 前四个数按行排放，两个列向量是隐层单元的权重。
    params = np.array([.6, -.4, -1., 1., .5, .8])

    def forward(p):
        z = x @ p[:4].reshape(2, 2)
        h = np.maximum(z, 0)
        pred = h @ p[4:]
        return z, h, pred, .5 * (pred - target)**2

    z, h, pred, loss = forward(params)
    error = pred - target
    grad_v = error * h
    grad_z = error * params[4:] * (z > 0)
    grad_w = np.outer(x, grad_z)
    grad = np.r_[grad_w.ravel(), grad_v]

    eps = 1e-5
    numerical = []
    for e in np.eye(params.size):
        plus = forward(params + eps * e)[-1]
        minus = forward(params - eps * e)[-1]
        numerical.append((plus - minus) / (2 * eps))
    np.testing.assert_allclose(grad, numerical, atol=1e-9)
    _, _, new_pred, new_loss = forward(params - .1 * grad)
    np.testing.assert_allclose([pred, loss, new_pred], [.3, .245, .34417])
    assert new_loss < loss
    print("01. preactivation, hidden, gradient:", z, h, grad)
    print("    loss before / after:", loss, new_loss)

def convolution():
    """02. 横向差分。观察重复权重与反向边缘。"""
    image = np.array([[1, 1, 4]] * 3)
    kernel = np.array([[-1, 1]] * 2)
    def correlate(x):
        windows = np.lib.stride_tricks.sliding_window_view(x, kernel.shape)
        return (windows * kernel).sum(axis=(-2, -1))
    y = correlate(image)
    reversed_y = correlate(image[:, ::-1])
    print("02. feature map:", y.tolist(), "reversed:", reversed_y.tolist())
    np.testing.assert_array_equal(y, [[0, 6], [0, 6]])
    np.testing.assert_array_equal(reversed_y, [[-6, 0], [-6, 0]])
    assert not np.maximum(0, reversed_y).any()

def memory():
    """03. 观察独立的遗忘门路径。动态门值还会引入间接梯度。"""
    c1 = .9 * .8 + .25 * (-.4)
    h1 = .5 * np.tanh(c1)
    print(f"03. c_1={c1:.4f}, h_1={h1:.4f}")
    assert np.isclose(c1, .62)
    gates = np.array([.5, .9, .99])
    state = np.ones(3)
    print("    steps     f=.5       f=.9       f=.99")
    for step in range(1, 101):
        state *= gates
        if step in (1, 5, 20, 50, 100):
            print(f"    {step:5d}  " + "  ".join(f"{v:.3e}" for v in state))
    np.testing.assert_allclose(state, gates**100)

def attention():
    """04. 查看因果掩码生效前后，第二个位置能否读到未来。"""
    q = np.array([1., 0.])
    k = np.array([[1., 0.], [0., 1.], [1., 1.]])
    v = np.array([10., 20., 50.])

    def read(values, causal):
        scores = q @ k.T / np.sqrt(k.shape[-1])
        if causal:
            scores[2:] = -np.inf
        assert np.isfinite(scores).any()
        weights = np.exp(scores - np.max(scores))
        weights /= weights.sum()
        return weights, weights @ values

    a, full = read(v, False)
    b, masked = read(v, True)
    v[2] = 1e6
    print(f"04. full {a} -> {full:.4f}, masked {b} -> {masked:.4f}")
    assert read(v, False)[1] > 100000
    assert b[-1] == 0 and np.isclose(b.sum(), 1.)
    assert np.isclose(read(v, True)[1], masked)
    np.testing.assert_allclose([full, masked], [28.02, 13.30], atol=.01)

def low_rank():
    """05. 检查合并等价性，以及低秩适配器的第一次反传。"""
    rng = np.random.default_rng(23)
    n, m, r = 12, 16, 2
    w, x = rng.normal(size=(m, n)), rng.normal(size=n)
    a, b = rng.normal(size=(r, n)), np.zeros((m, r))
    scale = 4 / r
    target = rng.normal(size=m)
    residual = w @ x + scale*b @ (a @ x) - target
    # 半平方和损失。两矩阵中只有 B 能在当前初始化下得到非零梯度。
    da = scale*np.outer(b.T @ residual, x)
    db = scale*np.outer(residual, a @ x)
    assert not da.any() and np.linalg.norm(db) > 0
    b -= .001 * db
    merged = w + scale * (b @ a)
    unfused_y = w @ x + scale * (b @ (a @ x))
    np.testing.assert_allclose(merged @ x, unfused_y)
    print("05. A, B initial gradient norms:", np.linalg.norm(da), np.linalg.norm(db))
    print("    base params, adapter params:", w.size, a.size + b.size)
    print("    max absolute difference:", np.max(abs(merged @ x - unfused_y)))

if __name__ == "__main__":
    for run in (gradient_check, convolution, memory, attention, low_rank):
        run()
    print("OK: all five experiments passed")
