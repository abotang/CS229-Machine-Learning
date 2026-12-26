"""测控与时序篇。NumPy 即可运行。所有数据均为本地人工信号。"""
import numpy as np

def aliasing():
    fs = 1000
    t = np.arange(1000) / fs
    a = np.cos(2*np.pi*200*t)
    b = np.cos(2*np.pi*800*t)
    print("01. max difference between sampled 200 Hz / 800 Hz:", abs(a-b).max())
    np.testing.assert_allclose(a, b, atol=1e-11)
    # 两个频率若输入相同的采样序列，任何确定性后处理都会输出相同结果。
    t2 = np.arange(2000) / 2000
    assert not np.allclose(np.cos(2*np.pi*200*t2), np.cos(2*np.pi*800*t2))

def amplitude(x, w):
    """仅适用于实输入，单边振幅谱，DC 和偶长度时的 Nyquist 点只算一次。"""
    s = abs(np.fft.rfft(x*w)) / w.sum()
    s[1:] *= 2
    if len(x) % 2 == 0:
        s[-1] /= 2
    return s

def spectrum():
    fs, n = 1000, 500
    t = np.arange(n) / fs
    freq = np.fft.rfftfreq(n, d=1/fs)
    rect = np.ones(n)
    hann = .5 - .5 * np.cos(2*np.pi*np.arange(n)/n)
    print("02. tone, window, peak frequency, peak amplitude, amplitude at 220 Hz")
    for f in (200, 201):
        x = 1.5 * np.cos(2*np.pi*f*t)
        for name, w in (("rect", rect), ("hann", hann)):
            a = amplitude(x, w)
            k = a.argmax()
            print(f"    {f} Hz  {name}  {freq[k]:.1f} Hz   {a[k]:.6f}  {a[110]:.6f}")
            if f == 200:
                assert freq[k] == f and np.isclose(a[k], 1.5)
    np.testing.assert_allclose(amplitude(np.ones(n), rect)[0], 1.)
    np.testing.assert_allclose(amplitude((-1.)**np.arange(n), rect)[-1], 1.)

def kalman():
    # 一维随机游走，过程方差 1，测量方差 4。第 3 步模拟缺测。
    x, p = 20., 3.
    print("03. measurement, gain, estimate, variance")
    for i, z in enumerate([22., 20., None, 23.]):
        p += 1.
        k = 0.
        if z is not None:
            k = p / (p+4.)
            x += k * (z-x)
            p *= 1.-k
        print(f"    {str(z):>5}  {k:.4f}  {x:.4f}  {p:.4f}")
        if i == 0:
            np.testing.assert_allclose([x, p], [21., 2.])
        if z is None:
            assert p > 2. and k == 0.

def backtest():
    """按预测原点向前滚动，所有窗口只使用当时已经知道的读数。"""
    y = np.empty(600)
    y[0] = 20
    rng = np.random.default_rng(42)
    for j in range(1, len(y)):
        y[j] = 4 + .8*y[j-1] + rng.normal()
    print("04. horizon, origins, MAE persistence / AR(1), mean coefficient")
    for h in [1, 6]:
        errors = []
        phis = []
        for t in range(199, len(y)-h):
            history = y[:t+1]
            design = np.column_stack([np.ones(t), history[:-1]])
            c, phi = np.linalg.lstsq(design, history[1:], rcond=None)[0]
            phis.append(phi)
            pred = history[-1]
            for _ in range(h):
                pred = c + phi*pred
            target = y[t+h]
            errors.append([target-history[-1], target-pred])
        assert len(errors) == len(y)-h-199
        mae = np.abs(errors).mean(axis=0)
        print(f"    {h}  {len(errors)}  {mae[0]:.4f}  {mae[1]:.4f}  {np.mean(phis):.4f}")
        assert np.all(np.isfinite(mae)) and abs(np.mean(phis)-.8) < .15

if __name__ == "__main__":
    for run in (aliasing, spectrum, kalman, backtest):
        run()
    print("OK: signal experiments passed")
