"""五点标定、分类、拟合与优化。只用 Python 标准库。"""
from math import exp, log, isclose


def loop():
    xs = [-2, -1, 0, 1, 2]
    ys = [-3, -1, 1, 3, 5]

    def loss(w, b):
        return sum((w*x + b - y)**2 for x, y in zip(xs, ys)) / len(xs)

    def grad(w, b):
        errs = [w*x + b - y for x, y in zip(xs, ys)]
        return (2 * sum(e*x for e, x in zip(errs, xs)) / len(xs),
                2 * sum(errs) / len(xs))

    # 每个坐标单独扰动，其余坐标保持原值。
    h = 1e-5
    for w, b in [(0, 0), (0.8, 0.2), (2., 1.)]:
        gw, gb = grad(w, b)
        assert abs((loss(w+h,b)-loss(w-h,b))/(2*h)-gw) < 1e-7
        assert abs((loss(w,b+h)-loss(w,b-h))/(2*h)-gb) < 1e-7

    for eta in [0.1, 0.25, 0.6]:
        w = b = 0.0
        print("learning rate", eta, "| step  w  b  MSE")
        for k in range(6):
            print(k, *(round(v, 6) for v in [w, b, loss(w, b)]))
            if eta == .1 and k <= 3:
                assert isclose(loss(w, b), [9, 3.52, 1.4464, .635392][k])
            gw, gb = grad(w, b)
            w, b = w - eta * gw, b - eta * gb
    ys[-1] = 10
    assert grad(3, 2) == (0, 0) and loss(3, 2) == 2
    print("last label 10 | minimizer (3, 2) | MSE", loss(3, 2))


def local_minimum():
    def f(x):
        return x**4/4 - x**3/3 - x*x + 5/12

    for start, target in [(-.5, -1.), (0., 0.), (.5, 2.)]:
        x = start
        for _ in range(80):
            x -= .1*(x+1)*x*(x-2)
        print("start / end / F", start, round(x, 6), round(f(x), 6))
        assert abs(x-target) < 1e-6


def probability():
    for prior in [.01, .1]:
        hit, false_alarm = prior*.9, (1-prior)*.05
        print("prior / posterior", prior, hit/(hit+false_alarm))
    p = 1/(1+exp(-.25))
    print("p, loss after one step", p, -log(p))
    assert isclose(p, .5621765, abs_tol=1e-6)


if __name__ == "__main__":
    loop()
    local_minimum()
    probability()
    print("checks passed")
