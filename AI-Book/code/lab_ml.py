"""机器学习小实验。在 CPU 上运行，只需要 NumPy。"""
import numpy as np


def cluster():
    x = np.array([1., 2., 8., 9.])
    mu = np.array([1., 8.])
    scores = []
    for step in range(3):
        # 行对应样本，列对应中心。对列取最小距离。
        dis = (x[:, None] - mu[None, :])**2
        labels = dis.argmin(axis=1)
        cost = dis.min(axis=1).sum()
        print("kmeans", step, mu, labels, cost)
        scores.append(cost)
        mu = np.array([x[labels == k].mean() if (labels == k).any()
                       else old for k, old in enumerate(mu)])
    np.testing.assert_allclose(scores, [2, 1, 1])


def projection():
    C = np.array([[2., 1.], [1., 2.]])
    eig, V = np.linalg.eigh(C)    # 由小到大排列
    axis = V[:, -1]
    x = np.array([3., 1.])
    rec = axis * (x @ axis)
    print("PCA: eigenvalues, explained ratio, reconstruction",
          eig, eig[-1]/eig.sum(), rec)
    np.testing.assert_allclose(rec, [2., 2.])


def logistic():
    x = np.array([-2., -1., 0., 1., 2., 3.])
    X = np.column_stack([x, np.ones(len(x))])
    y = np.array([0., 0., 1., 0., 1., 1.])
    theta = np.zeros(2)
    for step in range(501):
        z = X @ theta
        p = 1/(1+np.exp(-z))
        # log(1 + exp(z)) - y*z 是同一损失的稳定形式。
        nll = np.mean(np.logaddexp(0., z) - y*z)
        grad = X.T @ (p-y)/len(y)
        if step in [0, 1, 10, 100, 500]:
            print("logistic", step, theta.round(4), round(nll, 5))
        theta -= .25*grad
    assert nll < .5 and np.linalg.norm(grad) < .001


def leakage():
    # 每台设备有独立、固定的偏差。型号指纹可用于记忆旧机，但不能外推。
    rng = np.random.default_rng(229)
    serial = np.repeat(np.arange(60), 20)
    offsets = rng.normal(0, 2, 60)
    y = offsets[serial] + rng.normal(0, .1, len(serial))
    def score(test):
        known = ~test
        baseline = y[known].mean()
        learned = {i:y[(serial==i) & known].mean() for i in np.unique(serial[known])}
        preds = np.array([learned.get(i, baseline) for i in serial[test]])
        return np.sqrt(np.mean((y[test]-preds)**2))
    random_err = score(rng.random(len(y)) < .2)
    group_err = score(serial >= 48)
    print("RMSE random split vs new devices:", random_err, group_err)
    assert group_err > 5*random_err


if __name__ == "__main__":
    cluster()
    projection()
    logistic()
    leakage()
    print("checks passed")
