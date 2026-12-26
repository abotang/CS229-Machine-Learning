"""在 CPU 上学习带噪声的异或关系。只需 PyTorch，不下载数据，也不写磁盘。"""
import io
import math
import torch
from torch import nn

def sample(n, seed):
    """四类中心等量采样，标签表示两个传感器是否意见相反。"""
    rng = torch.Generator().manual_seed(seed)
    bits = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).repeat(n, 1)
    labels = bits[:, 0] ^ bits[:, 1]
    # 从 0/1 移到 -1/+1，再叠加独立高斯噪声。
    data = 2 * bits.float() - 1 + 0.35 * torch.randn(4*n, 2, generator=rng)
    order = torch.randperm(4*n, generator=rng)
    return data[order], labels[order]

def make_model(hidden):
    if not hidden:
        return nn.Linear(2, 2)
    return nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))

@torch.no_grad()
def score(model, x, y):
    model.eval()
    logits = model(x)
    pred = logits.argmax(dim=1)
    conf = torch.bincount(2*y+pred, minlength=4).reshape(2, 2)
    assert int(conf.sum()) == len(y)
    return float((pred == y).float().mean()), conf, logits

def fit(hidden, train, valid):
    torch.manual_seed(11)
    x, y = train
    model = make_model(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    loss_fn = nn.CrossEntropyLoss()
    count = sum(p.numel() for p in model.parameters())
    assert count == (42 if hidden else 6)
    print("\n", "MLP" if hidden else "Linear", "parameters", count)
    for epoch in range(1, 121):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        assert logits.shape == (len(x), 2) and y.dtype == torch.long
        loss = loss_fn(logits, y)
        assert torch.isfinite(loss)
        loss.backward()
        norm = math.sqrt(sum(float(p.grad.square().sum()) for p in model.parameters()))
        assert math.isfinite(norm)
        opt.step()
        if epoch in (1, 10, 40, 120):
            val_acc, _, _ = score(model, *valid)
            print(f"step {epoch:3d}  loss_before={loss.item():.5f}  "
                  f"grad={norm:.5f}  val_after={val_acc:.4f}")
    return model

def main():
    torch.set_num_threads(1)
    train = sample(128, 19)
    valid = sample(64, 20)
    test = sample(256, 21)
    print("Train tensors:", train[0].shape, train[1].shape)
    print("Confusion matrices use true rows and predicted columns.")
    # 预先固定两个模型和训练轮数，保留测试集到最后。
    linear = fit(False, train, valid)
    mlp = fit(True, train, valid)
    base, c0, _ = score(linear, *test)
    acc, c1, before = score(mlp, *test)
    print(f"\nLinear test {base:.4f}\n{c0}")
    print(f"MLP test {acc:.4f}\n{c1}")
    # 用内存中的字节流验证权重能保存并恢复，不覆盖已有文件。
    stream = io.BytesIO()
    torch.save(mlp.state_dict(), stream)
    stream.seek(0)
    restored = make_model(True)
    restored.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
    _, _, after = score(restored, *test)
    torch.testing.assert_close(before, after)
    assert acc > 0.9 and acc > base + 0.1
    print("OK: forward, gradients, evaluation, save/load")

if __name__ == "__main__":
    main()
