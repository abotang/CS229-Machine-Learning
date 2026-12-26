"""从头训练一个因果语言模型。运行 python lab_tiny.py，只需 CPU 版 PyTorch。"""
from itertools import product
import math
import torch
from torch import nn
from torch.nn import functional as F

LETTERS = "abcdefgh"
VOCAB = "^" + LETTERS + "=;"
V = len(VOCAB)
ID = {ch: i for i, ch in enumerate(VOCAB)}
WIDTH, HEADS, LIMIT = 32, 4, 6


def encode(lines):
    return torch.tensor([[ID[c] for c in s] for s in lines], dtype=torch.long)


def corpus():
    """每个字母有六个训练搭档。留出相同字母与循环相邻两种组合。"""
    train, adjacent, repeated = [], [], []
    for i, j in product(range(8), repeat=2):
        pair = LETTERS[i] + LETTERS[j]
        if i == j:
            repeated.append(pair)
        elif j == (i + 1) % 8:
            adjacent.append(pair)
        else:
            train.append(pair)
    assert len(set(train + adjacent + repeated)) == 64
    assert not set(train) & set(adjacent + repeated)
    assert all(col.count(c) == 6 for c in LETTERS for col in zip(*train))
    return train, adjacent, repeated


class CopyLM(nn.Module):
    def __init__(self):
        super().__init__()
        d = WIDTH
        self.token = nn.Embedding(V, d)
        self.pos = nn.Embedding(LIMIT, d)
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, V))
        # 矩阵行号是当前查询，列号是被查询的位置。上三角不含对角线。
        self.register_buffer("future", torch.ones(LIMIT, LIMIT, dtype=torch.bool).triu(1))

    def forward(self, ids, causal=True):
        batch, t = ids.shape
        if not 1 <= t <= LIMIT:
            raise ValueError("context length must be between 1 and 6")
        x = self.token(ids) + self.pos(torch.arange(t, device=ids.device))
        h = self.ln1(x)
        dk = WIDTH // HEADS
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        # [批量, 时间, 32] -> [批量, 4, 时间, 8]
        q, k, v = (a.reshape(batch, t, HEADS, dk).transpose(1, 2) for a in (q, k, v))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(dk)
        if causal:
            scores = scores.masked_fill(self.future[:t, :t], float("-inf"))
        mix = torch.softmax(scores, dim=-1) @ v
        x = x + self.proj(mix.transpose(1, 2).reshape(batch, t, WIDTH))
        x = x + self.ff(self.ln2(x))
        return self.out(x)


@torch.no_grad()
def check_causality(model):
    """固定前四个词元，替换后两个。再关闭掩码作为阳性对照。"""
    model.eval()
    ids = encode(["^ac=ac", "^ac=fh"])
    def difference(causal):
        logits = model(ids, causal=causal)[:, :4]
        return (logits[0] - logits[1]).abs().max().item()
    masked, open_ = difference(True), difference(False)
    print(f"future probe: masked={masked:.8f}  unmasked={open_:.6f}")
    assert masked < 1e-5 and open_ > 1e-5


@torch.no_grad()
def evaluate(model, pairs, start="^"):
    """每一步只给已经生成的字符。整条回答含终止符也正确才算成功。"""
    model.eval()
    prompts = [start + pair + "=" for pair in pairs]
    ids = encode(prompts)
    n = ids.shape[1]
    for _ in range(3):
        nxt = model(ids)[:, -1].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    answers = ["".join(VOCAB[i] for i in row) for row in ids[:, n:].tolist()]
    correct = sum(a == pair + ";" for pair, a in zip(pairs, answers))
    print(f"exact {correct}/{len(pairs)}", " ".join(
        f"{p}{a}" for p, a in list(zip(prompts, answers))[:4]))
    return correct


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    train, adjacent, repeated = corpus()
    rows = encode(["^" + p + "=" + p + ";" for p in train])
    # 同一条记录错开一格，所有六个位置都参与训练。
    x, y = rows[:, :-1], rows[:, 1:]
    model = CopyLM()
    print("parameters", sum(p.numel() for p in model.parameters()))
    print("train shape", tuple(x.shape), "vocab", V)
    print("entropy floor", (math.log(8) + math.log(6))/6)
    check_causality(model)
    opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
    for step in range(151):
        model.train()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        if step == 0:
            initial = loss.item()
        if step in (0, 10, 30, 60, 100, 150):
            print(f"updates={step:3d} train_CE={loss.item():.6f}")
        if step == 150:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss) and loss.item() < initial
    check_causality(model)
    for name, group, prefix in (("train", train, "^"),
                                ("adjacent", adjacent, "^"),
                                ("repeated", repeated, "^"),
                                ("train without start marker", train, "")):
        print(name, end=" | ")
        evaluate(model, group, prefix)
    print("OK: loss decreased and suffix perturbation checks passed")


if __name__ == "__main__":
    main()
