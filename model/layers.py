import torch.nn as nn
import torch.nn.functional as F


class ResidualMLP(nn.Module):
    """out = W_skip x + W2 silu(W1 x). Used for the patch embedding and the output head. [from Timestral]"""

    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.skip(x) + self.fc2(F.silu(self.fc1(x)))


class SwiGLU(nn.Module):
    def __init__(self, d: int, ratio: float = 4):
        super().__init__()
        h = int(ratio * d * 2 / 3)
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)
