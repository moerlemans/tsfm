"""Can the pilot use an obviously informative covariate? target = lag(cov, l) + noise."""
import sys, torch
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), ".."))
from model.tsfm import build_model
from model.roles import TARGET, PAST, FUTURE
from priors.univariate import sample_univariate
from priors.multivariate import lag, standardize
torch.set_num_threads(3)
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
m = build_model(ck["cfg"]["model"]).eval(); m.load_state_dict(ck["model"])
g = torch.Generator().manual_seed(1)
B, L = 32, 1024
with torch.no_grad():
    for role, l in ((FUTURE, 0), (FUTURE, 12), (PAST, 64), (PAST, 160)):
        tot = {"real": 0., "shuf": 0., "alone": 0.}
        for _ in range(4):
            cov = standardize(sample_univariate(B, L, g))
            y = lag(cov, l) + 0.1 * torch.randn(B, L, generator=g)
            x = torch.stack([y * 3 + 10, cov], 1)
            r = torch.tensor([TARGET, role]).expand(B, 2).clone()
            tot["real"] += m.loss(x, r).item()
            xs = x.clone(); xs[:, 1] = x[:, 1].roll(1, 0)
            tot["shuf"] += m.loss(xs, r).item()
            tot["alone"] += m.loss(x[:, :1], r[:, :1]).item()
        print(("FUTURE" if role == FUTURE else "PAST"), "lag", l, {k: round(v / 4, 4) for k, v in tot.items()})
