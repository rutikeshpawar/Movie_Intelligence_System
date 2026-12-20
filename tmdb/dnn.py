"""Optional CPU-friendly PyTorch experiments. Dense conversion is per batch only."""
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from .config import GENRES, SEED
from .evaluation import metrics, reports
from .train import tune_thresholds


class MovieGenreDNN(nn.Module):
    def __init__(self, input_size, output_size=len(GENRES)):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_size, 512), nn.ReLU(), nn.Dropout(.3),
                                     nn.Linear(512, 128), nn.ReLU(), nn.Dropout(.2),
                                     nn.Linear(128, output_size))

    def forward(self, x):
        return self.network(x)


def logits(net, X, batch_size=64):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(torch.from_numpy(X[i:i+batch_size].toarray().astype(np.float32)))
                          for i in range(0, X.shape[0], batch_size)])


def run_dnn(X_fit, X_val, X_test, y_fit, y_val, y_test, out, epochs):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    results = []
    for name, cap in [("DNN", None), ("Weighted DNN", float("inf")), ("Capped-Weight DNN", 20.)]:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        net = MovieGenreDNN(X_fit.shape[1])
        weights = None
        if cap is not None:
            counts = y_fit.sum(axis=0)
            weights = torch.tensor(np.minimum((len(y_fit)-counts)/np.maximum(counts, 1), cap), dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights)
        optimizer = torch.optim.Adam(net.parameters(), lr=.001)
        best_loss, best_state, stale = float("inf"), None, 0
        for _ in range(epochs):
            net.train()
            order = rng.permutation(len(y_fit))
            for i in range(0, len(order), 64):
                ix = order[i:i+64]
                x = torch.from_numpy(X_fit[ix].toarray().astype(np.float32))
                y = torch.tensor(y_fit[ix], dtype=torch.float32)
                optimizer.zero_grad()
                loss = loss_fn(net(x), y)
                loss.backward()
                optimizer.step()
            v = loss_fn(logits(net, X_val), torch.tensor(y_val, dtype=torch.float32)).item()
            if v < best_loss - .001:
                best_loss, best_state, stale = v, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
                if stale >= 4:
                    break
        if best_state is None:
            raise RuntimeError("DNN validation loss was not finite.")
        net.load_state_dict(best_state)
        thresholds = tune_thresholds(y_val, torch.sigmoid(logits(net, X_val)).numpy())
        pred = (torch.sigmoid(logits(net, X_test)).numpy() >= thresholds).astype(int)
        results.append({"Model": name, **metrics(y_test, pred)})
        slug = name.lower().replace(" ", "_").replace("-", "_")
        report, errors = reports(y_test, pred)
        report.to_csv(out/f"{slug}_report.csv")
        errors.to_csv(out/f"{slug}_errors.csv", index=False)
        pd.DataFrame({"Genre": GENRES, "Threshold": thresholds}).to_csv(out/f"{slug}_thresholds.csv", index=False)
        torch.save({"state_dict": net.state_dict(), "input_size": X_fit.shape[1],
                    "genre_names": list(GENRES), "thresholds": thresholds.tolist()}, out/f"{slug}.pt")
    return results
