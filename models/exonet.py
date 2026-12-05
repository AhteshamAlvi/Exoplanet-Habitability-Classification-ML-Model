"""ExoNet: architecture, hierarchical loss, training loop and model spec.

The only module that imports torch. The network, loss and training loop are the
code from NN.ipynb, unchanged. Known caveat (preserved): the early-stopping
validation set is carved from the post-SMOTE training data.

Seed policy
-----------
  split seed          the outer seed; also the validation carve's random_state
  initialization seed 42; torch/numpy/random are reset right before construction
  loader seed         42 with rng_mode="explicit" (the default): the DataLoader has
                      its own generator. rng_mode="notebook" shuffles from the
                      global torch stream exactly as NN.ipynb did, and is stored as
                      the separate variant "baseline_notebookrng".
"""
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from utils.engine.spec import ModelSpec, PreprocessingSpec, Prediction, TuningResult

INITIALIZATION_SEED = 42
LOADER_SEED = 42
RNG_MODES = ("explicit", "notebook")
VALIDATION_FRACTION = 0.2
TRAIN_KEYS = ("lr", "weight_decay", "batch_size", "max_epochs", "patience", "alpha")

# ── Recorded notebook defaults (NN.ipynb, "First training run") ──
# Kept here so the sweep runner and the manifest record exactly what was used.
DEFAULT_MODEL_CONFIG = {
    "embed_dim": 8,
    "n_heads": 2,
    "ff_dim": 16,
    "n_attn_blocks": 1,
    "head_hidden": 16,
    "n_subtype_hidden": 1,
    "n_hab_hidden": 0,
    "dropout": 0.3,
}

DEFAULT_TRAIN_CONFIG = {
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "max_epochs": 300,
    "patience": 25,
    "alpha": 0.5,
    # ReduceLROnPlateau settings hard-coded inside train_exonet (recorded
    # here for the manifest only; they are not configurable).
    "scheduler": {"name": "ReduceLROnPlateau", "mode": "max",
                  "factor": 0.5, "patience": 8, "monitor": "val_mcc"},
    "optimizer": "AdamW",
    "checkpoint_rule": "first epoch with strictly greater val MCC",
}


# ── Architecture ──

class NumericalFeatureEmbedding(nn.Module):
    def __init__(self, n_features, embed_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, embed_dim) * 0.1)
        self.bias   = nn.Parameter(torch.zeros(n_features, embed_dim))

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight + self.bias


class CrossFeatureAttention(nn.Module):
    def __init__(self, embed_dim, n_heads, ff_dim, dropout):
        super().__init__()
        self.ln1  = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, n_heads,
                                          batch_first=True, dropout=dropout)
        self.ln2  = nn.LayerNorm(embed_dim)
        self.ff   = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )

    def forward(self, x):
        a = self.ln1(x)
        attn_out, _ = self.attn(a, a, a, need_weights=False)
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x


def make_mlp(in_dim, hidden_dim, out_dim, n_hidden_layers, dropout):
    """Build a [Linear, GELU, Dropout] x N + Linear out."""
    if n_hidden_layers == 0:
        return nn.Linear(in_dim, out_dim)
    layers = [nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
    for _ in range(n_hidden_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class ExoNet(nn.Module):
    def __init__(self, n_features,
                 embed_dim=8, n_heads=2, ff_dim=16,
                 n_attn_blocks=1,
                 head_hidden=16, n_subtype_hidden=1, n_hab_hidden=0,
                 dropout=0.3):
        super().__init__()
        self.embed = NumericalFeatureEmbedding(n_features, embed_dim)
        self.gelu  = nn.GELU()
        self.attn_blocks = nn.ModuleList([
            CrossFeatureAttention(embed_dim, n_heads, ff_dim, dropout)
            for _ in range(n_attn_blocks)
        ])
        self.dropout = nn.Dropout(dropout)

        pooled_dim = embed_dim + n_features
        self.hab_head     = make_mlp(pooled_dim, head_hidden, 1, n_hab_hidden, dropout)
        self.subtype_head = make_mlp(pooled_dim, head_hidden, 2, n_subtype_hidden, dropout)

    def forward(self, x):
        tokens = self.gelu(self.embed(x))
        for block in self.attn_blocks:
            tokens = block(tokens)
        pooled = tokens.mean(dim=1)
        rep    = torch.cat([pooled, x], -1)
        rep    = self.dropout(rep)
        return self.hab_head(rep).squeeze(-1), self.subtype_head(rep)


# ── Loss / prediction ──

def hierarchical_loss(hab_logit, subtype_logits, y, class_weights, alpha=0.5):
    """y: (B,) long tensor in {0=non-hab, 1=meso, 2=psychro}."""
    y_hab = (y > 0).float()
    bce   = F.binary_cross_entropy_with_logits(hab_logit, y_hab)

    log_hab     = F.logsigmoid(hab_logit)
    log_nonhab  = F.logsigmoid(-hab_logit)
    log_subtype = F.log_softmax(subtype_logits, dim=-1)

    log_p = torch.stack([
        log_nonhab,
        log_hab + log_subtype[:, 0],
        log_hab + log_subtype[:, 1],
    ], dim=-1)

    nll = F.nll_loss(log_p, y, weight=class_weights)
    return nll + alpha * bce, log_p


def predict(model, X, batch_size=128):
    """Returns (preds, log_probs) on the given data.

    Column order of log_probs is class 0 (non-habitable), 1 (mesoplanet),
    2 (psychroplanet).
    """
    model.eval()
    preds, log_probs = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            hab, sub = model(X[i:i + batch_size])
            log_hab     = F.logsigmoid(hab)
            log_nonhab  = F.logsigmoid(-hab)
            log_subtype = F.log_softmax(sub, dim=-1)
            lp = torch.stack([log_nonhab,
                              log_hab + log_subtype[:, 0],
                              log_hab + log_subtype[:, 1]], dim=-1)
            log_probs.append(lp)
            preds.append(lp.argmax(dim=-1))
    return torch.cat(preds).cpu().numpy(), torch.cat(log_probs).cpu().numpy()


def class_weight_tensor(class_weight_dict, device):
    """Class weights from split_and_balance, ordered by class index 0, 1, 2."""
    return torch.tensor(
        [class_weight_dict[float(k)] for k in (0, 1, 2)],
        dtype=torch.float32, device=device,
    )


# ── Training ──

def train_exonet(model, X_tr, y_tr, X_val, y_val, class_weights, *,
                 lr=3e-4, weight_decay=1e-4, batch_size=32,
                 max_epochs=300, patience=25, alpha=0.5, verbose=True,
                 generator=None, return_info=False):
    """AdamW + ReduceLROnPlateau(val MCC) + early stopping on val MCC.

    Restores the weights from the first epoch that achieved the highest
    validation MCC (strictly-greater comparison, so ties keep the earlier
    checkpoint).

    Returns (model, history, best_mcc), plus an `info` dict when
    `return_info=True`.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=8,
    )

    train_ds     = TensorDataset(X_tr, y_tr)
    # generator=None reproduces the notebook exactly: RandomSampler then seeds
    # a fresh generator from the global torch RNG at the start of every epoch.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              generator=generator)

    history = {"train_loss": [], "val_loss": [], "val_mcc": [], "lr": []}
    best_mcc, best_state, no_improve = -np.inf, None, 0
    best_epoch, best_train_loss, best_val_loss = None, None, None
    early_stopped = False
    epochs_run = 0

    for epoch in range(max_epochs):
        epochs_run = epoch + 1
        model.train()
        train_losses = []
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            hab, sub = model(Xb)
            loss, _ = hierarchical_loss(hab, sub, yb, class_weights, alpha=alpha)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        with torch.no_grad():
            hab, sub = model(X_val)
            val_loss, _ = hierarchical_loss(hab, sub, y_val, class_weights, alpha=alpha)
        val_preds, _ = predict(model, X_val)
        val_mcc = matthews_corrcoef(y_val.cpu().numpy(), val_preds)

        history["train_loss"].append(float(np.mean(train_losses)))
        history["val_loss"].append(float(val_loss))
        history["val_mcc"].append(float(val_mcc))
        history["lr"].append(optimizer.param_groups[0]["lr"])
        scheduler.step(val_mcc)

        if val_mcc > best_mcc:
            best_mcc = val_mcc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            # Recorded at selection time (1-based epoch numbering).
            best_epoch = epoch + 1
            best_train_loss = history["train_loss"][-1]
            best_val_loss = history["val_loss"][-1]
        else:
            no_improve += 1
            if no_improve >= patience:
                early_stopped = True
                if verbose:
                    print(f"Early stop at epoch {epoch+1} (best val MCC {best_mcc:.4f})")
                break

        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}  train {history['train_loss'][-1]:.4f}  "
                  f"val {history['val_loss'][-1]:.4f}  val MCC {val_mcc:.4f}  "
                  f"lr {optimizer.param_groups[0]['lr']:.2e}")

    model.load_state_dict(best_state)
    if not return_info:
        return model, history, best_mcc

    info = {
        "best_epoch": best_epoch,
        "final_epoch": epochs_run,
        "early_stopped": early_stopped,
        "best_val_mcc": float(best_mcc),
        "train_loss_at_best": best_train_loss,
        "val_loss_at_best": best_val_loss,
    }
    return model, history, best_mcc, info


# ── Model spec ──

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class _ExoNetRun:
    """What build() returns: the configuration now, the trained network after fitting."""

    def __init__(self, params, class_weight):
        self.params = params
        self.class_weight = class_weight
        self.model = None


class ExoNetSpec(ModelSpec):
    key = "exonet"
    display_name = "ExoNet"
    short_name = "ExoNet"
    family = "neural"
    preprocessing = PreprocessingSpec()
    extra_packages = ("torch",)
    rng_mode = "explicit"

    def configure(self, *, device=None, rng_mode=None):
        if device is not None:
            self.device = device
        if rng_mode is not None:
            if rng_mode not in RNG_MODES:
                raise ValueError(f"rng_mode must be one of {RNG_MODES}, got {rng_mode!r}")
            self.rng_mode = rng_mode
            self.variant = "baseline" if rng_mode == "explicit" else "baseline_notebookrng"

    def compat_config(self):
        return {
            "model_config": DEFAULT_MODEL_CONFIG,
            "train_config": DEFAULT_TRAIN_CONFIG,
            "initialization_seed": INITIALIZATION_SEED,
            "loader_seed": LOADER_SEED if self.rng_mode == "explicit" else None,
            "rng_mode": self.rng_mode,
            "validation_fraction": VALIDATION_FRACTION,
        }

    def tune(self, ctx):
        params = {"model_config": dict(DEFAULT_MODEL_CONFIG),
                  "train_config": {k: DEFAULT_TRAIN_CONFIG[k] for k in TRAIN_KEYS}}
        return TuningResult(best_params=params, source="fixed",
                            note="Fixed configuration from NN.ipynb; no hyperparameter search.")

    def build(self, params, class_weight):
        return _ExoNetRun(params, class_weight)

    def fit_predict(self, est, split):
        # One thread: `run all` loads torch next to sklearn's and XGBoost's own
        # OpenMP runtimes, and torch's thread team then deadlocks on macOS.
        torch.set_num_threads(1)
        device = self.device
        X_np = np.asarray(split.X_train, dtype=np.float32)
        y_np = np.asarray(split.y_train, dtype=np.int64)
        X_tr_arr, X_val_arr, y_tr_arr, y_val_arr = train_test_split(
            X_np, y_np, test_size=VALIDATION_FRACTION, stratify=y_np, random_state=split.seed)

        X_tr = torch.tensor(X_tr_arr, dtype=torch.float32, device=device)
        y_tr = torch.tensor(y_tr_arr, device=device)
        X_val = torch.tensor(X_val_arr, dtype=torch.float32, device=device)
        y_val = torch.tensor(y_val_arr, device=device)
        X_test = torch.tensor(np.asarray(split.X_test, dtype=np.float32),
                              dtype=torch.float32, device=device)
        class_weights = class_weight_tensor(est.class_weight, device)

        seed_everything(INITIALIZATION_SEED)
        model = ExoNet(n_features=X_tr.shape[1], **est.params["model_config"]).to(device)
        generator = None
        if self.rng_mode == "explicit":
            generator = torch.Generator()
            generator.manual_seed(LOADER_SEED)

        model, history, _, info = train_exonet(
            model, X_tr, y_tr, X_val, y_val, class_weights,
            **est.params["train_config"], verbose=False, generator=generator,
            return_info=True)
        est.model = model

        preds, log_probs = predict(model, X_test)
        history_frame = pd.DataFrame({
            "epoch": np.arange(1, len(history["train_loss"]) + 1),
            "train_loss": history["train_loss"], "val_loss": history["val_loss"],
            "val_mcc": history["val_mcc"], "lr": history["lr"],
        })
        history_frame["is_selected"] = history_frame["epoch"] == info["best_epoch"]
        finite = np.isfinite(
            history_frame[["train_loss", "val_loss", "val_mcc", "lr"]].to_numpy(float)).all()

        return Prediction(
            y_pred=np.asarray(preds, dtype=np.int64),
            y_prob=np.exp(np.asarray(log_probs, dtype=np.float64)),
            extras={"loss_curve": np.asarray(history["train_loss"], dtype=float),
                    "n_iter": np.asarray(info["final_epoch"])},
            history=history_frame,
            info={**info, "history_all_finite": bool(finite),
                  "initialization_seed": INITIALIZATION_SEED,
                  "loader_seed": LOADER_SEED if self.rng_mode == "explicit" else None,
                  "rng_mode": self.rng_mode, "torch_num_threads": torch.get_num_threads()},
            class_counts={"train_after_val_carve": np.bincount(y_tr_arr, minlength=3),
                          "validation": np.bincount(y_val_arr, minlength=3)},
        )

    def save_fitted(self, est, directory, seed):
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(est.model.state_dict(), directory / f"seed_{seed}.pt")

    def diagnostics(self, ctx):
        """Nothing beyond what every seed already saves (history, probabilities)."""
