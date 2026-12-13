"""Full-batch MAP fitting shared by the Chapter 5 notebooks."""

import math
import copy
import time
from pathlib import Path

import numpy as np
import torch


def fit_model(model, u, m, targets, epochs=300, lr=0.02, reg_scale=5.0,
              anchor_movies=None, features=None):
    """Fit in place and return model with a JSON-compatible training_history.

    Call torch.manual_seed before constructing the model for reproducible
    initialization. No validation or test observations enter this function.
    Each history entry describes the objective BEFORE that epoch's update;
    nll and prior are sums, objective is their sum divided by sample count.
    Anchors are the book's optional hard constraints for the 2D illustration.
    """
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if not math.isfinite(reg_scale) or reg_scale < 0:
        raise ValueError("reg_scale must be finite and nonnegative")
    device = next(model.parameters()).device
    u = torch.as_tensor(u, device=device)
    m = torch.as_tensor(m, device=device)
    targets = torch.as_tensor(targets, device=device)
    if u.ndim != 1 or m.ndim != 1 or targets.ndim != 1 or not (len(u) == len(m) == len(targets)) or len(u) == 0:
        raise ValueError("u, m and targets must be nonempty equal-length vectors")
    for name, values, size in (("user", u, model.num_users), ("movie", m, model.num_movies)):
        if (not torch.isfinite(values).all() or not torch.all(values == values.long())
                or not torch.all((values >= 0) & (values < size))):
            raise ValueError(f"invalid {name} indices")
    u, m = u.long(), m.long()
    if not torch.isfinite(targets).all():
        raise ValueError("targets must be finite")
    if features is not None:
        features = torch.as_tensor(features, device=device, dtype=next(model.parameters()).dtype)
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")

    anchors = []
    if anchor_movies:
        if model.num_traits < 1 or not hasattr(model, "movie_trait"):
            raise ValueError("anchors require a plain model with latent movie traits")
        for index, coords in anchor_movies:
            if not isinstance(index, int) or not 0 <= index < model.num_movies:
                raise ValueError("anchor movie index is out of range")
            coordinates = torch.as_tensor(coords, device=device, dtype=model.movie_trait.weight.dtype)
            if coordinates.shape != (model.num_traits,) or not torch.isfinite(coordinates).all():
                raise ValueError("anchor coordinates must match num_traits and be finite")
            if any(existing == index for existing, _ in anchors):
                raise ValueError("anchor movie indices must be distinct")
            anchors.append((index, coordinates))

    def apply_anchors():
        with torch.no_grad():
            for index, coordinates in anchors:
                model.movie_trait.weight[index].copy_(coordinates)

    apply_anchors()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    model.training_history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        nll = -model.log_likelihood(u, m, targets, features).sum()
        prior = model.prior_loss(reg_scale)
        objective = (nll + prior) / len(u)
        if not torch.isfinite(objective):
            raise FloatingPointError(f"nonfinite objective at epoch {epoch}")
        objective.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError(f"nonfinite gradient at epoch {epoch}")
        optimizer.step()
        apply_anchors()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError(f"nonfinite parameter at epoch {epoch}")
        model.training_history.append({
            "epoch": epoch, "nll": float(nll.detach()),
            "prior": float(prior.detach()), "objective": float(objective.detach()),
        })
    model.eval()
    return model


def tensor_batch(data, indices, binary=False):
    """Copy one NumPy-indexed batch; the full 32M table stays outside Torch."""
    u = torch.from_numpy(data.users[indices].astype(np.int64))
    m = torch.from_numpy(data.items[indices].astype(np.int64))
    y = ((data.ratings[indices] >= 3).astype(np.float32) if binary
         else (data.ratings[indices] * 2 - 1).astype(np.int64))
    return u, m, torch.from_numpy(y)


def mean_nll(model, data, indices, batch_size=131072, features=None):
    """Evaluate likelihood without retaining activations across batches."""
    from models import BinaryRecommender
    total = 0.0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            u, m, y = tensor_batch(data, indices[start:start+batch_size], isinstance(model, BinaryRecommender))
            total -= float(model.log_likelihood(u, m, y, features).sum())
    return total / len(indices)


def fit_minibatch(model, data, *, epochs=6, batch_size=131072, lr=.02,
                  reg_scale=5.0, seed=42, features=None, patience=2,
                  validation_limit=200000, anchor_movies=None):
    """Scalable stochastic MAP with validation-only checkpoint selection.

    Each batch minimizes mean NLL + prior/N_train. The prior is not divided by
    the number of batches a second time. No test
    labels are read here. The fixed validation subsample only selects the epoch.
    All dimension comparisons later use the complete validation partition.
    """
    from models import BinaryRecommender
    if epochs < 1 or batch_size < 1 or patience < 1 or validation_limit < 1:
        raise ValueError("epochs, batch_size, patience and validation_limit must be positive")
    rng = np.random.default_rng(seed)
    validation_rng = np.random.default_rng(seed + 101)
    val = data.validation
    if len(val) > validation_limit:
        val = np.sort(validation_rng.choice(val, validation_limit, replace=False))
    unseen = torch.from_numpy(data.train_item_counts == 0)
    # The MAP prior mean for a movie with no training observation is exactly 0.
    with torch.no_grad():
        if hasattr(model, "movie_bias"):
            model.movie_bias.weight[unseen] = 0
            if model.num_traits:
                model.movie_trait.weight[unseen] = 0
    anchors = anchor_movies or []
    if anchors and (not hasattr(model, "movie_trait") or model.num_traits != 2):
        raise ValueError("The book illustration requires a plain two-trait model")
    def anchor():
        with torch.no_grad():
            for idx, coords in anchors:
                model.movie_trait.weight[idx] = torch.as_tensor(coords, dtype=torch.float32)
    anchor()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state, stale, history = math.inf, None, 0, []
    binary = isinstance(model, BinaryRecommender)
    packed = _packed_training_data(data, seed)
    for epoch in range(1, epochs + 1):
        began = time.perf_counter()
        # The physical training cache is already globally shuffled. Shuffle
        # its block order each epoch, then shuffle within each block. This
        # visits every row once and avoids random I/O over three huge arrays.
        blocks = np.arange(0, len(data.train), batch_size)
        rng.shuffle(blocks)
        model.train()
        running_nll = 0.0
        for start in blocks:
            stop = min(start + batch_size, len(data.train))
            local = rng.permutation(stop-start)
            u = torch.from_numpy(packed["users"][start:stop][local].astype(np.int64))
            m = torch.from_numpy(packed["items"][start:stop][local].astype(np.int64))
            classes = packed["classes"][start:stop][local]
            y = torch.from_numpy((classes >= 5).astype(np.float32) if binary else classes.astype(np.int64))
            optimizer.zero_grad(set_to_none=True)
            nll = -model.log_likelihood(u, m, y, features).mean()
            loss = nll + model.prior_loss(reg_scale) / len(data.train)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite training gradient")
            optimizer.step()
            anchor()
            running_nll += float(nll.detach()) * len(u)
        val_loss = mean_nll(model, data, val, batch_size, features)
        record = {"epoch": epoch, "train_online_nll": running_nll / len(data.train),
                  "validation_nll": val_loss, "seconds": time.perf_counter() - began,
                  "prior_per_training_row": float(model.prior_loss(reg_scale).detach()) / len(data.train)}
        history.append(record)
        print(f"  epoch={epoch} train_nll={record['train_online_nll']:.5f} val_nll={val_loss:.5f} seconds={record['seconds']:.1f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
            model.best_epoch = epoch
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    model.training_history = history
    model.epoch_selection_validation_rows = len(val)
    model.eval()
    return model


def _packed_training_data(data, seed):
    """Disk-backed globally shuffled training-only triples for bounded RAM/I/O.

    No validation/test observations are stored here. A completion marker is
    created only after all arrays are flushed; interrupted packing is rebuilt.
    """
    import hashlib
    import json
    source_path = Path(data.users.filename).parent
    key = hashlib.sha256((data.manifest["train_indices_sha256"] + str(seed)).encode()).hexdigest()[:16]
    cache = source_path / ("packed-" + key)
    cache.mkdir(exist_ok=True)
    count = len(data.train)
    types = {"users": np.int32, "items": np.int32, "classes": np.uint8}
    if not (cache / "complete.json").exists():
        print("  Packing globally shuffled training observations (once per split)...", flush=True)
        order = data.train.copy()
        np.random.default_rng(seed + 17).shuffle(order)
        handles = {name: (cache / (name+".bin")).open("wb") for name in types}
        try:
            for start in range(0,count,250000):
                idx = order[start:start+250000]
                data.users[idx].tofile(handles["users"])
                data.items[idx].tofile(handles["items"])
                (data.ratings[idx]*2-1).astype(np.uint8).tofile(handles["classes"])
        finally:
            for handle in handles.values(): handle.close()
        (cache / "complete.json").write_text(json.dumps({"rows":count,"seed":seed,"train_indices_sha256":data.manifest["train_indices_sha256"]}),encoding="utf-8")
    arrays = {}
    for name,dtype in types.items():
        path = cache/(name+".bin")
        if path.stat().st_size != count*np.dtype(dtype).itemsize:
            raise ValueError("Training cache size mismatch; rebuild its cache directory")
        arrays[name] = np.memmap(path,mode="r",dtype=dtype,shape=(count,))
    return arrays
