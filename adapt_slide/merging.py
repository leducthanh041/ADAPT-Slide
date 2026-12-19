"""Data-free TITAN baseline kernels, operating on one linear weight at a time.

DOP: EnnengYang/DOP 6ddf5c8. NUFILT: zihuanqiu/NUFILT 4cd298f.
Use FP32, include the threshold-crossing singular value, and seed both
algorithms with the unmodified first expert (NUFILT Algorithm 1).
"""
import torch
from torch import nn


def svd(x):
    return torch.linalg.svd(x, full_matrices=False, driver="gesvd" if x.is_cuda else None)


def projection(tv, epsilon):
    u, s, vh = svd(tv)
    total = s.sum()
    if total.item() == 0:
        return None
    rank = min(len(s), torch.searchsorted(s.cumsum(0), epsilon * total).item() + 1)
    return s[:rank, None] * u[:, :rank].T, vh[:rank].T * s[:rank]


def dop_loss(delta, bases):
    left, right = bases
    return (left @ delta).square().sum() + (delta @ right).square().sum()


def mgda(g0, g1):
    # Closed form for two objectives, including the released solver's endpoints.
    a, b, c = g0.square().sum(), (g0 * g1).sum(), g1.square().sum()
    ratio = (c - b) / (a + c - 2 * b).clamp_min(1e-30)
    return torch.where(b >= a, .999, torch.where(b >= c, .001, ratio.clamp(0, 1)))


def dop(base, old, new, cfg):
    if torch.equal(old, new):
        return old, {"skip": "identical"}
    bases = [projection(w - base, cfg["epsilon"]) for w in (old, new)]
    if any(p is None for p in bases):
        # Only the nonzero task vector supplies a constraint.
        return (new if bases[0] is None else old), {"skip": "zero task vector"}
    w = nn.Parameter((old + new) * .5)
    opt = torch.optim.Adam([w], lr=cfg["lr"])
    alpha = w.new_tensor(cfg["alpha"])
    beta = cfg["beta"]
    info = {"ranks": [p[0].shape[0] for p in bases]}
    for step in range(cfg["steps"]):
        losses = [dop_loss(w - ref, p) for ref, p in zip((old, new), bases)]
        grads = [torch.autograd.grad(loss, w)[0] for loss in losses]
        normalized = [g / loss.detach().clamp_min(1e-20) for g, loss in zip(grads, losses)]
        alpha = beta * alpha + (1 - beta) * mgda(*normalized)
        w.grad = alpha * grads[0] + (1 - alpha) * grads[1]
        if step == 0:
            info["initial_losses"] = [x.item() for x in losses]
        opt.step()
    with torch.no_grad():
        info["final_losses"] = [dop_loss(w - ref, p).item() for ref, p in zip((old, new), bases)]
    info["alpha"] = alpha.item()
    return w.detach(), info


def nufilt(base, old, new, cfg):
    prev, task = old - base, new - base
    if not task.any():
        return old, {"skip": "zero incoming vector"}
    if not prev.any():
        return new, {"skip": "zero previous vector"}
    u = svd(prev)[2][:cfg["null_rank"]].T
    v = svd(task)[2][:cfg["task_rank"]].T
    # Equations 15-17: concatenate the plasticity and stability projections.
    basis = torch.cat((v, u), dim=1)
    filtered = task - (task @ u) @ u.T
    target = torch.cat((task @ v, prev @ u), dim=1)
    residual = target - (prev + filtered) @ basis
    a = nn.Parameter(task.new_empty(cfg["rank"], task.size(1)).normal_(std=.02))
    b = nn.Parameter(task.new_zeros(task.size(1), cfg["rank"]))
    opt = torch.optim.Adam([a, b], lr=cfg["lr"])

    def objective():
        return (residual - task @ (b @ (a @ basis))).square().sum()

    info = {"initial_loss": residual.square().sum().item()}
    for _ in range(cfg["steps"]):
        opt.zero_grad(set_to_none=True)
        objective().backward()
        opt.step()
    with torch.no_grad():
        info["final_loss"] = objective().item()
        return old + filtered + (task @ b) @ a, info


def merge_stage(model, previous, expert, method, cfg, device):
    linear = {f"{name}.weight" for name, layer in model.named_modules()
              if isinstance(layer, nn.Linear)
              and (method == "dop" or "attn" in name or "fc1" in name)}
    if not linear:
        raise ValueError("No eligible linear layers")
    output, diagnostics = {}, {}
    for key, base in model.state_dict().items():
        old, new = previous[key], expert[key]
        if key in linear:
            kernel = {"dop": dop, "nufilt": nufilt}[method]
            weight, info = kernel(base.to(device), old.to(device), new.to(device), cfg)
            if not torch.isfinite(weight).all():
                raise FloatingPointError(key)
            output[key] = weight.cpu()
            diagnostics[key] = info
        elif method == "dop" and old.is_floating_point():
            output[key] = old * .5 + new * .5
        else:
            output[key] = old
    return output, diagnostics
