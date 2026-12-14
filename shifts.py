"""
Pixel-shift operations used for evaluation (and for TIPS' L_undo regulariser).

Two kinds of shift, exactly as in the paper:
  * standard shift : move the image, fill the vacated border with 0
                     (0 in *normalised* space = the dataset mean colour,
                      same as the official TIPS code)
  * circular shift : torch.roll, pixels that leave one side re-enter on the other
"""
import torch


def shift(x: torch.Tensor, dh: int, dw: int, mode: str = "standard") -> torch.Tensor:
    """Shift a (N, C, H, W) tensor by dh rows (down = +) and dw columns (right = +)."""
    if dh == 0 and dw == 0:
        return x.clone()
    out = torch.roll(x, shifts=(dh, dw), dims=(-2, -1))
    if mode == "circular":
        return out
    if mode != "standard":
        raise ValueError(f"unknown shift mode: {mode}")
    if dh > 0:
        out[..., :dh, :] = 0
    elif dh < 0:
        out[..., dh:, :] = 0
    if dw > 0:
        out[..., :, :dw] = 0
    elif dw < 0:
        out[..., :, dw:] = 0
    return out


def shift_batch(x: torch.Tensor, dh, dw, mode: str = "standard") -> torch.Tensor:
    """
    Shift every image in the batch by its own (dh[i], dw[i]).
    dh / dw may be ints (same shift for all) or sequences/tensors of length N.
    Images sharing the same shift are processed together, so this is fast.
    """
    n = x.shape[0]
    if isinstance(dh, int) and isinstance(dw, int):
        return shift(x, dh, dw, mode)
    dh = [int(v) for v in (dh if not isinstance(dh, int) else [dh] * n)]
    dw = [int(v) for v in (dw if not isinstance(dw, int) else [dw] * n)]
    groups = {}
    for i, key in enumerate(zip(dh, dw)):
        groups.setdefault(key, []).append(i)
    out = torch.empty_like(x)
    for (a, b), idx in groups.items():
        idx_t = torch.tensor(idx, device=x.device)
        out[idx_t] = shift(x[idx_t], a, b, mode)
    return out


def sample_shifts(n: int, max_shift: int, generator: torch.Generator = None):
    """Random integer shifts, uniform in [-max_shift, max_shift] on each axis."""
    dh = torch.randint(-max_shift, max_shift + 1, (n,), generator=generator)
    dw = torch.randint(-max_shift, max_shift + 1, (n,), generator=generator)
    return dh, dw


def random_signs(n: int, generator: torch.Generator = None):
    """Random +1/-1 per image (used for 'shift by exactly d pixels' sweeps)."""
    return torch.randint(0, 2, (n,), generator=generator) * 2 - 1
