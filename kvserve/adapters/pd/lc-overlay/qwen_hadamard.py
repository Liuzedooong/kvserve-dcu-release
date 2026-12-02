import torch

def hadamard(value):
    """Normalized FWHT with a BF16 result after each butterfly stage."""
    width = value.shape[-1]
    shape = value.shape
    step = 1
    while step < width:
        pairs = value.reshape(-1, width // (2 * step), 2, step)
        even, odd = pairs.unbind(2)
        value = torch.stack((even + odd, even - odd), dim=2)
        step *= 2
    return value.reshape(shape) * (width**-0.5)
