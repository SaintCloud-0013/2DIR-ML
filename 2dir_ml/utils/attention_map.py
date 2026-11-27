import argparse
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

# Support both `python 2dir_ml/utils/attention_map.py` and module imports.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datamodules.my_dataset import MyDataSet
from modules.model import vit_2dir as create_model
from utils.runtime import load_model_weights, resolve_device


def attention_rollout(attn_weights_list, grid_size=None):
    """Return [batch, grid_height, grid_width] RGS-to-patch attention.

    All tokens participate in propagation. Attention matrices map previous-layer
    values to current-layer tokens, so layers accumulate as A_l @ rollout.
    This residual-aware algorithm requires the corrected model forward path.
    """
    if not attn_weights_list:
        raise ValueError("At least one attention layer is required.")
    first = attn_weights_list[0]
    if first.ndim != 4 or first.shape[-1] != first.shape[-2]:
        raise ValueError("Attention must have shape [batch, heads, tokens, tokens].")
    batch_size, _, num_tokens, _ = first.shape
    num_patches = num_tokens - 1
    if grid_size is None:
        side = math.isqrt(num_patches)
        grid_size = (side, side)
    if len(grid_size) != 2 or grid_size[0] * grid_size[1] != num_patches:
        raise ValueError("The grid must contain every patch, excluding one RGS token.")

    identity = torch.eye(num_tokens, device=first.device, dtype=first.dtype)
    rollout = identity.unsqueeze(0).expand(batch_size, -1, -1)
    for attn in attn_weights_list:
        if (attn.ndim != 4 or attn.shape[0] != batch_size
                or attn.shape[-2:] != (num_tokens, num_tokens)):
            raise ValueError("All attention layers must share batch and token dimensions.")
        if not torch.isfinite(attn).all() or (attn < 0).any():
            raise ValueError("Attention weights must be finite and nonnegative.")
        # In evaluation mode attention dropout is disabled. Include the input
        # skip connection, then normalize each receiving token's incoming flow.
        augmented = attn.mean(dim=1) + identity
        augmented = augmented / augmented.sum(dim=-1, keepdim=True)
        rollout = augmented @ rollout
    return rollout[:, 0, 1:].reshape(batch_size, *grid_size)


def plot_attention_map(rollout, filename='attention_map.png'):
    """Save one generic rollout map; rows are omega_3 and columns omega_1."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    values = torch.as_tensor(rollout).detach().float().cpu()
    if values.ndim == 3 and values.shape[0] == 1:
        values = values[0]
    if values.ndim != 2:
        raise ValueError("Plot one [height, width] map or a batch containing one map.")
    values = F.interpolate(values[None, None], size=(224, 224),
                           mode='bilinear', align_corners=False)[0, 0]
    maximum = values.max()
    if maximum > 0:
        values = values / maximum
    output = Path(filename)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    im = ax.imshow(values.numpy(), cmap='jet', origin='lower',
                   extent=(1575, 1725, 1575, 1725), vmin=0, vmax=1)
    ax.set_xlabel(r'$\omega_1$ (cm$^{-1}$)')
    ax.set_ylabel(r'$\omega_3$ (cm$^{-1}$)')
    ax.set_title('Generic RGS attention rollout')
    fig.colorbar(im, ax=ax, label='Normalized attention')
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main(args):
    device = resolve_device(args.device)
    model = create_model(num_ss=3, has_logits=False).to(device)
    load_model_weights(model, args.weights, device,
                       legacy_residual=args.legacy_residual)
    if model.legacy_residual:
        raise ValueError(
            "Residual-aware RGS rollout requires the corrected forward path. "
            "Legacy forward computation has no attention input skip connection; "
            "do not use this utility as its explanation."
        )
    model.eval()
    dataset = MyDataSet(args.ir_file)
    sample_id = int(args.sample_id)
    try:
        index = next(i for i, name in enumerate(dataset.img_names)
                     if int(name) == sample_id)
    except StopIteration as error:
        raise ValueError(f"Sample arr_{sample_id} was not found in the NPZ file.") from error
    image_tensor, _, _ = dataset[index]
    with torch.no_grad():
        _, attn_weights_list = model(image_tensor.unsqueeze(0).to(device),
                                     return_attn_weights=True)
        rollout = attention_rollout(attn_weights_list, model.patch_embed.grid_size)
    plot_attention_map(rollout, args.output)
    print(f"Saved generic attention map to {args.output}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--ir_file', required=True)
    parser.add_argument('--sample_id', type=int, default=0,
                        help='Numeric ID from the NPZ key arr_<ID>.')
    parser.add_argument('--output', default='attention_map.png')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--legacy_residual', action=argparse.BooleanOptionalAction,
                        default=None,
                        help='Old forward path is supported for prediction, not this rollout.')
    return parser


if __name__ == '__main__':
    main(build_parser().parse_args())
