import torch

from .model import vit_2dir as create_model
from utils.runtime import load_model_weights


def warmup_linear_factor(step, total_steps, warmup_steps):
    """Learning-rate multiplier at an optimizer update boundary."""
    if step < warmup_steps:
        return float(step) / max(1, warmup_steps)
    return max(0.0, float(total_steps - step) / max(1, total_steps - warmup_steps))


def initialize_model(args, device, steps_per_epoch):
    model = create_model(
        num_ss=3, has_logits=False,
        legacy_residual=bool(args.legacy_residual),
    ).to(device)

    if args.weights:
        load_model_weights(model, args.weights, device, args.legacy_residual)

    if args.freeze_layers:
        # Optional head-only experiment; the paper uses full-layer fine-tuning.
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith('head.')
        print('Head-only training enabled; this is not the paper\'s full-layer fine-tuning setup.')

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    if not trainable_parameters:
        raise ValueError('The model has no trainable parameters.')
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=args.lr, weight_decay=args.weight_decay,
    )
    total_steps = args.epochs * steps_per_epoch
    if total_steps < 1:
        raise ValueError('Training requires at least one optimizer update.')
    warmup_steps = int(total_steps * args.warmup_ratio)
    if args.warmup_ratio > 0 and total_steps > 1:
        warmup_steps = max(1, min(warmup_steps, total_steps - 1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: warmup_linear_factor(step, total_steps, warmup_steps),
    )
    return model, optimizer, scheduler
