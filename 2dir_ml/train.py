import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from datamodules import setup_dataloaders
from modules import (
    initialize_model, setup_logging, save_epoch_data,
    train_one_epoch, validate_one_epoch,
)
from utils.metrics import regression_metrics, save_predictions
from utils.runtime import load_model_weights, resolve_device, seed_everything


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('pretrain', 'finetune'), default='pretrain')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda:0, or mps')
    parser.add_argument('--epochs', type=int, default=None, help='Default: pretrain 100; finetune 40.')
    parser.add_argument('--batch_size', type=int, default=None, help='Default: pretrain 256; finetune 32.')
    parser.add_argument('--train_size', type=float, default=None, help='Default: pretrain 0.8; finetune 0.9 within the first 40%%.')
    parser.add_argument('--fine_tune_fraction', type=float, default=0.4,
                        help='Chronological prefix reserved for fine-tuning; the rest is held out for testing.')
    parser.add_argument('--train_samples', type=int, default=None,
                        help='Optional training subset size; validation/test splits remain fixed.')
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_ratio', type=float, default=0.05)
    parser.add_argument('--weights', default='', help='Raw state_dict or checkpoint used to initialize weights; not a resume option.')
    parser.add_argument('--from_scratch', action='store_true',
                        help='Allow the finetune split without pretrained weights for the from-scratch baseline.')
    parser.add_argument('--freeze_layers', action=argparse.BooleanOptionalAction, default=False,
                        help='Optional head-only training. Omit for the paper\'s all-layer fine-tuning.')
    parser.add_argument('--legacy_residual', action=argparse.BooleanOptionalAction, default=None,
                        help='Opt into the old attention-output-doubling behavior only for matching legacy weights.')
    parser.add_argument('--ir_file', default='./2dir.npz',
                        help='NPZ with arr_i spectra already prepared as 224 x 224 matrices. Numeric i defines time order.')
    parser.add_argument('--ss_content_file', default='./ss_content.csv',
                        help='Headerless CSV: identifier, helix, strand, coil. arr_i uses row i; values are not rescaled.')
    parser.add_argument('--label_units', choices=('percent', 'fraction'), default='percent',
                        help='Metadata only; labels and predictions retain their input units, without conversion.')
    parser.add_argument('--num_workers', type=int, default=0, help='0 is portable; worker processes are optional.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', default=None,
                        help='New or empty run directory. Default: runs/2dir_<timestamp>.')
    return parser


def configure_args(args):
    fine_tuning = args.mode == 'finetune'
    if args.epochs is None:
        args.epochs = 40 if fine_tuning else 100
    if args.batch_size is None:
        args.batch_size = 32 if fine_tuning else 256
    if args.train_size is None:
        args.train_size = 0.9 if fine_tuning else 0.8
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError('epochs and batch_size must be positive; num_workers must be nonnegative.')
    if not 0 < args.train_size < 1 or not 0 < args.fine_tune_fraction < 1:
        raise ValueError('train_size and fine_tune_fraction must lie strictly between 0 and 1.')
    if args.lr <= 0 or args.weight_decay < 0 or not 0 <= args.warmup_ratio < 1:
        raise ValueError('lr must be positive, weight_decay nonnegative, and warmup_ratio in [0, 1).')
    if args.train_samples is not None and args.train_samples < 1:
        raise ValueError('train_samples must be positive.')
    if args.from_scratch and args.weights:
        raise ValueError('--from_scratch cannot be combined with --weights.')
    if fine_tuning and not args.weights and not args.from_scratch:
        raise ValueError('Fine-tuning requires --weights; use --from_scratch for the random-initialization baseline.')
    if args.output_dir is None:
        args.output_dir = str(Path('runs') / datetime.now().strftime('2dir_%Y%m%d_%H%M%S_%f'))
    return args


def write_json(path, value):
    with Path(path).open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main(args):
    args = configure_args(args)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    train_loader, val_loader, test_loader = setup_dataloaders(args)
    tb_writer, model_save_path, epoch_data_path = setup_logging(args.output_dir)
    best_path = model_save_path / 'model_best_val_loss.pth'
    min_val_loss = float('inf')
    history = []
    metrics = {}
    best_epoch = None

    try:
        model, optimizer, scheduler = initialize_model(args, device, len(train_loader))
        args.legacy_residual = model.legacy_residual
        run_config = dict(vars(args))
        run_config.pop('split_indices', None)
        run_config['resolved_device'] = str(device)
        run_config['spectral_window_cm_inverse'] = [1575, 1725]
        run_config['input_shape'] = [1, 224, 224]
        run_config['label_order'] = ['helix', 'strand', 'coil']
        split_indices = args.split_indices
        write_json(Path(args.output_dir) / 'config.json', run_config)
        write_json(Path(args.output_dir) / 'split_indices.json', {
            'indices': split_indices,
            'sample_ids': {
                name: [train_loader.dataset.dataset.img_names[i] for i in indices]
                for name, indices in split_indices.items()
            },
        })
        print(f'Mode: {args.mode}; device: {device}; output: {args.output_dir}')
        print(f'Samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, '
              f'test={len(test_loader.dataset) if test_loader is not None else 0}')

        for epoch in range(args.epochs):
            train_loss, train_data = train_one_epoch(
                model, train_loader, optimizer, scheduler, device, tb_writer, epoch,
            )
            val_loss, val_data = validate_one_epoch(model, val_loader, device, tb_writer, epoch)
            history.append({
                'epoch': epoch + 1, 'train_mse': train_loss, 'val_mse': val_loss,
                'lr_after_epoch': optimizer.param_groups[0]['lr'],
            })
            print(f'Epoch {epoch + 1}/{args.epochs}: train MSE={train_loss:.6g}, val MSE={val_loss:.6g}')
            if val_loss < min_val_loss:
                save_epoch_data(epoch, train_data, val_data, epoch_data_path, min_val_loss, val_loss)
                min_val_loss = val_loss
                best_epoch = epoch + 1
                checkpoint = {
                    'format_version': 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': best_epoch,
                    'best_val_loss': min_val_loss,
                    'config': run_config,
                    'split_indices': split_indices,
                }
                torch.save(checkpoint, best_path)
                # These training predictions were collected while the model was updating;
                # validation predictions all use the selected epoch's fixed model.
                save_predictions(Path(args.output_dir) / 'train_predictions_best_epoch.csv',
                                 train_data['images'], train_data['outputs'], train_data['labels'])
                save_predictions(Path(args.output_dir) / 'val_predictions_best.csv',
                                 val_data['images'], val_data['outputs'], val_data['labels'])
                metrics['validation'] = regression_metrics(val_data['labels'], val_data['outputs'])
                print(f'Saved best checkpoint: {best_path}')
            write_json(Path(args.output_dir) / 'history.json', history)

        # Select the model using validation only; evaluate the untouched test split once.
        if test_loader is not None:
            load_model_weights(model, best_path, device, args.legacy_residual)
            _, test_data = validate_one_epoch(model, test_loader, device, tb_writer, args.epochs, tag='Test')
            metrics['test'] = regression_metrics(test_data['labels'], test_data['outputs'])
            save_predictions(Path(args.output_dir) / 'test_predictions.csv',
                             test_data['images'], test_data['outputs'], test_data['labels'])
        metrics.update({'best_epoch': best_epoch, 'best_val_mse': min_val_loss,
                        'label_units': args.label_units})
        write_json(Path(args.output_dir) / 'metrics.json', metrics)
        print(f'Training completed. Best epoch: {best_epoch}; checkpoint: {best_path}')
        return best_path
    finally:
        tb_writer.close()


if __name__ == '__main__':
    parser = build_parser()
    parsed_args = parser.parse_args()
    try:
        main(parsed_args)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f'Error: {exc}\n')
