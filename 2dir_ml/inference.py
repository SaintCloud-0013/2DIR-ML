import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datamodules.my_dataset import MyDataSet
from modules.model import vit_2dir
from utils.metrics import regression_metrics, save_predictions
from utils.runtime import load_model_weights, resolve_device


def main(args):
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative.")
    if Path(args.output).suffix.lower() != ".csv":
        raise ValueError("--output must end in .csv; a matching .json stores metadata.")
    device = resolve_device(args.device)
    dataset = MyDataSet(args.ir_file, args.ss_content_file)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    model = vit_2dir(num_ss=3, has_logits=False)
    checkpoint = load_model_weights(model, args.weights, device, args.legacy_residual)
    model.eval()
    names, predictions, labels = [], [], []
    with torch.inference_mode():
        for inputs, targets, sample_ids in loader:
            outputs = model(inputs.to(device)).cpu().numpy()
            predictions.append(outputs)
            names.extend(sample_ids)
            if args.ss_content_file:
                labels.append(targets.numpy())
    predictions = np.concatenate(predictions, axis=0)
    targets = np.concatenate(labels, axis=0) if labels else None
    output = save_predictions(args.output, names, predictions, targets)
    metadata = {
        "weights": str(Path(args.weights).resolve()),
        "ir_file": str(Path(args.ir_file).resolve()),
        "n_samples": len(names),
        "legacy_residual": model.legacy_residual,
        "units": "same as training labels; no rescaling applied",
        "label_units": checkpoint.get("config", {}).get("label_units", "unspecified"),
        "evaluation_scope": "all supplied input samples",
    }
    if targets is not None:
        metadata["metrics"] = regression_metrics(targets, predictions)
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(names)} predictions to {output} (device: {device}).")
    print(f"Saved run metadata{' and metrics' if targets is not None else ''} to {metadata_path}.")
    return metadata


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="Plain state_dict or new training checkpoint.")
    parser.add_argument("--ir_file", required=True, help="Preprocessed spectra NPZ file.")
    parser.add_argument("--ss_content_file", default=None, help="Optional headerless ground-truth CSV.")
    parser.add_argument("--output", "--output_file", default="predictions.csv", help="Output CSV path.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0 or mps.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--legacy_residual", action=argparse.BooleanOptionalAction, default=None,
                        help="Reproduce the original incorrect residual for old weights; "
                             "otherwise use checkpoint metadata or corrected residuals.")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
