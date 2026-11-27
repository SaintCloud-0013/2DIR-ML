import numpy as np
import torch


def validate_one_epoch(model, val_loader, device, tb_writer=None, epoch=0, tag='Val'):
    model.eval()
    total_loss = 0.0
    sample_count = 0
    val_data = {'images': [], 'labels': [], 'outputs': []}
    criterion = torch.nn.MSELoss()

    with torch.no_grad():
        for inputs, labels, img_names in val_loader:
            inputs = inputs.to(device=device, dtype=torch.float32)
            labels = labels.to(device=device, dtype=torch.float32)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite evaluation loss; check inputs and model weights.')
            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            sample_count += batch_size
            val_data['images'].extend(img_names)
            val_data['labels'].append(labels.cpu().numpy())
            val_data['outputs'].append(outputs.cpu().numpy())

    if sample_count == 0:
        raise ValueError('The evaluation loader is empty.')
    val_loss = total_loss / sample_count
    val_data['labels'] = np.concatenate(val_data['labels'], axis=0)
    val_data['outputs'] = np.concatenate(val_data['outputs'], axis=0)
    if tb_writer is not None:
        tb_writer.add_scalar(f'{tag}/Loss', val_loss, epoch)
    return val_loss, val_data
