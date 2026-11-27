import numpy as np
import torch


def train_one_epoch(model, train_loader, optimizer, scheduler, device, tb_writer, epoch):
    model.train()
    total_loss = 0.0
    sample_count = 0
    train_data = {'images': [], 'labels': [], 'outputs': []}
    criterion = torch.nn.MSELoss()

    for batch_idx, (inputs, labels, img_names) in enumerate(train_loader):
        inputs = inputs.to(device=device, dtype=torch.float32)
        labels = labels.to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss; check the spectra and label scale.')
        loss.backward()
        if tb_writer is not None:
            global_step = epoch * len(train_loader) + batch_idx
            tb_writer.add_scalar('Train/LearningRate', optimizer.param_groups[0]['lr'], global_step)
        optimizer.step()
        scheduler.step()

        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        sample_count += batch_size
        train_data['images'].extend(img_names)
        train_data['labels'].append(labels.detach().cpu().numpy())
        train_data['outputs'].append(outputs.detach().cpu().numpy())

    if sample_count == 0:
        raise ValueError('The training loader is empty.')
    train_loss = total_loss / sample_count
    train_data['labels'] = np.concatenate(train_data['labels'], axis=0)
    train_data['outputs'] = np.concatenate(train_data['outputs'], axis=0)
    if tb_writer is not None:
        tb_writer.add_scalar('Train/Loss', train_loss, epoch)
    return train_loss, train_data
