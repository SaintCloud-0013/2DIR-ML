import pickle
from pathlib import Path

from tensorboardX import SummaryWriter


def setup_logging(output_dir):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f'Output directory is not empty: {output_dir}. Use a new --output_dir to preserve existing results.'
        )
    log_dir = output_dir / 'logs'
    model_save_path = output_dir / 'weights'
    epoch_data_path = output_dir / 'epoch_raw_data'
    for path in (log_dir, model_save_path, epoch_data_path):
        path.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(str(log_dir)), model_save_path, epoch_data_path


def save_epoch_data(epoch, train_data, val_data, epoch_data_path, min_val_loss, current_val_loss):
    """Keep the data from the best epoch without accumulating duplicate large files."""
    if current_val_loss < min_val_loss:
        for name, data in (('train', train_data), ('val', val_data)):
            path = Path(epoch_data_path) / f'{name}_data_best.pickle'
            with path.open('wb') as stream:
                pickle.dump({'epoch': epoch + 1, **data}, stream, protocol=pickle.HIGHEST_PROTOCOL)
