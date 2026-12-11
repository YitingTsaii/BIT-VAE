import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import yaml

with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

BATCH_SIZE = config['training']['batch_size']

def data_loader_bij(ntip, batch_size=BATCH_SIZE, data_fraction=1.0):
    """
    Load train/val/test dataloaders.

    Args:
        ntip: dataset identifier
        batch_size: batch size
        data_fraction: fraction of data to use (0 < fraction <= 1)

    Returns:
        train_loader, val_loader, test_loader, input_dim
    """

    path = f"data/ntip{ntip}/"
    modes = ['train', 'val', 'test']
    loaders = []

    for mode in modes:
        # Load CSVs
        features_df = pd.read_csv(f"{path}bij_{mode}.csv")
        labels_df = pd.read_csv(f"{path}beta_{mode}.csv")

        # Keep only a fraction of the data
        n_samples = int(len(features_df) * data_fraction)

        features_df = features_df.iloc[:n_samples]
        labels_df = labels_df.iloc[:n_samples]

        # Capture input_dim from the training features dataframe columns
        if mode == 'train':
            input_dim = features_df.shape[1]
        
        # Convert to Tensors
        features_ts = torch.tensor(features_df.values, dtype=torch.float32)
        labels_ts = torch.tensor(labels_df.values, dtype=torch.float32)
        
        # Create Dataset
        dataset = TensorDataset(features_ts, labels_ts)
        
        # Create Loader (Shuffle only if it's the train split)
        is_train = (mode == 'train')
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=is_train)
        
        loaders.append(loader)

    return loaders[0], loaders[1], loaders[2], input_dim  # Returns [train_loader, val_loader, test_loader, input_dim]



def data_loader_bij_per_beta(ntip, beta_value, batch_size=BATCH_SIZE, data_fraction=1.0):
    """
    Load train/val/test dataloaders for a single beta value.

    Args:
        ntip: dataset identifier
        beta_value: the beta value to filter on, e.g. -0.9, -0.7, -0.5, 0, 100
        batch_size: batch size
        data_fraction: fraction of data to use (0 < fraction <= 1)

    Returns:
        train_loader, val_loader, test_loader, input_dim
    """
    beta_folder_map = {
        -0.9: "beta09",
        -0.7: "beta07",
        -0.5: "beta05",
        0: "beta0",
        100: "beta100",
    }

    if beta_value not in beta_folder_map:
        raise ValueError(f"Unsupported beta_value={beta_value}. Expected one of {sorted(beta_folder_map)}.")

    path = f"data/ntip{ntip}_{beta_folder_map[beta_value]}/"
    modes = ['train', 'val', 'test']
    loaders = []

    for mode in modes:
        features_df = pd.read_csv(f"{path}bij_{mode}.csv")

        n_samples = int(len(features_df) * data_fraction)
        features_df = features_df.iloc[:n_samples]

        if mode == 'train':
            input_dim = features_df.shape[1]

        features_ts = torch.tensor(features_df.values, dtype=torch.float32)
        labels_ts = torch.full((len(features_df), 1), float(beta_value), dtype=torch.float32)

        dataset = TensorDataset(features_ts, labels_ts)
        is_train = (mode == 'train')
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=is_train)
        loaders.append(loader)

    return loaders[0], loaders[1], loaders[2], input_dim


def data_loader_Fij(ntip, batch_size=BATCH_SIZE, data_fraction=1.0):
    path = f"data/ntip{ntip}/"
    modes = ['train', 'val', 'test']
    loaders = []

    for mode in modes:
        # Load CSVs
        features_df = pd.read_csv(f"{path}Fij_{mode}.csv")
        labels_df = pd.read_csv(f"{path}beta_{mode}.csv")

        # Keep only a fraction of the data
        n_samples = int(len(features_df) * data_fraction)

        features_df = features_df.iloc[:n_samples]
        labels_df = labels_df.iloc[:n_samples]

        # Capture input_dim from the training features dataframe columns
        if mode == 'train':
            input_dim = features_df.shape[1]
        
        # Convert to Tensors
        features_ts = torch.tensor(features_df.values, dtype=torch.float32)
        labels_ts = torch.tensor(labels_df.values, dtype=torch.float32)

        # Apply Normalization (divide by ntip)
        features_ts /= ntip

        # Create Dataset
        dataset = TensorDataset(features_ts, labels_ts)
        
        # Create Loader (Shuffle only if it's the train split)
        is_train = (mode == 'train')
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=is_train)
        
        loaders.append(loader)

    return loaders[0], loaders[1], loaders[2], input_dim  # Returns [train_loader, val_loader, test_loader, input_dim]