# Create a class for custom dataset:

import torch
from torch.utils.data import Dataset
import numpy as np
import os

class Airfoil(Dataset):
    def __init__(self, 
                 data_dir: str,
                 file_name: str) -> None:
        """Initialize the dataset with a NumPy array.

        Args:
            data_dir (str): Dirctory containing the input data as an ndarray
            file_name (str): Nmae of the .npy file containing the data
        """
        file_path = os.path.join(data_dir, file_name) # Full path to the data file
        self.data = torch.from_numpy(np.load(file_path)).float() # Convert to pytorch tensor

    def __len__(self) -> int:
        """
        Return the total number of samples in the dataset.
        """
        return len(self.data)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Return a single sample from the dataset.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            torch.Tensor: The sample at the specified index.
        """
        # Convert idx to list of indices for torch tensor indexing
        if torch.is_tensor(idx):
            idx = idx.tolist()

        idx = [idx]
        return self.data[idx].squeeze()
