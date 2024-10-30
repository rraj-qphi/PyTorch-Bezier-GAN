# Create a class for custom dataset:

import torch
from torch.utils.data import Dataset
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib import cm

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
        self.data = np.load(file_path) # load the data directly here 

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
    
        return torch.tensor(self.data[idx], dtype=torch.float32)
    
    def plot_airfoils(self) -> None:
        """
        Plot random samples in the dataset
        """
        num_samples = 36
        
