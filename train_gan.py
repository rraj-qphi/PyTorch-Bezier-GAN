import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from bezierGan.gan import *
from utils import *
from plot_samples import *
from data_setup import create_dataloader
#import Airfoil


if __name__ == "__main__":
    
    # load data
    #data_fname = './data/airfoil_interp.npy'
    #X = np.load(data_fname)

    # Visualize the data
    #print("Plotting training samples.......")
    #samples = X[np.random.choice(range(X.shape[0]), size=36)]
    # to plot just 1 sample
    #samples = X[np.random.choice(range(X.shape[0]), size=1)]

    # #plot_samples(Z=None,
    #              X=samples,
    #              scale=1.0,
    #              points_per_axis=None,
    #              scatter=False,
    #              symm_axis=None,
    #              lw=1.2,
    #              alpha=0.7,
    #              c='k',
    #              fname='./data/samples')
    #print("Training samples plotted as svg.......")

    # create training dataloader
    data_loader, X_shape = create_dataloader(data_dir='data', 
                                             file_name='airfoil_interp.npy')

    #len(data_loader), type(X_shape)

    #device = device_setup()

    #generator model
    #model_G = Generator().to(device)

    #discriminator model
    #model_D = Discriminator().to(device)

    # Set number of epochs
    #NUM_EPOCHS = 10

    # Set loss functions
    #loss_fn = nn.BCEWithLogitsLoss()

    #optimizers
    # optim_D = torch.optim.Adam(params=model_D.parameters(),
    #                            lr=0.0001,
    #                            betas=(0.5, 0.999))
    # optim_G = torch.optim.Adam(params=model_G.parameters(),
    #                            lr=0.0001,
    #                            betas=(0.5, 0.999))
    
    # print("---------Printing shape of data loader----------------")
    # print((next(iter(data_loader))).shape)