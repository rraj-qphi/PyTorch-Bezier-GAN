import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from timeit import default_timer as timer
import os

from bezierGan.gan import *
from bezierGan.train import *
from utils import *
from plot_samples import *
from data_setup import create_dataloader
from utils import training_time
#import Airfoil


if __name__ == "__main__":

    # set the environment variable to enable expandable segments
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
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
    set_seeds()

    # Hyperparameters
    LATENT_DIM = 4
    NOISE_DIM = 10
    N_POINTS = 192
    BEZIER_DEGREE = 31
    BATCH_SIZE = 64
    LR = 0.0001

    # create training dataloader
    data_loader, X_shape = create_dataloader(data_dir='data', 
                                             file_name='airfoil_interp.npy',
                                             batch_size=BATCH_SIZE)

    #len(data_loader), type(X_shape)

    device = device_setup()
    print(f"Device is {device}")

    #generator model
    model_G = Generator().to(device)
    #discriminator model
    model_D = Discriminator().to(device)

    # Set number of epochs
    NUM_EPOCHS = 10

    # Set loss functions
    loss_fn = nn.BCEWithLogitsLoss()

    #optimizers
    optim_D = torch.optim.Adam(params=model_D.parameters(),
                               lr=LR,
                               betas=(0.5, 0.999))
    optim_G = torch.optim.Adam(params=model_G.parameters(),
                               lr=LR,
                               betas=(0.5, 0.999))
    
    #print("---------Printing shape of data loader----------------")
    #print((next(iter(data_loader))).shape)
    # # Hyperparameters
    # latent_dim = 4
    # noise_dim = 10
    # n_points = 192
    # bezier_degree = 31
    # batch_size = 64
    # lr = 0.0002

    gan_trainer = GANtrainer(latent_dim=LATENT_DIM,
                            noise_dim=NOISE_DIM,
                            bound=(0.0, 1.0),
                            model_D=model_D, 
                            model_G=model_G,
                            data_loader=data_loader,
                            optim_D=optim_D,
                            optim_G=optim_G,
                            loss_fn=loss_fn,
                            device=device)

    start = timer()
    Model_1_Results = gan_trainer.train(epochs=NUM_EPOCHS)
    end = timer()

    # Training time
    training_time(start, end, device)
    #print(f"Total training time is on {device} is {training_time(start, end, device): .3f} seconds.")

    # Plot synthesized shapes:
    print("Plotting synthesized shapes.......")
    #X = gan_trainer.synthesize(latent=LATENT_DIM,
    #                           noise=NOISE_DIM)
    
    #plot_samples(latent_dim=LATENT_DIM,
    #             noise_dim=NOISE_DIM,
    #             gen_func=gan_trainer.)
    plot_synthesized_Airfoils()
