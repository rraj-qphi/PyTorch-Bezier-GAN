
## Train step function

import torch
import torch.nn as nn
#from typing import tuple

def train_step(latent_dim: int,
               noise_dim: int,
               model_D: torch.nn.Module,
               model_G: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               optim_D: torch.optim.Optimizer,
               optim_G: torch.optim.Optimizer,
               device: torch.device) -> tuple[float, float]:
    """
    Trains the discriminator and generator for one epoch.
    Returns the average discriminator loss and generator loss for the epoch.

    Args:
        model_D (torch.nn.Module): Discriminator model
        model_G (torch.nn.Module): Fake generator model
        dataloader (torch.utils.data.DataLoader): Data loader for the training data
        loss_fn (torch.nn.Module): Loss fn to train Discriminator and generator.
        optim_D (torch.optim.optimizer): Discriminator optimizer
        optim_G (torch.optim.optimizer): Generator optimizer
        device (torch.device): Device on which training to perform. Defaults to torch.device('cpu')

    Returns:
        List[float, float]: Returns the average discriminator loss and generator loss for the epoch.
    """

    # Put the discriminator and generator model in train mode
    model_D.train()
    model_G.train()

    # Setup discriminator and generator losses
    disc_loss, gen_loss = 0, 0

    # Loop through dataloader data batches
    for i, data in enumerate(data_loader):
        
        # send data to target device
        real_data = data.to(device) # [batch_size, 192, 2]
        real_data = real_data.unsqueeze(1) # [batch_size, 1, 192, 2]
        #print(f"real_data shape is {real_data.shape}")

        # batch size
        batch_size = real_data.size(0)

        # Create data -> create label as 1
        real_labels = torch.ones(batch_size, 1).to(device)

        # Sample latent space and noise
        #y_latent = torch.FloatTensor(batch_size, latent_dim).to(device)
        #noise = torch.FloatTensor(batch_size, noise_dim).to(device)
        c = torch.randn(batch_size, latent_dim).to(device)
        z = torch.randn(batch_size, noise_dim).to(device)

        # Generate fake airfoils
        fake_airfoils, _, _, _, _ = model_G(c, z)
        print(f"fake_airfoils shape is {fake_airfoils.shape}")
        #print(f"\n fake_airfoils device is {fake_airfoils.device}")
        fake_labels = torch.zeros(batch_size, 1).to(device)
        print(f"fake_labels shape is {fake_labels.shape}")

        #----------------------------------------------
        # Train discriminator
        #----------------------------------------------
        #model_D.train() # put model in train mode
        optim_D.zero_grad() # optimizer zero grad
        # forward pass
        d_real, _ = model_D(real_data)#.view(-1)
        d_loss_real = loss_fn(d_real, real_labels)

        fake_output, _ = model_D(fake_airfoils.detach())
        d_loss_fake = loss_fn(fake_output, fake_labels)

        # backward pass
        d_loss = (d_loss_real + d_loss_fake) / 2
        d_loss.backward()
        optim_D.step()
        #--------------------------------------------

        # Train generator
        #--------------------------------------------
        #model_G.train() # put model in train mode
        optim_G.zero_grad() # optimizer zero grad

        # forward pass
        d_fake, _ = model_D(fake_airfoils.detach())
        g_loss = loss_fn(d_fake, real_labels)

        # backward pass
        g_loss.backward()
        optim_G.step()
        #--------------------------------------------

        # add losses to running totals
        disc_loss += d_loss.item()
        gen_loss += g_loss.item()
        #d_fake, q_fake_train = model_D(x_fake_train)

        #d_loss_real = loss_fn(d_real, torch.ones_like(d_real))
        #d_loss_fake = loss_fn(d_fake, torch.zeros_like(d_fake))

        # generator forward pass and loss
        #g_loss = loss_fn(d_fake, torch.ones_like(d_fake))

        return (d_loss, g_loss)

# Trainign loop 
import torch
import torch.nn as nn
from typing import Dict, List

from tqdm.auto import tqdm

def train(latent_dim: int,
          noise_dim: int,
          model_D: torch.nn.Module,
          model_G: torch.nn.Module,
          data_loader: torch.utils.data.DataLoader,
          optim_D: torch.optim.Optimizer,
          optim_G: torch.optim.Optimizer,
          loss_fn: torch.nn.Module=nn.BCEWithLogitsLoss(),
          device: torch.device=torch.device('cpu'),
          epochs: int=10) -> Dict[str, List[float]]:
    """Train function to train a Bezier GAN to generate fake Airfoils

    Args:
        model_D (torch.nn.Module): Discriminator model to train the discriminator
        model_G (torch.nn.Module): Generator model to train the generator
        data_loader (torch.utils.data.DataLoader): Data loader for the training data
        optim_D (torch.optim.optimizer): Discriminator optimizer
        optim_G (torch.optim.optimizer): Generator optimizer
        loss_fn (torch.nn.Module, optional): Loss fn to train Discriminator and generator.
          Defaults to nn.BCEWithLogitsLoss().
        device (torch.device, optional): Device on which training to perform. Defaults to torch.device('cpu').
        epochs (int, optional): number of epochs over the whole training set. Defaults to NUM_EPOCHS.

    Returns:
        Dict[str, List[float]]: Returns a dictionary containing the loss values of discriminator
        and generator after each epoch.
    """
    # Create empty results dictionary
    results = {"D_loss": [],
               "G_loss": []}
    
    # Loop through training steps for given number of epochs
    for epoch in tqdm(range(epochs)):
        D_loss, G_loss = train_step(latent_dim=latent_dim,
                                    noise_dim=noise_dim,
                                    model_D=model_D, 
                                    model_G=model_G, 
                                    data_loader=data_loader, 
                                    optim_D=optim_D, 
                                    optim_G=optim_G, 
                                    loss_fn=loss_fn, 
                                    device=device)

        # Append to results
        results["D_loss"].append(D_loss)
        results["G_loss"].append(G_loss)

        # Print the loss values
        print(f"Epoch {epoch+1}/{epochs}, D_loss: {D_loss:.4f}, G_loss: {G_loss:.4f}")

    # return the filled results at the end of epochs
    return results
