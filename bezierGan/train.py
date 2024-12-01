
## Train step function

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from typing import Dict, List, Tuple
from tqdm.auto import tqdm
#from typing import tuple

import os

class GANtrainer:
    def __init__(self,
                 latent_dim: int,
                 noise_dim: int,
                 bound: Tuple,
                 model_D: torch.nn.Module,
                 model_G: torch.nn.Module,
                 data_loader: torch.utils.data.DataLoader,
                 loss_fn: torch.nn.Module,
                 optim_D: torch.optim.Optimizer,
                 optim_G: torch.optim.Optimizer,
                 device: torch.device) -> None:
        """
        Args:
            latent_dim (int): Dimension of the latent space
            noise_dim (int): Dimension of the noise vector
            model_D (torch.nn.Module): Discriminator model
            model_G (torch.nn.Module): Fake generator model
            dataloader (torch.utils.data.DataLoader): Data loader for the training data
            loss_fn (torch.nn.Module): Loss fn to train Discriminator and generator.
            optim_D (torch.optim.optimizer): Discriminator optimizer
            optim_G (torch.optim.optimizer): Generator optimizer
            device (torch.device): Device on which training to perform. Defaults to torch.device('cpu')
        """
        self.latent_dim = latent_dim
        self.noise_dim = noise_dim
        self.bound = bound
        self.model_D = model_D
        self.model_G = model_G
        self.data_loader = data_loader
        self.loss_fn = loss_fn
        self.optim_D = optim_D
        self.optim_G = optim_G
        self.device = device

        # Send model to device
        self.model_D.to(self.device)
        self.model_G.to(self.device)

        # Initialize loss function
        self.loss_fn.to(self.device)

    def train_step(self,
                   writer: torch.utils.tensorboard.SummaryWriter,
                   global_step: int=1) -> tuple[float, float]:
        """
        Trains the discriminator and generator for one epoch.

        Returns:
            List[float, float]: Returns the average discriminator loss and generator loss for the epoch.
        """

        # Put the discriminator and generator model in train mode
        self.model_D.train()
        self.model_G.train()

        # EPSILON: a small constant to avoid devision by 0
        EPSILON = 1e-8

        # Setup discriminator and generator losses
        disc_loss, gen_loss = 0, 0

        # Loop through dataloader data batches
        for data in self.data_loader:
            
            # # send data to target device
            # real_data = data.to(self.device) # [batch_size, 192, 2]
            # real_data = real_data.unsqueeze(1) # [batch_size, 1, 192, 2]
            # #print(f"real_data shape is {real_data.shape}")

            # # batch size
            # batch_size = real_data.size(0)

            # # Create data -> create label as 1
            # real_labels = torch.ones(batch_size, 1).to(self.device)

            # # Sample latent space and noise
            # #y_latent = torch.FloatTensor(batch_size, latent_dim).to(device)
            # #noise = torch.FloatTensor(batch_size, noise_dim).to(device)
            # c = torch.randn(batch_size, self.latent_dim).to(self.device)
            # z = torch.randn(batch_size, self.noise_dim).to(self.device)

            # # Generate fake airfoils
            # fake_airfoils, _, _, _, _ = self.model_G(c, z)
            # #print(f"fake_airfoils shape is {fake_airfoils.shape}")
            # #print(f"\n fake_airfoils device is {fake_airfoils.device}")
            # fake_labels = torch.zeros(batch_size, 1).to(self.device)
            # #print(f"fake_labels shape is {fake_labels.shape}")

            # #----------------------------------------------
            # # Train discriminator
            # #----------------------------------------------
            # #model_D.train() # put model in train mode
            # self.optim_D.zero_grad() # optimizer zero grad
            # # forward pass
            # d_real, _ = self.model_D(real_data)#.view(-1)
            # d_loss_real = self.loss_fn(d_real, real_labels)

            # fake_output, _ = self.model_D(fake_airfoils.detach())
            # d_loss_fake = self.loss_fn(fake_output, fake_labels)

            # # backward pass
            # d_loss = (d_loss_real + d_loss_fake) / 2
            # d_loss.backward()
            # self.optim_D.step()
            # #--------------------------------------------

            # # Train generator
            # #--------------------------------------------
            # #model_G.train() # put model in train mode
            # self.optim_G.zero_grad() # optimizer zero grad

            # # forward pass
            # d_fake, _ = self.model_D(fake_airfoils.detach())
            # g_loss = self.loss_fn(d_fake, real_labels)

            # # backward pass
            # g_loss.backward()
            # self.optim_G.step()
            # #--------------------------------------------

            # # add losses to running totals
            # disc_loss += d_loss.item()
            # gen_loss += g_loss.item()
            # #d_fake, q_fake_train = model_D(x_fake_train)

            # #d_loss_real = loss_fn(d_real, torch.ones_like(d_real))
            # #d_loss_fake = loss_fn(d_fake, torch.zeros_like(d_fake))

            # # generator forward pass and loss
            # #g_loss = loss_fn(d_fake, torch.ones_like(d_fake))

            # return (d_loss, g_loss)
            #------------------------------------------------------#
            #### New code according to beziergan
            #-------------------------------------------------------#
            # send data to target device
            real_data = data.to(self.device) # [batch_size, 192, 2]
            real_data = real_data.unsqueeze(1) # [batch_size, 1, 192, 2]
            #print(f"real_data shape is {real_data.shape}")

            # batch size
            batch_size = real_data.size(0)
            #Prepare real and fake data
            real_labels = torch.ones(batch_size, 1).to(self.device)
            fake_labels = torch.zeros(batch_size, 1).to(self.device)
            #print(f"fake label shape of {fake_labels.shape}")
            # y_latent is latent code: it ensures evenly explored training phase
            y_latent = torch.FloatTensor(batch_size, self.latent_dim).uniform_(*self.bound).to(self.device)
            #print(f"y_latent shape is {y_latent.shape}")
            #y_latent = y_latent.unsqueeze(1).expand(-1, 2, -1)
            #print(f"y_latent_new shape is {y_latent.shape}")
            # noise : random noise, sampled from Gaussian distri. with mean 0 and std 0.5
            noise = torch.FloatTensor(batch_size, self.noise_dim).normal_(0, 0.5).to(self.device)
            #print(f"noise shape is {noise.shape}")
            # Generate fake airfoils
            fake_airfoils, cp, w, ub, db = self.model_G(y_latent, noise)

            # Train discriminator
            self.optim_D.zero_grad()
            d_real, _ = self.model_D(real_data)
            #print(f"d_real shape is {d_real.shape}")
            d_fake, q_fake = self.model_D(fake_airfoils.detach())
            #print(f"d_fake shape is {d_fake.shape}")
            #print(f"q_fake shape is {q_fake.shape}")
            d_loss_real = self.loss_fn(d_real, real_labels)
            d_loss_fake = self.loss_fn(d_fake, fake_labels)

            y_latent_expanded = y_latent.unsqueeze(1).expand(-1, 2, -1)
            q_loss = self.loss_fn(q_fake, y_latent_expanded)
            d_loss = d_loss_real + d_loss_fake + q_loss
            d_loss.backward()
            self.optim_D.step()

            # Train Generator
            self.optim_G.zero_grad()
            d_fake, q_fake = self.model_D(fake_airfoils)
            g_loss = self.loss_fn(d_fake, real_labels)

            # Regularization losses
            r_w_loss = torch.mean(w[:, 1:-1])
            cp_dist = torch.norm(cp[:, 1:] - cp[:, :-1], dim=-1)
            r_cp_loss = torch.mean(cp_dist)
            r_cp_loss1 = torch.max(cp_dist)
            ends = cp[:, 0] - cp[:, -1]
            r_ends_loss = torch.norm(ends, dim=-1) + torch.clamp(-10 * ends[:, 1], min=0)
            r_db_loss = torch.mean(db * torch.log(db + 1e-8))
            r_loss = r_w_loss + r_cp_loss + 0 * r_cp_loss1 + r_ends_loss + 0 * r_db_loss

            # gaussian loss for Q (for generator update)
            q_mean = q_fake[:, 0, :]
            q_logstd = q_fake[:, 1, :]
            epsilon = (y_latent - q_mean) / (torch.exp(q_logstd) + EPSILON)
            q_loss = q_logstd + 0.5 * torch.square(epsilon)
            q_loss = torch.mean(q_loss)

            g_total_loss = g_loss + 10 * r_loss + q_loss
            g_total_loss.mean().backward()  # .mean() reduces loss to scalar 
            self.optim_G.step()

            # Write the informations to TEnsorbaord summarywriter
            writer.add_scalar('D_loss_for_real', d_loss_real.item(), global_step=global_step)
            writer.add_scalar('D_loss_for_fake', d_loss_fake.item(), global_step=global_step)
            writer.add_scalar('G_loss', g_loss.item(), global_step=global_step)
            writer.add_scalar('Q_loss', q_loss.item(), global_step=global_step)
            writer.add_scalar('R_loss', r_loss.mean().item(), global_step=global_step)


            # Add the running losses to the total losses
            disc_loss += d_loss.item()
            gen_loss += g_total_loss.mean().item()

        return (disc_loss, gen_loss)


    # Training loop 
    def train(self,
              epochs: int=10,
              save_interval: int=0,
              directory: str='.') -> Dict[str, List[float]]:
        """Train function to train a Bezier GAN to generate fake Airfoils

        Args:
            epochs (int, optional): number of epochs over the whole training set. Defaults to NUM_EPOCHS.

        Returns:
            Dict[str, List[float]]: Returns a dictionary containing the loss values of discriminator
            and generator after each epoch.
        """
        # Create empty results dictionary
        results = {"D_loss": [],
                "G_loss": []}
        
        # global step counter
        global_step = 0

        # Tensorboard Summarywriter for progress visualization 
        writer = SummaryWriter(f"{directory}/logs")
        
        # Loop through training steps for given number of epochs
        for epoch in tqdm(range(epochs)):
            # Increment global step
            global_step += 1
            D_loss, G_loss = self.train_step(writer=writer,
                                             global_step=global_step)

            # Append to results
            results["D_loss"].append(D_loss)
            results["G_loss"].append(G_loss)

            # Print the loss values every 5th step
            if global_step % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs}, D_loss: {D_loss:.4f}, G_loss: {G_loss:.4f}")
            #print(f"Epoch {epoch+1}/{epochs}, D_loss: {D_loss:.4f}, G_loss: {G_loss:.4f}")

            # Save intervals for models
            if save_interval > 0 and (epoch + 1) % save_interval == 0:
                self.save_model(filename=f"model_epoch_{epoch+1}.pth")
                #print(f"Model saved in path: {directory}/model_epoch_{epoch+1}.pth")

        
        # Save the final model
        #self.save_model(path=f"{directory}/model_final.pth")
        #print(f"Final model saved in path: {directory}/model_path")

        # close the writer
        writer.close()

        # return the filled results at the end of epochs
        return results


    # Save the model
    def save_model(self,
                   filename: str) -> None:
        """Save the current model as the given file name

        Args:
            filename (str, optional): filename to save the model. 
        """
        # Create the path for to save model
        save_dir = "model_save"

        # check if the directory exists if not create it
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            print(f"Created directory: {save_dir}")
        else:
            print(f"Directory already exists: {save_dir}")

        # Create the full path to the model file
        full_path = os.path.join(save_dir, filename)

        torch.save({
            'model_D_state_dict': self.model_D.state_dict(),
            'model_G_state_dict': self.model_G.state_dict(),
            'optim_D_state_dict': self.optim_D.state_dict(),
            'optim_G_state_dict': self.optim_G.state_dict(),
        }, full_path)

        print(f"Model saved to: {full_path}")

    def synthesize(self,
                    latent: torch.Tensor,
                    noise: torch.Tensor=None,
                    return_cp: bool=False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Synthesize shapes from the given latent code

        Args:
            latent (torch.Tensor): latent code to generate shapes
            noise (torch.Tensor, optional): noise to generate shapes. Defaults to None.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Returns the generated shapes, control points and weights.
        """
        # set generator to evaluation mode
        self.model_G.eval()

        # Disable gradient computation
        with torch.inference_mode():
            if isinstance(latent, int):
                N = latent
                latent = torch.FloatTensor(N, self.latent_dim).uniform_(*self.bound).to(self.device)
                print(f"Shape of the latent in 'isinstance' is not {latent.shape}")

                noise = torch.FloatTensor(N, self.noise_dim).normal_(0, 0,5).to(self.device)
                print(f"Shape of the noise in 'isinstance' is {noise.shape}")
            else:
                N = latent.shape[0]
                latent = torch.FloatTensor(latent).to(self.device)
                print(f"Shape of the latent in 'else' is {latent.shape}")
                if noise is not None:
                    noise = torch.FloatTensor(noise).to(self.device)
                    print(f"Shape of the noise in 'else noise not none' is {noise.shape}")
                else:
                    noise = torch.zeros(N, self.noise_dim).to(self.device)
                    print(f"Shape of the noise in 'else noise is none' is {noise.shape}")

            # Generate fake samples
            x_fake, p, w, _, _ = self.model_G(latent, noise)

            if return_cp:
                return x_fake, p, w
            else:
                return x_fake
