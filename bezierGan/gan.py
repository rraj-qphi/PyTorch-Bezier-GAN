### Discriminator Architecture same as given by Bezier GAN paper



import torch
import torch.nn as nn
from typing import Tuple

class Discriminator(nn.Module):
    def __init__(
            self,
            input_shape: int=4,
            depth: int=64,
            latent_dim: int=100,
            kernel_size: Tuple=(4,2),
            stride: Tuple=(2,1),
            padding: Tuple=(1,0),
            dropout: float=0.4
        ) -> None:
        super(Discriminator, self).__init__()
        
        self.disc = nn.Sequential(
            self._conv_block(input_shape, depth*1, kernel_size, stride, padding, dropout),
            self._conv_block(depth*1, depth*2, kernel_size, stride, padding, dropout),
            self._conv_block(depth*2, depth*4, kernel_size, stride, padding, dropout),
            self._conv_block(depth*4, depth*8, kernel_size, stride, padding, dropout),
            self._conv_block(depth*8, depth*16, kernel_size, stride, padding, dropout),
            self._conv_block(depth*16, depth*32, kernel_size, stride, padding, dropout),
        )

        self.flatten = nn.Sequential(
            nn.Flatten(),
            nn.Linear(depth*32, 1024),   # check size here again. size will vary due to flatten
            nn.BatchNorm1d(1024, momentum=0.9),
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.linear = nn.Linear(1024, 1)

        self.q = nn.Sequential(
            nn.Linear(1024, 128),
            nn.BatchNorm1d(128, momentum=0.9),
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.q_mean = nn.Linear(128, latent_dim)

        self.q_logstd = nn.Linear(128, latent_dim)  


    def forward(self, x):
        d = self.linear(self.flatten(self.disc(x)))
        
        q = self.q(self.flatten(self.disc(x)))
        q_mean = self.q_mean(q)
        q_logstd = torch.clamp(self.q_logstd(q), min=-16)

        # Reshape to [batch_size x 1 x latent_dim]
        q_mean = q_mean.unsqueeze(1)
        q_logstd = q_logstd.unsqueeze(1)

        q = torch.stack([q_mean, q_logstd], dim=1)
        return d, q

    
    def _conv_block(self,
               input,
               depth,
               kernel_size,
               stride,
               padding,
               DROPOUT
        ):
        return nn.Sequential(
            nn.Conv2d(input, depth, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(depth, momentum=0.9),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(p=DROPOUT)
        )
### Generator Architecture same as given by Bezier GAN paper

import torch
import torch.nn as nn
from typing import Tuple

EPSILON = 1e-7

class Generator(nn.Module):
    def __init__(self,
                 latent_dim: int=4,
                 noise_dim: int=10,
                 n_points: int=192,
                 bezier_degree: int=31,
                 #bounds: int | Tuple=(0.0, 1.0),
                 kernel_size: int | Tuple=(4, 3),
                 stride: int | Tuple=(2, 1),
                 padding: int | Tuple=(1, 1)
                 ) -> None:
        super(Generator, self).__init__()
        self.latent_dim = latent_dim
        self.noise_dim = noise_dim
        self.X_shape = (n_points, 2, 1)
        self.bezier_degree = bezier_degree
        #self.bounds = bounds

        self.input_dim   = latent_dim + noise_dim if noise_dim > 0 else latent_dim

        self.depth_cpw = 32 * 8
        self.dim_cpw = int((self.bezier_degree + 1) / 8)

        self.gen1 = nn.Sequential(
            self._linear_block(self.input_dim, 1024),
            self._linear_block(1024, self.dim_cpw*3*self.depth_cpw)
        )
            #nn.view(-1, (self.dim_cpw, 3, self.depth_cpw)),
            #lambda x: self._custom_reshape(x),
        self.gen2 = nn.Sequential(
            self._Tconv_block(self.depth_cpw, int(self.depth_cpw/2), kernel_size, stride, padding),
            self._Tconv_block(int(self.depth_cpw/2), int(self.depth_cpw/4), kernel_size, stride, padding),
            self._Tconv_block(int(self.depth_cpw/4), int(self.depth_cpw/8), kernel_size, stride, padding),
        )

        self.cp_conv2d = nn.Conv2d(int(self.depth_cpw/8), 1, (1, 2), padding=(0,0))
        self.w_conv2d = nn.Conv2d(int(self.depth_cpw/8), 1, (1, 3), padding=(0,0))

        self.db_gen = nn.Sequential(
            self._linear_block(self.input_dim, 1024),
            self._linear_block(1024, 256),
            nn.Linear(256, self.X_shape[0]-1),
        )

    def forward(self, c, z=None):
        if self.noise_dim == 0 or z is None:
            cz = c
        else:
            cz = torch.cat([c, z], dim=1)

        print(f"CZ is {cz}")

        # Control points and weight generation together
        cpw = self.gen1(cz)
        cpw = cpw.view(-1, self.dim_cpw, 3, self.depth_cpw)

        # Control points
        cp = nn.functional.tanh(self.cp_conv2d(cpw)).squeeze(-1)

        # weights
        w = nn.functional.softmax(self.w_conv2d(cpw)).squeeze(-1)

        # Parameters at data points
        db = nn.functional.softmax(self.db_gen(cz), dim=1)

        ub = nn.functional.pad(db, (1, 0), value=0)
        ub = torch.cumsum(ub, dim=1)
        ub = torch.clamp(ub, max=1).unsqueeze(-1) 

        # Bezier layer
        num_control_points = self.bezier_degree + 1
        lbs = ub.unsqueeze(-1).repeat(1, 1, num_control_points)
        pw1 = torch.arange(num_control_points, dtype=torch.float32).view(1, 1, -1)
        pw2 = torch.flip(pw1, [-1])
        lbs = pw1 * torch.log(lbs + EPSILON) + pw2 * torch.log(1 - lbs + EPSILON)
        lc = torch.lgamma(pw1 + 1) + torch.lgamma(pw2 + 1)
        lc = torch.lgamma(torch.tensor(num_control_points, dtype=torch.float32)) - lc
        lbs = lbs + lc
        bs = torch.exp(lbs)

        cp_w = cp * w
        dp = torch.matmul(bs, cp_w.transpose(1, 2))
        bs_w = torch.matmul(bs, w.transpose(1, 2))
        dp /= (bs_w + EPSILON)
        dp = dp.unsqueeze(-1) 

        return dp, cp, w, ub, db


    def _Tconv_block(
            self,
            input, 
            depth,
            kernel_size,
            stride,
            padding
        ):
        return nn.Sequential(
            nn.ConvTranspose2d(input, depth, kernel_size, stride, padding),
            nn.BatchNorm2d(depth, momentum=0.9),
            nn.LeakyReLU(negative_slope=0.2)
        )
    
    def _linear_block(self,
                      input,
                      depth):
        return nn.Sequential(
            nn.Linear(input,depth),
            nn.BatchNorm1d(depth, momentum=0.9),
            nn.LeakyReLU(negative_slope=0.2)            
        )
    
    # def _custom_reshape(
    #         x#,
    #         #dim_cpw,
    #         #depth_cpw,
    # ):
    #     return x.view(-1, self.dim_cpw, 3, self.depth_cpw)
