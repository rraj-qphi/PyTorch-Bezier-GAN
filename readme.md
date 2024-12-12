# Bezier-GAN

This work is re-construction of Bezier-GAN by Wei chen. This generated code is written in the PyTorch.

## Architecture

![architecture](architecture.svg)

## Generated samples from training dataset

![samples](./data/airfoil_samples.svg)

## Synthesized samples after training 50 steps: 1st result
 
![synthesized_samples](./synthesized_airfoils_50.svg)

This is result without any regularization.

## Synthesized samples after training 100 steps and with weight and end point regularization

![regularized_samples](./synthesized_airfoils_100.svg)

## Syntehsized samples of latent space 5 and noise dim 20 after 100 iterations
![latent_5_samples](synthesized_airfoils_5_20_100.svg)
