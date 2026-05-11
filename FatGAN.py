#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb  7 18:04:59 2025

@author: andrey

This is a generative adversarial neural network. It creates a meaningful images from noise.
It saves the intermediate results and checkpoints while training. You specify the names of the
folders where you want to see the result/checkpoints and it creates it for you (if you did not
create them in advance). 



=======================================  DISCLAMER ===========================================

The code provided here under general MIT licence 3.0 in a state *as is*. No warranties that it
runs safely and any possible damages to your equipment. You run it under your own risk!

!====================================END OF DISCLAMER ========================================

"""


import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from checkpoint_io import checkpoint_io
from my_trainer import train_gan, pretrain_generator
from model import Generator, Discriminator
from ImageDataset import ImageDataset


# =============== Load Configuration ===============
print("Loading configuration from config.yaml...")
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Image settings
nx_im = config['image']['nx']
ny_im = config['image']['ny']
image_size = (nx_im, ny_im)
num_channels = config['image']['num_channels']

# Model hyperparameters
nx = config['model']['nx_in']
ny = config['model']['ny_in']
noise_dim = config['model']['noise_dim']
first_layer_hidden_dim = config['model']['hidden_dim']
kernel_size = config['model']['kernel_size']
num_repeats = config['model']['num_repeats']
dropout = config['model']['dropout']

# Training settings
batch_size = config['training']['batch_size']
learning_rate = config['training']['learning_rate']
pretrain_epochs = config['training']['pretrain_epochs']
gan_epochs = config['training']['gan_epochs']
smoothing = config['training']['smoothing']
accumulation_steps = config['training']['accumulation_steps']
save_after_nepochs = config['training']['save_after_nepochs']
start_epoch = config['training']['start_epoch']
start_from_scratch = config['training']['start_from_scratch']

# Paths
path_to_images = config['paths']['images']
path = config['paths']['checkpoints']
path_to_saved_checkpoints = config['paths']['load_checkpoints']
path_to_results = config['paths']['results']

# Adaptive training settings
adaptive_config = config.get('adaptive_training', None)

# Anti-mode collapse features
anti_collapse_config = config.get('anti_mode_collapse', {})
use_minibatch_stddev = anti_collapse_config.get('use_minibatch_stddev', True)
diversity_weight = anti_collapse_config.get('diversity_weight', 0.0)

# Create necessary directories
os.makedirs(path, exist_ok=True)
os.makedirs(path_to_results, exist_ok=True)

print(f"Configuration loaded successfully!")
print(f"Image size: {nx_im}x{ny_im}, Noise dim: {noise_dim}")
print(f"Checkpoints: {path}")
print(f"Results: {path_to_results}")
print(f"Training images: {path_to_images}")
print("="*60)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"Device: {device}")
print(f"Number of GPUs available: {num_gpus}")
if num_gpus > 1:
    print(f"Using DataParallel with {num_gpus} GPUs")
print("="*60)

# Transforms
transform = transforms.Compose([
    transforms.Resize(image_size),  # Fix here
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  
])

# Load custom dataset
dataset = ImageDataset(root_dir=path_to_images, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Initialize models
generator = Generator(noise_dim, 
                      nx_in = nx, 
                      ny_in = ny,
                      nx_out=nx_im,
                      ny_out=ny_im, 
                      hidden_dim = first_layer_hidden_dim,
                      num_channels=num_channels, 
                      kernel_size = kernel_size,
                      dropout = dropout,
                      num_repeats=num_repeats
                      ).to(device)


discriminator = Discriminator(image_size = image_size,
                              num_channels = num_channels,
                              use_minibatch_stddev=use_minibatch_stddev
                              ).to(device)

# Wrap models with DataParallel if multiple GPUs are available
if num_gpus > 1:
    generator = nn.DataParallel(generator)
    discriminator = nn.DataParallel(discriminator)
    print(f"Models wrapped with DataParallel across {num_gpus} GPUs")

# Optimizers and Loss
g_pretrain_optimizer = optim.Adam(generator.parameters(), lr=1e-5, betas=(0.5, 0.999))
g_optimizer = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
d_optimizer = optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
pretrain_criterion = nn.SmoothL1Loss()
#gan_criterion = nn.BCELoss()  # Loss for GAN training

# Pretrain the generator
print("Pretraining the generator...")
if start_from_scratch:
    start_epoch = 0
    print("Pretraining the generator...")
    pretrain_generator(generator, 
                       dataloader,
                       g_pretrain_optimizer,
                       pretrain_criterion,
                       device, 
                       noise_dim,
                       pretrain_epochs)
else:
    checkpoint_io(path_to_saved_checkpoints,
                  generator, 
                  discriminator,
                  g_optimizer, 
                  d_optimizer, 
                  device="cpu", 
                  mode = "load", 
                  epoch = start_epoch
                  )
# Train the GAN
print("Starting GAN training...")
print(f"Anti-mode collapse: Minibatch stddev={use_minibatch_stddev}, Diversity weight={diversity_weight}")
train_gan(generator,
          discriminator,
          g_optimizer, 
          d_optimizer,
         # gan_criterion,
          dataloader,
          device, 
          noise_dim,
          gan_epochs,
          path=path, 
          smoothing= smoothing,
          path_to_results=path_to_results, 
          accumulation_steps=accumulation_steps,
          save_after_nepochs= save_after_nepochs,
          start_epoch = start_epoch,
          adaptive_config=adaptive_config,
          diversity_weight=diversity_weight
          )
