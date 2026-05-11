#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb  7 18:06:13 2025

@author: andrey
"""

import os
import torch
import matplotlib.pyplot as plt




def check_and_create_directory(directory_path):
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"Directory '{directory_path}' created.")
    else:
        print(f"Directory '{directory_path}' already exists.")

# Function to plot generated images at original resolution (e.g., 272×408)
def plot_generated_images(noise_dim, generator, epoch, device = "cpu", examples=10, path_to_results="./results"):
    check_and_create_directory(path_to_results)
    # Generate noise of size (examples, noise_dim)
    noise = torch.randn(examples, noise_dim).to(device)  # Adjusted to match noise_dim
    generated_images = generator(noise).cpu().detach()

    # Rescale to [0, 1]
    generated_images = (generated_images + 1) / 2  

    # Convert to numpy and adjust dimensions for plotting
    generated_images = generated_images.permute(0, 2, 3, 1).numpy()

    # Get actual image dimensions
    img_height, img_width = generated_images.shape[1:3]
    
    # Calculate figure size to preserve original resolution
    # Layout: 2 rows, 5 columns for 10 images
    dpi = 100
    cols = examples // 2
    rows = 2
    fig_width = (img_width * cols) / dpi
    fig_height = (img_height * rows) / dpi
    
    # Plot the generated images
    plt.figure(figsize=(fig_width, fig_height), dpi=dpi)
    for i in range(examples):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(generated_images[i])
        plt.axis('off')
    plt.tight_layout(pad=0.1)

    # Save at original resolution
    plt.savefig(f"{path_to_results}/gan3_generated_image_epoch_{epoch}.png", dpi=dpi, bbox_inches='tight')
    plt.show()
