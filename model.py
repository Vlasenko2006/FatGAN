#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb 11 11:10:13 2025

@author: andrey
"""


import torch
import torch.nn as nn
import torch.nn.utils.spectral_norm as spectral_norm


class MinibatchStddev(nn.Module):
    """
    Minibatch standard deviation layer.
    Computes std across batch for each spatial location and channel,
    then averages and appends as extra channel.
    
    Helps discriminator detect mode collapse by seeing batch statistics.
    """
    def __init__(self, group_size=4):
        super(MinibatchStddev, self).__init__()
        self.group_size = group_size
    
    def forward(self, x):
        batch_size, channels, height, width = x.shape
        
        # Store original dtype for final output
        original_dtype = x.dtype
        
        # Use smaller group if batch smaller than group_size
        group_size = min(self.group_size, batch_size)
        
        # Ensure group_size divides batch_size evenly
        while batch_size % group_size != 0 and group_size > 1:
            group_size -= 1
        
        if group_size <= 1:
            # Not enough samples, append zeros
            stddev_feat = torch.zeros(batch_size, 1, height, width, device=x.device, dtype=original_dtype)
        else:
            # CRITICAL: Cast to FP32 for numerical stability (StyleGAN2 approach)
            # FP16 has insufficient precision for variance calculations
            y = x.float()  # Cast to FP32
            
            # Reshape to [group_size, -1, channels, height, width]
            y = y.view(group_size, -1, channels, height, width)
            
            # Subtract mean over group (for numerical stability)
            y = y - y.mean(dim=0, keepdim=True)
            
            # Compute variance (mean of squared deviations)
            variance = (y ** 2).mean(dim=0)  # [batch/group, C, H, W]
            
            # Compute stddev with larger epsilon for FP32 (1e-8 -> 1e-6)
            stddev = torch.sqrt(variance + 1e-6)  # [batch/group, C, H, W]
            
            # Average over channels and spatial dimensions
            stddev = stddev.mean(dim=[1, 2, 3], keepdim=True)  # [batch/group, 1, 1, 1]
            
            # Replicate for group and reshape back
            stddev = stddev.repeat(group_size, 1, height, width)  # [batch, 1, H, W]
            
            # Handle remainder if batch not divisible by group
            if batch_size > stddev.shape[0]:
                remainder = batch_size - stddev.shape[0]
                stddev_extra = stddev[:remainder]
                stddev = torch.cat([stddev, stddev_extra], dim=0)
            
            # Cast back to original dtype
            stddev_feat = stddev.to(original_dtype)
        
        # Concatenate as extra channel
        result = torch.cat([x, stddev_feat], dim=1)
        
        # Safety check for NaN/Inf
        if torch.isnan(result).any() or torch.isinf(result).any():
            print(f"⚠️  MinibatchStddev produced NaN/Inf! batch_size={batch_size}, group_size={group_size}")
            print(f"   Input range: [{x.min():.4f}, {x.max():.4f}]")
            print(f"   Stddev range: [{stddev_feat.min():.4f}, {stddev_feat.max():.4f}]")
        
        return result


class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)),
            nn.InstanceNorm2d(in_channels, eps=1e-5),
            nn.ReLU(inplace=False),  # Changed from inplace=True to fix gradient computation with retain_graph
            spectral_norm(nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)),
            nn.InstanceNorm2d(in_channels, eps=1e-5),
        )

    def forward(self, x):
        return x + self.block(x)

class Generator(nn.Module):
    def __init__(self, noise_dim, nx_in=60, ny_in=70, nx_out=136, ny_out=204, hidden_dim=128, num_channels=3, kernel_size=4, dropout=0.3, num_repeats=2):
        super(Generator, self).__init__()
        self.nx_in = nx_in
        self.ny_in = ny_in
        self.nx_out = nx_out
        self.ny_out = ny_out
        self.hidden_dim = hidden_dim
        self.num_channels = num_channels
        self.kernel_size = kernel_size

        # Fully connected layer to expand noise
        self.fc1 = nn.Sequential(
            nn.Linear(noise_dim, self.hidden_dim * self.nx_in * self.ny_in),
            nn.ReLU()
        )

        # Transposed Convolutional Upsampling with Residual Blocks
        self.conv_block = nn.Sequential(
            spectral_norm(nn.ConvTranspose2d(self.hidden_dim, self.hidden_dim, kernel_size=self.kernel_size, stride=2, padding=1, output_padding=1)),
            nn.ReLU(),
            nn.Dropout(dropout),
            ResidualBlock(self.hidden_dim),
            nn.BatchNorm2d(self.hidden_dim),

            spectral_norm(nn.ConvTranspose2d(self.hidden_dim, self.hidden_dim // 2, kernel_size=self.kernel_size, stride=2, padding=1, output_padding=1)),
            nn.ReLU(),
            nn.Dropout(dropout),
            ResidualBlock(self.hidden_dim // 2),
            nn.BatchNorm2d(self.hidden_dim // 2)
        )

        # Additional repeated blocks
        for _ in range(num_repeats):
            self.conv_block.add_module("conv_block_repeat", nn.Sequential(
                spectral_norm(nn.ConvTranspose2d(self.hidden_dim // 2, self.hidden_dim // 2, kernel_size=3, stride=1, padding=1)),
                nn.ReLU(),
                nn.Dropout(dropout),
                ResidualBlock(self.hidden_dim // 2),
                nn.BatchNorm2d(self.hidden_dim // 2)
            ))

        self.conv_block.add_module("final_block", nn.Sequential(
            spectral_norm(nn.ConvTranspose2d(self.hidden_dim // 2, self.hidden_dim // 4, kernel_size=self.kernel_size, stride=2, padding=1, output_padding=1)),
            nn.ReLU(),
            nn.Dropout(dropout),
            ResidualBlock(self.hidden_dim // 4),
            nn.BatchNorm2d(self.hidden_dim // 4),

            spectral_norm(nn.ConvTranspose2d(self.hidden_dim // 4, self.num_channels, kernel_size=self.kernel_size, stride=2, padding=1, output_padding=1)),
            nn.Tanh()
        ))

        # Final resizing to ensure exact (nx_out, ny_out)
        self.upsample = nn.Upsample(size=(nx_out, ny_out), mode="bilinear", align_corners=True)

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        x = self.fc1(x)
        x = x.view(-1, self.hidden_dim, self.nx_in, self.ny_in)
        x = self.conv_block(x)
        x = self.upsample(x)
        return x



class Discriminator(nn.Module):
    def __init__(self, num_channels=3, image_size=(136, 204), use_minibatch_stddev=True):
        super(Discriminator, self).__init__()
        self.use_minibatch_stddev = use_minibatch_stddev

        self.conv_layers = nn.Sequential(
            spectral_norm(nn.Conv2d(num_channels, 64, 4, stride=2, padding=1)),  
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(64, 128, 4, stride=2, padding=1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(128, 256, 4, stride=2, padding=1)),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),

            spectral_norm(nn.Conv2d(256, 512, 4, stride=2, padding=1)),  
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
        )
        
        # Add minibatch stddev before final layer
        if self.use_minibatch_stddev:
            self.minibatch_stddev = MinibatchStddev(group_size=4)
            # Final conv takes 512+1 channels (stddev adds 1)
            self.final_conv = spectral_norm(nn.Conv2d(513, 1, 4, stride=2, padding=1))
        else:
            self.minibatch_stddev = None
            self.final_conv = spectral_norm(nn.Conv2d(512, 1, 4, stride=2, padding=1))

        # Compute the correct linear layer input size dynamically
        self.feature_dim = self._get_conv_output(image_size)
        self.fc = nn.Linear(self.feature_dim, 1)  # Ensure output is (batch_size, 1)

    def _get_conv_output(self, image_size):
        """Pass a dummy tensor through conv layers to compute the output size."""
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, *image_size)  # (batch, channels, H, W)
            x = self.conv_layers(dummy_input)
            
            # Apply minibatch stddev if enabled
            if self.use_minibatch_stddev:
                x = self.minibatch_stddev(x)
            
            x = self.final_conv(x)
            return x.view(1, -1).size(1)  # Flatten and get feature size

    def forward(self, x):
        # Debug: Input
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"🔴 D Input has NaN/Inf! range=[{x.min():.4f}, {x.max():.4f}]")
        
        x = self.conv_layers(x)
        
        # Debug: After conv_layers
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"🔴 D After conv_layers: NaN/Inf detected! range=[{x.min():.4f}, {x.max():.4f}]")
        
        # Apply minibatch stddev if enabled
        if self.use_minibatch_stddev:
            x_before_stddev = x.clone()
            x = self.minibatch_stddev(x)
            
            # Debug: After minibatch_stddev
            if torch.isnan(x).any() or torch.isinf(x).any():
                print(f"🔴 D After minibatch_stddev: NaN/Inf detected!")
                print(f"   Before: range=[{x_before_stddev.min():.4f}, {x_before_stddev.max():.4f}]")
                print(f"   After: range=[{x.min():.4f}, {x.max():.4f}]")
                print(f"   Shape: {x.shape}, dtype: {x.dtype}")
        
        x = self.final_conv(x)
        
        # Debug: After final_conv
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"🔴 D After final_conv: NaN/Inf detected! range=[{x.min():.4f}, {x.max():.4f}]")
        
        x = x.view(x.shape[0], -1)  # Flatten to (batch_size, num_features)
        x = self.fc(x)  # Map to (batch_size, 1)
        
        # Debug: Final output
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"🔴 D Output has NaN/Inf! range=[{x.min():.4f}, {x.max():.4f}]")
        
        return x

