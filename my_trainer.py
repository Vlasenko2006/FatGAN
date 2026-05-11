#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb 11 11:14:06 2025

@author: andrey
"""

import torch
from tqdm import tqdm
import gc
import torch.cuda.amp as amp  # Import for mixed precision
from checkpoint_io import checkpoint_io
from plot_generated_images import plot_generated_images
import numpy as np


def compute_diversity_loss(fake_images):
    """
    Compute diversity loss to prevent mode collapse.
    Encourages generated images to be different from each other.
    
    Returns negative mean pairwise distance (minimize this = maximize diversity).
    """
    batch_size = fake_images.size(0)
    if batch_size < 2:
        return torch.tensor(0.0, device=fake_images.device)
    
    # Check for NaN/Inf in input
    if torch.isnan(fake_images).any() or torch.isinf(fake_images).any():
        print("⚠️  WARNING: diversity loss received NaN/Inf images - returning 0")
        return torch.tensor(0.0, device=fake_images.device)
    
    # Flatten and normalize images to prevent overflow in matrix multiplication
    flat_images = fake_images.view(batch_size, -1)
    
    # Normalize to unit vectors (prevents overflow in matmul)
    norms = torch.norm(flat_images, p=2, dim=1, keepdim=True).clamp(min=1e-8)
    flat_images_normalized = flat_images / norms
    
    # Compute cosine similarity (more stable than raw distances)
    # similarity = 1 means identical, -1 means opposite
    similarity = torch.mm(flat_images_normalized, flat_images_normalized.t())
    
    # Convert similarity to distance: distance = 1 - similarity
    # Range: [0, 2] where 0 = identical, 2 = maximally different
    distances = 1.0 - similarity
    
    # Get upper triangle (no diagonal, no duplicates)
    mask = torch.triu(torch.ones_like(distances), diagonal=1).bool()
    pairwise_distances = distances[mask]
    
    # Check result for NaN/Inf
    result = -pairwise_distances.mean()
    if torch.isnan(result) or torch.isinf(result):
        print("⚠️  WARNING: diversity loss computed to NaN/Inf - returning 0")
        return torch.tensor(0.0, device=fake_images.device)
    
    # Clamp to prevent extreme values
    result = torch.clamp(result, min=-10.0, max=0.0)
    
    # Return negative mean distance (we minimize loss, so negative = maximize distance)
    return result


def check_gradients(model, model_name="Model"):
    """
    Check for zero/vanishing gradients in model.
    Returns statistics about gradient magnitudes.
    """
    total_params = 0
    zero_grads = 0
    total_norm = 0.0
    layer_stats = []
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            total_params += 1
            grad_norm = param.grad.norm().item()
            total_norm += grad_norm ** 2
            
            # Check if gradient is effectively zero
            if grad_norm < 1e-7:
                zero_grads += 1
            
            # Store per-layer stats for first few layers
            if len(layer_stats) < 5:  # Only track first 5 layers to avoid spam
                layer_stats.append({
                    'name': name,
                    'grad_norm': grad_norm,
                    'grad_mean': param.grad.mean().item(),
                    'grad_std': param.grad.std().item()
                })
        else:
            # Parameter has no gradient (not used in forward pass)
            if total_params < 5:  # Only report for first few to avoid spam
                print(f"    ⚠️  {name}: No gradient (unused parameter)")
    
    total_norm = np.sqrt(total_norm)
    
    return {
        'model_name': model_name,
        'total_params': total_params,
        'zero_grads': zero_grads,
        'total_norm': total_norm,
        'layer_stats': layer_stats
    }


def print_gradient_stats(stats):
    """
    Print gradient statistics in a readable format.
    """
    print(f"\n{'='*70}")
    print(f"📊 Gradient Check: {stats['model_name']}")
    print(f"{'='*70}")
    print(f"Total parameters with gradients: {stats['total_params']}")
    print(f"Parameters with zero gradients: {stats['zero_grads']}")
    
    if stats['zero_grads'] > 0:
        pct = (stats['zero_grads'] / stats['total_params']) * 100
        print(f"❌ Zero gradient percentage: {pct:.2f}%")
    else:
        print(f"✅ No zero gradients detected")
    
    print(f"\nTotal gradient norm: {stats['total_norm']:.6f}")
    
    if stats['total_norm'] < 1e-5:
        print(f"⚠️  WARNING: Very small gradient norm - possible vanishing gradients!")
    elif stats['total_norm'] > 100:
        print(f"⚠️  WARNING: Very large gradient norm - possible exploding gradients!")
    else:
        print(f"✅ Gradient norm is healthy")
    
    print(f"\nFirst layers gradient stats:")
    for layer in stats['layer_stats']:
        print(f"  {layer['name'][:50]:50s} | norm: {layer['grad_norm']:8.6f} | "
              f"mean: {layer['grad_mean']:8.6f} | std: {layer['grad_std']:8.6f}")
    
    print(f"{'='*70}\n")


def train_gan(generator,
              discriminator,
              g_optimizer, 
              d_optimizer, 
              dataloader, 
              device, 
              noise_dim, 
              epochs=100,
              path=".",
              smoothing=0.1,
              path_to_results="results/", 
              accumulation_steps=4,
              save_after_nepochs= 100,
              start_epoch = 0,
              adaptive_config=None,
              diversity_weight=0.0):
    """
    Train GAN with optional adaptive alternating scheme and diversity loss.
    
    adaptive_config: dict with keys:
        - enabled: bool
        - adaptation_check_ratio: float
        - accuracy_thresholds: dict with balanced_min, balanced_max, strong_dominance
        - training_ratios: dict with g_dominates, balanced, d_dominates, d_strong
    
    diversity_weight: float, weight for diversity loss (0.0 = disabled)
    """
    
    generator.train()
    discriminator.train()

    # Initialize mixed precision scaler with conservative initial scale
    # Default init_scale=2^16 can cause NaN on first backward pass
    scaler = amp.GradScaler(init_scale=2**8)  # Use 256 instead of 65536
    criterion = torch.nn.BCEWithLogitsLoss()  # Use BCEWithLogitsLoss instead of BCELoss
    
    # Initialize adaptive training tracking
    if adaptive_config and adaptive_config.get('enabled', False):
        d_accuracy_history = []  # Rolling accuracy for smoothing
        last_check_batch = 0
        print("🔄 Adaptive Training Enabled")
        print(f"   Thresholds: {adaptive_config['accuracy_thresholds']}")
        print(f"   Ratios: {adaptive_config['training_ratios']}\n")
    else:
        adaptive_config = None  # Disable if not properly configured

    for epoch in range(start_epoch,epochs):
        epoch_loss_g = 0.0
        epoch_loss_d = 0.0
        first_batch = True  # Flag to track first batch for gradient monitoring
        
        # Print epoch header with monitoring info
        print(f"\n{'='*70}")
        print(f"🎯 EPOCH {epoch+1}/{epochs}")
        print(f"   FP16 Mixed Precision: ENABLED (hardcoded)")
        print(f"   MinibatchStddev: {'ENABLED (FP32 variance)' if True else 'DISABLED'}")
        print(f"{'='*70}\n")
        
        # Adaptive training: calculate check interval based on dataset length
        if adaptive_config:
            check_interval = max(1, int(len(dataloader) * adaptive_config['adaptation_check_ratio']))
            print(f"📊 Adaptive check interval: every {check_interval} batches ({adaptive_config['adaptation_check_ratio']*100:.0f}% of epoch)")
            d_correct_count = 0
            d_total_count = 0
            current_d_iters = 1  # Default iterations
            current_g_iters = 1

        # Free GPU memory before each epoch
        gc.collect()
        torch.cuda.empty_cache()

        with tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch") as progress_bar:
            for i, (real_images, _) in enumerate(progress_bar):
                batch_size = real_images.size(0)
                real_images = real_images.to(device)

                # Add Gaussian noise to real images
                noisy_real_images = real_images + 0.05 * torch.randn_like(real_images)

                # Train Discriminator (adaptive iterations)
                d_iterations = current_d_iters if adaptive_config else 1
                real_labels = torch.ones(batch_size, 1).to(device) * (1 - smoothing)  # Label smoothing
                fake_labels = torch.zeros(batch_size, 1).to(device)
                
                for d_iter in range(d_iterations):
                    # Generate fake images for this iteration
                    noise = torch.randn(batch_size, noise_dim, 1, 1).to(device)

                    with torch.amp.autocast('cuda'):  # Enable mixed precision
                        fake_images = generator(noise)
                        
                        # Debug: Check generator output
                        if torch.isnan(fake_images).any() or torch.isinf(fake_images).any():
                            print(f"🔴 Epoch {epoch+1}, Batch {i}, D_iter {d_iter}: Generator output has NaN/Inf!")

                        # Forward pass through discriminator
                        d_real_logits = discriminator(noisy_real_images)
                        
                        # Debug: Check D output for real images
                        if torch.isnan(d_real_logits).any() or torch.isinf(d_real_logits).any():
                            print(f"🔴 Epoch {epoch+1}, Batch {i}, D_iter {d_iter}: D(real) has NaN/Inf!")
                            print(f"   Real images range: [{noisy_real_images.min():.4f}, {noisy_real_images.max():.4f}]")
                        
                        d_fake_logits = discriminator(fake_images.detach())
                        
                        # Debug: Check D output for fake images
                        if torch.isnan(d_fake_logits).any() or torch.isinf(d_fake_logits).any():
                            print(f"🔴 Epoch {epoch+1}, Batch {i}, D_iter {d_iter}: D(fake) has NaN/Inf!")
                            print(f"   Fake images range: [{fake_images.min():.4f}, {fake_images.max():.4f}]")
                        
                        # Track accuracy for adaptive training (only on first iteration)
                        if adaptive_config and d_iter == 0:
                            with torch.no_grad():
                                d_real_preds = torch.sigmoid(d_real_logits) > 0.5
                                d_fake_preds = torch.sigmoid(d_fake_logits) < 0.5
                                d_correct_count += (d_real_preds.sum() + d_fake_preds.sum()).item()
                                d_total_count += batch_size * 2

                        d_loss_real = criterion(d_real_logits, real_labels)
                        d_loss_fake = criterion(d_fake_logits, fake_labels)
                        d_loss = (d_loss_real + d_loss_fake) / accumulation_steps  # Scale loss for accumulation
                        
                        # Debug: Check discriminator loss
                        if torch.isnan(d_loss).any() or torch.isinf(d_loss).any():
                            print(f"🔴 Epoch {epoch+1}, Batch {i}, D_iter {d_iter}: D loss has NaN/Inf!")
                            print(f"   d_loss_real: {d_loss_real.item():.6f}, d_loss_fake: {d_loss_fake.item():.6f}")
                    
                    # Accumulate gradients (no retain_graph needed - fresh graph each iteration)
                    scaler.scale(d_loss).backward()
                    
                    # Debug: Check gradients after backward
                    if (i + 1) % accumulation_steps == 0:
                        has_nan_grad = False
                        for name, param in discriminator.named_parameters():
                            if param.grad is not None:
                                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                    if not has_nan_grad:  # Print once
                                        print(f"🔴 Epoch {epoch+1}, Batch {i}, D_iter {d_iter}: NaN/Inf in D gradients!")
                                        has_nan_grad = True
                                    break

                    if (i + 1) % accumulation_steps == 0:  # Update weights every `accumulation_steps`
                        # Unscale gradients before clipping
                        scaler.unscale_(d_optimizer)
                        
                        # Clip discriminator gradients to prevent explosion
                        d_grad_norm = torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=5.0)
                        
                        # Debug: Check gradient norm
                        if first_batch and d_iter == 0:
                            print(f"\n   D gradient norm (after clip): {d_grad_norm:.2f}")
                        
                        # Check gradients on first batch of each epoch
                        if first_batch and d_iter == 0:
                            d_stats = check_gradients(discriminator, "Discriminator")
                            print_gradient_stats(d_stats)
                        
                        scaler.step(d_optimizer)
                        scaler.update()
                        d_optimizer.zero_grad()

                # Train Generator (adaptive iterations)
                g_iterations = current_g_iters if adaptive_config else 2
                for g_iter in range(g_iterations):
                    noise = torch.randn(batch_size, noise_dim, 1, 1).to(device)
                    
                    # Debug: Print noise stats on first batch
                    if first_batch and g_iter == 0:
                        print(f"\n🔍 Debug: Noise tensor")
                        print(f"   Shape: {noise.shape}, dtype: {noise.dtype}")
                        print(f"   Range: [{noise.min():.4f}, {noise.max():.4f}], mean: {noise.mean():.4f}, std: {noise.std():.4f}")

                    with torch.amp.autocast('cuda'):
                        fake_images = generator(noise)
                        
                        # Debug: Print generator output stats on first batch
                        if first_batch and g_iter == 0:
                            print(f"\n🔍 Debug: Generator output")
                            print(f"   Shape: {fake_images.shape}, dtype: {fake_images.dtype}")
                            print(f"   Range: [{fake_images.min():.4f}, {fake_images.max():.4f}], mean: {fake_images.mean():.4f}, std: {fake_images.std():.4f}")
                        
                        # Debug: Check generator output
                        if torch.isnan(fake_images).any() or torch.isinf(fake_images).any():
                            print(f"🔴 Epoch {epoch+1}, Batch {i}, G_iter {g_iter}: G output has NaN/Inf!")
                            print(f"   Range: [{fake_images.min():.4f}, {fake_images.max():.4f}]")
                        
                        g_outputs = discriminator(fake_images)
                        
                        # Debug: Print discriminator output stats on first batch
                        if first_batch and g_iter == 0:
                            print(f"\n🔍 Debug: Discriminator output on G(z)")
                            print(f"   Shape: {g_outputs.shape}, dtype: {g_outputs.dtype}")
                            print(f"   Range: [{g_outputs.min():.4f}, {g_outputs.max():.4f}], mean: {g_outputs.mean():.4f}")
                        
                        # Debug: Check discriminator output for generator training
                        if torch.isnan(g_outputs).any() or torch.isinf(g_outputs).any():
                            print(f"🔴 Epoch {epoch+1}, Batch {i}, G_iter {g_iter}: D(G(z)) has NaN/Inf!")
                            print(f"   D output range: [{g_outputs.min():.4f}, {g_outputs.max():.4f}]")
                        
                        g_adversarial_loss = criterion(g_outputs, real_labels)
                        
                        # Debug: Print adversarial loss on first batch
                        if first_batch and g_iter == 0:
                            print(f"\n🔍 Debug: Adversarial loss")
                            print(f"   Value: {g_adversarial_loss.item():.6f}")
                        
                        # Debug: Check adversarial loss
                        if torch.isnan(g_adversarial_loss).any() or torch.isinf(g_adversarial_loss).any():
                            print(f"🔴 Epoch {epoch+1}, Batch {i}, G_iter {g_iter}: G adversarial loss has NaN/Inf!")
                        
                        # Add diversity loss to prevent mode collapse
                        if diversity_weight > 0:
                            g_diversity_loss = compute_diversity_loss(fake_images)
                            
                            # Debug: Print diversity loss on first batch
                            if first_batch and g_iter == 0:
                                print(f"\n🔍 Debug: Diversity loss")
                                print(f"   Value: {g_diversity_loss.item():.6f}, weight: {diversity_weight}")
                            
                            # Debug: Check diversity loss
                            if torch.isnan(g_diversity_loss).any() or torch.isinf(g_diversity_loss).any():
                                print(f"🔴 Epoch {epoch+1}, Batch {i}, G_iter {g_iter}: Diversity loss has NaN/Inf!")
                                print(f"   Diversity loss value: {g_diversity_loss.item():.6f}")
                            
                            g_loss_unscaled = g_adversarial_loss + diversity_weight * g_diversity_loss
                        else:
                            g_loss_unscaled = g_adversarial_loss
                        
                        # Debug: Print total loss on first batch
                        if first_batch and g_iter == 0:
                            print(f"\n🔍 Debug: Total G loss")
                            print(f"   g_loss_unscaled: {g_loss_unscaled.item():.6f}")
                        
                        # Debug: Check total G loss
                        if torch.isnan(g_loss_unscaled).any() or torch.isinf(g_loss_unscaled).any():
                            print(f"🔴 Epoch {epoch+1}, Batch {i}, G_iter {g_iter}: G total loss has NaN/Inf!")
                        
                        g_loss = g_loss_unscaled / accumulation_steps  # Scale for accumulation

                    scaler.scale(g_loss).backward()
                    
                    # Debug: Check gradients immediately after backward on first batch
                    if first_batch and g_iter == 0:
                        print(f"\n🔍 Debug: After backward pass")
                        # Check first few generator parameters
                        for name, param in list(generator.named_parameters())[:3]:
                            if param.grad is not None:
                                grad_has_nan = torch.isnan(param.grad).any()
                                grad_has_inf = torch.isinf(param.grad).any()
                                print(f"   {name}: grad_norm={param.grad.norm():.6f}, has_nan={grad_has_nan}, has_inf={grad_has_inf}")
                            else:
                                print(f"   {name}: grad=None")
                    
                    # Debug: Check generator gradients after backward
                    if (i + 1) % accumulation_steps == 0 and first_batch:
                        has_nan_grad = False
                        for name, param in generator.named_parameters():
                            if param.grad is not None:
                                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                    if not has_nan_grad:  # Print once
                                        print(f"🔴 Epoch {epoch+1}, Batch {i}, G_iter {g_iter}: NaN/Inf in G gradients!")
                                        print(f"   First bad param: {name}")
                                        has_nan_grad = True
                                    break

                    if (i + 1) % accumulation_steps == 0:
                        # Unscale gradients before clipping
                        scaler.unscale_(g_optimizer)
                        
                        # Clip generator gradients to prevent explosion
                        g_grad_norm = torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=5.0)
                        
                        # Debug: Check gradient norm
                        if first_batch:
                            print(f"   G gradient norm (after clip): {g_grad_norm:.2f}")
                        
                        # Check gradients on first batch of each epoch
                        if first_batch:
                            g_stats = check_gradients(generator, "Generator")
                            print_gradient_stats(g_stats)
                            first_batch = False  # Only check first batch
                        
                        scaler.step(g_optimizer)
                        scaler.update()
                        g_optimizer.zero_grad()
                
                # Adaptive training: check and adjust ratios
                if adaptive_config and (i + 1) % check_interval == 0 and d_total_count > 0:
                    d_accuracy = d_correct_count / d_total_count
                    d_accuracy_history.append(d_accuracy)
                    
                    # Use moving average (last 3 checks) for stability
                    avg_accuracy = np.mean(d_accuracy_history[-3:])
                    
                    # Determine dominance zone
                    thresholds = adaptive_config['accuracy_thresholds']
                    ratios = adaptive_config['training_ratios']
                    
                    if avg_accuracy < thresholds['balanced_min']:
                        # Generator dominates
                        current_d_iters, current_g_iters = ratios['g_dominates']
                        status = "🟢 G dominates"
                    elif avg_accuracy <= thresholds['balanced_max']:
                        # Balanced
                        current_d_iters, current_g_iters = ratios['balanced']
                        status = "⚖️  Balanced"
                    elif avg_accuracy < thresholds['strong_dominance']:
                        # Discriminator dominates
                        current_d_iters, current_g_iters = ratios['d_dominates']
                        status = "🔴 D dominates"
                    else:
                        # Strong discriminator dominance
                        current_d_iters, current_g_iters = ratios['d_strong']
                        status = "🔴🔴 D strong"
                    
                    # Reset counters
                    d_correct_count = 0
                    d_total_count = 0
                    
                    # Log adaptation (only every few checks to avoid spam)
                    if (i + 1) % (check_interval * 5) == 0:
                        print(f"\n📊 Adaptive: D_acc={avg_accuracy:.3f} | {status} | Ratio D:G = {current_d_iters}:{current_g_iters}")

                # Update progress bar with losses
                epoch_loss_d += d_loss.item()
                epoch_loss_g += g_loss.item()
                
                # Show adaptive info in progress bar
                if adaptive_config:
                    progress_bar.set_postfix(
                        D_loss=d_loss.item(), 
                        G_loss=g_loss.item(),
                        ratio=f"{current_d_iters}:{current_g_iters}"
                    )
                else:
                    progress_bar.set_postfix(D_loss=d_loss.item(), G_loss=g_loss.item())

        # Log epoch-level progress
        print(f"Epoch {epoch+1}/{epochs} - D Loss: {epoch_loss_d/len(dataloader):.8f}, G Loss: {epoch_loss_g/len(dataloader):.4f}")

        # Save generated images and models
        if (epoch + 1) % save_after_nepochs == 0:
            print(" ==== saving images ==== ")
            plot_generated_images(noise_dim, generator, epoch + 1, device = device, path_to_results=path_to_results)
            checkpoint_io(path,
                          generator, 
                          discriminator,
                          g_optimizer, 
                          d_optimizer, 
                          device="cpu", 
                          mode = "save", 
                          epoch = epoch)

def pretrain_generator(generator, dataloader, optimizer, criterion, device, noise_dim, pretrain_epochs=20):
    generator.train()
    scaler = amp.GradScaler()  # Initialize mixed precision scaler

    for epoch in range(pretrain_epochs):
        epoch_loss = 0.0

        # Free GPU memory before each epoch
        gc.collect()
        torch.cuda.empty_cache()

        with tqdm(dataloader, desc=f"Pretraining Generator Epoch {epoch+1}/{pretrain_epochs}", unit="batch") as progress_bar:
            for real_images, _ in progress_bar:
                batch_size = real_images.size(0)
                real_images = real_images.to(device)

                # Generate random noise
                noise = torch.randn(batch_size, noise_dim).to(device)

                with torch.amp.autocast('cuda'):  # Enable mixed precision
                    # Generate fake images
                    fake_images = generator(noise)

                    # Pretraining loss (Smooth L1 between fake and real images)
                    loss = criterion(fake_images, real_images)

                # Scale loss and backward pass
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                epoch_loss += loss.item()
                progress_bar.set_postfix(Loss=loss.item())

        print(f"Pretraining Generator Epoch {epoch+1}/{pretrain_epochs} - Loss: {epoch_loss/len(dataloader):.6f}")

