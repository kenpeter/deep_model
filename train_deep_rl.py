"""
Training script for 1024-layer Deep Residual Critic
Implements the training methodology from "1000 Layer Networks for Self-Supervised RL"

Key features:
- Large batch sizes (128-2048) that unlock deep network performance
- Contrastive RL (InfoNCE) objective
- Support for goal-conditioned RL
- Gradient clipping for stability
- Mixed precision training for efficiency
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from typing import Dict, Optional, Tuple
import time
from pathlib import Path

from deep_residual_critic import create_1024_layer_critic, DeepResidualCritic
from contrastive_loss import ContrastiveRLLoss, GoalConditionedContrastiveLoss


class DeepRLTrainer:
    """
    Trainer for deep residual RL networks with contrastive learning.

    Args:
        model: Deep residual critic network
        learning_rate: Learning rate (paper uses 3e-4)
        weight_decay: L2 regularization (paper uses 1e-4)
        batch_size: Batch size (paper shows 256-2048 works best with deep networks)
        temperature: Temperature for contrastive loss
        max_grad_norm: Gradient clipping threshold (paper uses 10.0)
        use_amp: Whether to use automatic mixed precision
        device: Device to train on ('cuda' or 'cpu')
    """
    def __init__(
        self,
        model: DeepResidualCritic,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        temperature: float = 0.1,
        max_grad_norm: float = 10.0,
        use_amp: bool = True,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.device = device
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.use_amp = use_amp and device == 'cuda'

        # Optimizer (AdamW as per paper)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )

        # Learning rate scheduler (cosine annealing)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=100000,
            eta_min=1e-6
        )

        # Loss function
        self.criterion = GoalConditionedContrastiveLoss(temperature=temperature)

        # Mixed precision scaler
        self.scaler = GradScaler() if self.use_amp else None

        # Training statistics
        self.step = 0
        self.epoch = 0

    def train_step(
        self,
        state_action_embeddings: torch.Tensor,
        future_state_embeddings: torch.Tensor,
        time_steps: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Perform a single training step.

        Args:
            state_action_embeddings: (s, a) embeddings from replay buffer
            future_state_embeddings: Future state embeddings
            time_steps: Number of steps to future state

        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        self.optimizer.zero_grad()

        # Move data to device
        state_action_embeddings = state_action_embeddings.to(self.device)
        future_state_embeddings = future_state_embeddings.to(self.device)
        if time_steps is not None:
            time_steps = time_steps.to(self.device)

        # Forward pass with automatic mixed precision
        if self.use_amp:
            with autocast():
                loss, info = self.criterion(
                    state_action_embeddings,
                    future_state_embeddings,
                    time_steps
                )
            # Backward pass with gradient scaling
            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.max_grad_norm
            )

            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Standard training without AMP
            loss, info = self.criterion(
                state_action_embeddings,
                future_state_embeddings,
                time_steps
            )
            loss.backward()

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.max_grad_norm
            )

            self.optimizer.step()

        # Update learning rate
        self.scheduler.step()

        # Update statistics
        self.step += 1

        # Return metrics
        metrics = {
            **info,
            'grad_norm': grad_norm.item(),
            'lr': self.scheduler.get_last_lr()[0],
            'step': self.step
        }

        return metrics

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'step': self.step,
            'epoch': self.epoch,
        }
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.step = checkpoint['step']
        self.epoch = checkpoint['epoch']
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"Checkpoint loaded from {path}")
        print(f"Resumed from step {self.step}, epoch {self.epoch}")


def create_dummy_batch(
    batch_size: int,
    state_dim: int,
    action_dim: int,
    device: str = 'cuda'
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create dummy batch for testing.
    In practice, this would come from a replay buffer.
    """
    # Current state-action pairs
    states = torch.randn(batch_size, state_dim, device=device)
    actions = torch.randn(batch_size, action_dim, device=device)
    state_actions = torch.cat([states, actions], dim=-1)

    # Future states (after k steps)
    future_states = torch.randn(batch_size, state_dim, device=device)

    # Time steps to future state
    time_steps = torch.randint(1, 10, (batch_size,), device=device).float()

    return state_actions, future_states, time_steps


def main():
    """
    Example training loop for 1024-layer deep critic.
    """
    print("=" * 80)
    print("Training 1024-Layer Deep Residual Critic for RL")
    print("=" * 80)

    # Configuration
    config = {
        'state_dim': 24,
        'action_dim': 8,
        'hidden_dim': 256,
        'embedding_dim': 256,
        'num_layers': 512,  # 512 blocks = 1024 layers
        'batch_size': 256,  # Paper shows large batches work better with deep networks
        'learning_rate': 3e-4,
        'weight_decay': 1e-4,
        'temperature': 0.1,
        'num_steps': 1000,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }

    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()

    # Create model
    print("Creating 1024-layer model...")
    model = create_1024_layer_critic(
        input_dim=config['state_dim'] + config['action_dim'],
        hidden_dim=config['hidden_dim'],
        embedding_dim=config['embedding_dim']
    )

    print(f"Model created!")
    print(f"  Total parameters: {model.get_num_params():,}")
    print(f"  Total depth: {model.get_depth()} layers")
    print(f"  Memory footprint: ~{model.get_num_params() * 4 / 1e9:.2f} GB (fp32)")
    print()

    # Create trainer
    trainer = DeepRLTrainer(
        model=model,
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        batch_size=config['batch_size'],
        temperature=config['temperature'],
        device=config['device']
    )

    print("Starting training...")
    print(f"Device: {config['device']}")
    print(f"Mixed precision: {trainer.use_amp}")
    print()

    # Training loop
    start_time = time.time()

    for step in range(config['num_steps']):
        # Create dummy batch (in practice, sample from replay buffer)
        state_actions, future_states, time_steps = create_dummy_batch(
            config['batch_size'],
            config['state_dim'],
            config['action_dim'],
            config['device']
        )

        # Get embeddings from model
        with torch.no_grad():
            sa_embeddings = model(state_actions)
            fs_embeddings = model(future_states)

        # Training step
        metrics = trainer.train_step(sa_embeddings, fs_embeddings, time_steps)

        # Log progress
        if (step + 1) % 100 == 0:
            elapsed = time.time() - start_time
            steps_per_sec = (step + 1) / elapsed

            print(f"Step {step + 1}/{config['num_steps']} | "
                  f"Loss: {metrics['loss']:.4f} | "
                  f"Acc: {metrics['accuracy']:.4f} | "
                  f"GradNorm: {metrics['grad_norm']:.2f} | "
                  f"LR: {metrics['lr']:.2e} | "
                  f"Speed: {steps_per_sec:.2f} steps/s")

        # Save checkpoint
        if (step + 1) % 500 == 0:
            trainer.save_checkpoint(f"checkpoints/step_{step + 1}.pt")

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f} seconds")
    print(f"Average speed: {config['num_steps'] / total_time:.2f} steps/s")

    # Final checkpoint
    trainer.save_checkpoint("checkpoints/final.pt")


if __name__ == "__main__":
    main()
