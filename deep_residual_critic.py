"""
Deep Residual Critic Network for Self-Supervised RL
Based on "1000 Layer Networks for Self-Supervised RL"

Key Components:
- 1024 layers deep with residual connections
- 256 hidden dimensions (width)
- Layer normalization for stability
- Swish (SiLU) activation
- Designed for Contrastive RL (InfoNCE) objective
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ResidualBlock(nn.Module):
    """
    Single residual block with pre-activation structure.

    Architecture:
        x -> LayerNorm -> Swish -> Linear -> LayerNorm -> Swish -> Linear -> + (residual) -> out
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Initialize weights with small values for deep networks
        nn.init.xavier_uniform_(self.linear1.weight, gain=0.01)
        nn.init.xavier_uniform_(self.linear2.weight, gain=0.01)
        nn.init.zeros_(self.linear1.bias)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connection.

        Args:
            x: Input tensor of shape (batch_size, hidden_dim)

        Returns:
            Output tensor of shape (batch_size, hidden_dim)
        """
        identity = x

        # First transformation
        out = self.norm1(x)
        out = F.silu(out)  # Swish activation
        out = self.linear1(out)
        out = self.dropout(out)

        # Second transformation
        out = self.norm2(out)
        out = F.silu(out)
        out = self.linear2(out)
        out = self.dropout(out)

        # Residual connection
        return out + identity


class DeepResidualCritic(nn.Module):
    """
    Ultra-deep residual critic network for RL.

    This network can scale to 1024+ layers while maintaining stable gradients
    through residual connections and layer normalization.

    Architecture:
        - Input projection: state/action -> hidden_dim
        - N residual blocks (e.g., 1024 layers = 512 blocks)
        - Output projection: hidden_dim -> embedding_dim
        - Optional L2 normalization for contrastive learning

    Args:
        input_dim: Dimension of input (state or state-action concatenation)
        hidden_dim: Hidden dimension (width of network, e.g., 256)
        embedding_dim: Output embedding dimension (for contrastive learning)
        num_layers: Number of residual blocks (total depth = 2 * num_layers)
        dropout: Dropout probability (0.0 = no dropout)
        normalize_output: Whether to L2 normalize the output embeddings
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        embedding_dim: int = 256,
        num_layers: int = 512,  # 512 blocks = 1024 layers
        dropout: float = 0.0,
        normalize_output: bool = True
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.normalize_output = normalize_output

        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # Residual blocks (each block has 2 linear layers)
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        # Output projection
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, embedding_dim)

        # Initialize input and output projections
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the deep network.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Embedding tensor of shape (batch_size, embedding_dim)
            Optionally L2-normalized for contrastive learning
        """
        # Input projection
        out = self.input_proj(x)
        out = self.input_norm(out)
        out = F.silu(out)

        # Pass through all residual blocks
        for block in self.blocks:
            out = block(out)

        # Output projection
        out = self.output_norm(out)
        out = F.silu(out)
        out = self.output_proj(out)

        # Optional L2 normalization for contrastive learning
        if self.normalize_output:
            out = F.normalize(out, p=2, dim=-1)

        return out

    def get_num_params(self) -> int:
        """Return the total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def get_depth(self) -> int:
        """Return the total depth (number of linear layers)."""
        # Each residual block has 2 linear layers, plus input and output projections
        return 2 * self.num_layers + 2


class StateActionCritic(DeepResidualCritic):
    """
    Convenience wrapper for state-action critic.
    Automatically handles concatenation of state and action.
    """
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        embedding_dim: int = 256,
        num_layers: int = 512,
        dropout: float = 0.0,
        normalize_output: bool = True
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        super().__init__(
            input_dim=state_dim + action_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
            normalize_output=normalize_output
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for state-action pair.

        Args:
            state: State tensor of shape (batch_size, state_dim)
            action: Action tensor of shape (batch_size, action_dim)

        Returns:
            Embedding tensor of shape (batch_size, embedding_dim)
        """
        x = torch.cat([state, action], dim=-1)
        return super().forward(x)


def create_1024_layer_critic(
    input_dim: int,
    hidden_dim: int = 256,
    embedding_dim: int = 256,
    dropout: float = 0.0
) -> DeepResidualCritic:
    """
    Factory function to create a 1024-layer deep critic.

    Args:
        input_dim: Input dimension
        hidden_dim: Hidden dimension (default: 256 as per paper)
        embedding_dim: Output embedding dimension
        dropout: Dropout probability

    Returns:
        DeepResidualCritic with 1024 layers (512 residual blocks)
    """
    return DeepResidualCritic(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        num_layers=512,  # 512 blocks = 1024 layers
        dropout=dropout,
        normalize_output=True
    )


if __name__ == "__main__":
    # Example usage
    print("Creating 1024-layer Deep Residual Critic...")

    # Create model for state-action input
    state_dim = 24  # Example: Ant-v4 has 27-dim state
    action_dim = 8  # Example: Ant-v4 has 8-dim action

    model = create_1024_layer_critic(
        input_dim=state_dim + action_dim,
        hidden_dim=256,
        embedding_dim=256
    )

    print(f"Model created!")
    print(f"Total layers: {model.get_depth()}")
    print(f"Total parameters: {model.get_num_params():,}")
    print(f"Hidden dimension: {model.hidden_dim}")
    print(f"Number of residual blocks: {model.num_layers}")

    # Test forward pass
    batch_size = 32
    dummy_input = torch.randn(batch_size, state_dim + action_dim)

    with torch.no_grad():
        output = model(dummy_input)

    print(f"\nForward pass test:")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output norm (should be ~1.0 if normalized): {output.norm(dim=-1).mean():.4f}")
