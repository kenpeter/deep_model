"""
Contrastive RL (InfoNCE) Loss Implementation
Based on "1000 Layer Networks for Self-Supervised RL"

The key insight is treating RL as a classification problem:
- Positive samples: transitions that lead to the goal
- Negative samples: random transitions or non-goal transitions

This is more stable than TD-error regression for very deep networks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class InfoNCELoss(nn.Module):
    """
    InfoNCE (Contrastive) loss for self-supervised RL.

    The loss encourages the embeddings of (state, action) pairs that reach
    the goal to be similar to the goal embedding, while being dissimilar
    to non-goal states.

    Args:
        temperature: Temperature parameter for scaling similarities (default: 0.1)
        reduction: 'mean' or 'sum' or 'none' (default: 'mean')
    """
    def __init__(self, temperature: float = 0.1, reduction: str = 'mean'):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(
        self,
        query: torch.Tensor,
        positive: torch.Tensor,
        negatives: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.

        Args:
            query: Query embeddings, shape (batch_size, embedding_dim)
            positive: Positive (goal) embeddings, shape (batch_size, embedding_dim)
            negatives: Negative embeddings, shape (batch_size, num_negatives, embedding_dim)
                      If None, uses in-batch negatives

        Returns:
            Loss scalar (if reduction='mean' or 'sum') or per-sample loss (if reduction='none')
        """
        batch_size = query.shape[0]

        # Compute similarity between query and positive (dot product for normalized embeddings)
        # Shape: (batch_size,)
        pos_sim = torch.sum(query * positive, dim=-1) / self.temperature

        if negatives is not None:
            # Use provided negatives
            # query: (batch_size, embedding_dim)
            # negatives: (batch_size, num_negatives, embedding_dim)
            # neg_sim: (batch_size, num_negatives)
            neg_sim = torch.einsum('bd,bnd->bn', query, negatives) / self.temperature

            # Concatenate positive and negative similarities
            # logits: (batch_size, 1 + num_negatives)
            logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        else:
            # Use in-batch negatives (more efficient)
            # Compute all pairwise similarities
            # Shape: (batch_size, batch_size)
            all_sim = torch.matmul(query, positive.T) / self.temperature

            # The diagonal contains positive pairs, off-diagonal are negatives
            logits = all_sim

        # Compute cross-entropy loss
        # For in-batch negatives: labels are just the diagonal (index = batch index)
        # For explicit negatives: positive is at index 0
        if negatives is not None:
            labels = torch.zeros(batch_size, dtype=torch.long, device=query.device)
        else:
            labels = torch.arange(batch_size, dtype=torch.long, device=query.device)

        loss = F.cross_entropy(logits, labels, reduction=self.reduction)
        return loss


class ContrastiveRLLoss(nn.Module):
    """
    Complete Contrastive RL loss for goal-conditioned RL.

    This loss treats reaching the goal as a classification problem:
    - Query: current (state, action) embedding
    - Positive: embedding of state that reached the goal
    - Negatives: embeddings of states that didn't reach the goal

    Args:
        temperature: Temperature for InfoNCE loss
        distance_scale: Scale factor for distance-based similarity (alternative to dot product)
    """
    def __init__(
        self,
        temperature: float = 0.1,
        distance_scale: float = 1.0
    ):
        super().__init__()
        self.temperature = temperature
        self.distance_scale = distance_scale
        self.infonce = InfoNCELoss(temperature=temperature)

    def forward(
        self,
        current_embeddings: torch.Tensor,
        goal_embeddings: torch.Tensor,
        reached_goal: torch.Tensor,
        use_in_batch: bool = True
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute contrastive RL loss.

        Args:
            current_embeddings: Embeddings of current (s, a) pairs, shape (batch_size, embed_dim)
            goal_embeddings: Embeddings of goal states, shape (batch_size, embed_dim)
            reached_goal: Binary mask indicating which samples reached goal, shape (batch_size,)
            use_in_batch: Whether to use in-batch negatives (more efficient)

        Returns:
            loss: Scalar loss value
            info: Dictionary with additional information (accuracy, etc.)
        """
        if use_in_batch:
            # Use all in-batch samples as negatives
            loss = self.infonce(current_embeddings, goal_embeddings)

            # Compute accuracy (for monitoring)
            with torch.no_grad():
                similarities = torch.matmul(
                    current_embeddings,
                    goal_embeddings.T
                ) / self.temperature
                predictions = similarities.argmax(dim=-1)
                labels = torch.arange(
                    current_embeddings.shape[0],
                    device=current_embeddings.device
                )
                accuracy = (predictions == labels).float().mean()
        else:
            # Separate positive and negative samples
            positive_mask = reached_goal.bool()
            negative_mask = ~positive_mask

            if positive_mask.sum() == 0 or negative_mask.sum() == 0:
                # Need both positive and negative samples
                return torch.tensor(0.0, device=current_embeddings.device), {
                    'accuracy': 0.0,
                    'num_positives': positive_mask.sum().item(),
                    'num_negatives': negative_mask.sum().item()
                }

            # Select positive samples
            query = current_embeddings[positive_mask]
            positive = goal_embeddings[positive_mask]

            # Select negative samples
            negatives = goal_embeddings[negative_mask]

            # Expand negatives to match query batch size
            # negatives: (num_negatives, embed_dim) -> (num_positives, num_negatives, embed_dim)
            negatives = negatives.unsqueeze(0).expand(query.shape[0], -1, -1)

            loss = self.infonce(query, positive, negatives)

            # Compute accuracy
            with torch.no_grad():
                # Positive similarity
                pos_sim = torch.sum(query * positive, dim=-1)
                # Negative similarities
                neg_sim = torch.einsum('bd,bnd->bn', query, negatives)
                # Prediction: is positive similarity highest?
                accuracy = (pos_sim.unsqueeze(1) > neg_sim).all(dim=1).float().mean()

        info = {
            'loss': loss.item(),
            'accuracy': accuracy.item() if isinstance(accuracy, torch.Tensor) else accuracy,
            'temperature': self.temperature
        }

        return loss, info


class GoalConditionedContrastiveLoss(nn.Module):
    """
    Goal-conditioned contrastive loss that learns to predict future states.

    This version computes the contrastive loss between:
    - Query: (state_t, action_t) embedding
    - Positive: state_{t+k} embedding (future state after k steps)
    - Negatives: random future states from other trajectories

    Args:
        temperature: Temperature for scaling
        future_discount: Discount factor for multi-step prediction (gamma)
    """
    def __init__(
        self,
        temperature: float = 0.1,
        future_discount: float = 0.99
    ):
        super().__init__()
        self.temperature = temperature
        self.future_discount = future_discount
        self.infonce = InfoNCELoss(temperature=temperature)

    def forward(
        self,
        state_action_embeddings: torch.Tensor,
        future_state_embeddings: torch.Tensor,
        time_steps: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute goal-conditioned contrastive loss.

        Args:
            state_action_embeddings: (s_t, a_t) embeddings, shape (batch_size, embed_dim)
            future_state_embeddings: s_{t+k} embeddings, shape (batch_size, embed_dim)
            time_steps: Number of steps k for each sample, shape (batch_size,)
                       Used for discounting if provided

        Returns:
            loss: Scalar loss
            info: Dictionary with metrics
        """
        # Apply discount if time_steps provided
        if time_steps is not None:
            discount_weights = self.future_discount ** time_steps
            # Weight the embeddings (optional)
            future_state_embeddings = future_state_embeddings * discount_weights.unsqueeze(-1)
            # Re-normalize
            future_state_embeddings = F.normalize(future_state_embeddings, p=2, dim=-1)

        # Compute contrastive loss with in-batch negatives
        loss = self.infonce(state_action_embeddings, future_state_embeddings)

        # Compute metrics
        with torch.no_grad():
            similarities = torch.matmul(
                state_action_embeddings,
                future_state_embeddings.T
            ) / self.temperature
            predictions = similarities.argmax(dim=-1)
            labels = torch.arange(
                state_action_embeddings.shape[0],
                device=state_action_embeddings.device
            )
            accuracy = (predictions == labels).float().mean()

            # Average similarity of positive pairs
            pos_similarity = torch.sum(
                state_action_embeddings * future_state_embeddings,
                dim=-1
            ).mean()

        info = {
            'loss': loss.item(),
            'accuracy': accuracy.item(),
            'pos_similarity': pos_similarity.item(),
            'temperature': self.temperature
        }

        return loss, info


if __name__ == "__main__":
    # Test the contrastive losses
    print("Testing Contrastive RL Losses\n")

    batch_size = 32
    embed_dim = 256

    # Create dummy embeddings
    current_emb = F.normalize(torch.randn(batch_size, embed_dim), p=2, dim=-1)
    goal_emb = F.normalize(torch.randn(batch_size, embed_dim), p=2, dim=-1)
    reached_goal = torch.randint(0, 2, (batch_size,)).bool()

    # Test InfoNCE loss
    print("1. InfoNCE Loss (in-batch negatives):")
    infonce = InfoNCELoss(temperature=0.1)
    loss = infonce(current_emb, goal_emb)
    print(f"   Loss: {loss.item():.4f}\n")

    # Test Contrastive RL Loss
    print("2. Contrastive RL Loss:")
    crl_loss = ContrastiveRLLoss(temperature=0.1)
    loss, info = crl_loss(current_emb, goal_emb, reached_goal, use_in_batch=True)
    print(f"   Loss: {info['loss']:.4f}")
    print(f"   Accuracy: {info['accuracy']:.4f}\n")

    # Test Goal-Conditioned Loss
    print("3. Goal-Conditioned Contrastive Loss:")
    gc_loss = GoalConditionedContrastiveLoss(temperature=0.1)
    time_steps = torch.randint(1, 10, (batch_size,))
    loss, info = gc_loss(current_emb, goal_emb, time_steps)
    print(f"   Loss: {info['loss']:.4f}")
    print(f"   Accuracy: {info['accuracy']:.4f}")
    print(f"   Positive similarity: {info['pos_similarity']:.4f}")
