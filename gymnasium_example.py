"""
Example integration with Gymnasium environments.
Demonstrates how to use the 1024-layer critic with real RL tasks.

This example implements a simple goal-conditioned RL setup where:
1. Agent collects trajectories in the environment
2. Deep critic learns to predict future states via contrastive learning
3. Emergent behaviors appear at critical depth thresholds
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Tuple, Dict
from collections import deque
import time

from deep_residual_critic import create_1024_layer_critic, StateActionCritic
from contrastive_loss import GoalConditionedContrastiveLoss
from train_deep_rl import DeepRLTrainer


class ReplayBuffer:
    """
    Simple replay buffer for storing and sampling transitions.
    Supports goal-conditioned RL with future state sampling.
    """
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        reward: float,
        done: bool
    ):
        """Add transition to buffer."""
        self.buffer.append((state, action, next_state, reward, done))

    def sample(
        self,
        batch_size: int,
        future_k: int = 8
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample batch with future state pairs.

        Args:
            batch_size: Number of samples
            future_k: How many steps ahead to sample future state

        Returns:
            state_actions: Current (state, action) pairs
            future_states: Future states after k steps
            time_steps: Number of steps to future state
        """
        if len(self.buffer) < batch_size:
            return None

        # Random sampling
        indices = np.random.randint(0, len(self.buffer) - future_k, size=batch_size)

        states, actions, future_states, time_steps = [], [], [], []

        for idx in indices:
            # Current transition
            state, action, _, _, _ = self.buffer[idx]

            # Sample future state (k steps ahead)
            k = np.random.randint(1, min(future_k + 1, len(self.buffer) - idx))
            future_state, _, _, _, _ = self.buffer[idx + k]

            states.append(state)
            actions.append(action)
            future_states.append(future_state)
            time_steps.append(k)

        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.FloatTensor(np.array(actions))
        future_states = torch.FloatTensor(np.array(future_states))
        time_steps = torch.FloatTensor(time_steps)

        # Concatenate state-action
        state_actions = torch.cat([states, actions], dim=-1)

        return state_actions, future_states, time_steps

    def __len__(self):
        return len(self.buffer)


class DeepRLAgent:
    """
    RL Agent using deep residual critic for representation learning.

    The agent:
    1. Collects experience using random or learned policy
    2. Trains deep critic with contrastive learning
    3. Uses learned representations for downstream tasks
    """
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 512,  # 1024 total layers
        batch_size: int = 256,
        learning_rate: float = 3e-4,
        device: str = 'cuda'
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.device = device

        # Create deep critic
        print(f"Creating {num_layers * 2}-layer deep critic...")
        self.critic = StateActionCritic(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            embedding_dim=hidden_dim,
            num_layers=num_layers,
            normalize_output=True
        )

        print(f"Model parameters: {self.critic.get_num_params():,}")
        print(f"Model depth: {self.critic.get_depth()} layers")

        # Create trainer
        self.trainer = DeepRLTrainer(
            model=self.critic,
            learning_rate=learning_rate,
            batch_size=batch_size,
            device=device
        )

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=100000)

        # Training stats
        self.train_steps = 0

    def select_action(self, state: np.ndarray, random_prob: float = 0.1) -> np.ndarray:
        """
        Select action (random for now, can be replaced with policy).

        Args:
            state: Current state
            random_prob: Probability of random action

        Returns:
            action: Selected action
        """
        # For now, use random actions for exploration
        # In practice, you'd use a policy network or learned action selection
        if np.random.rand() < random_prob:
            return np.random.randn(self.action_dim)
        else:
            # Could use learned policy based on critic embeddings
            return np.random.randn(self.action_dim)

    def train_step(self, future_k: int = 8) -> Dict[str, float]:
        """
        Perform one training step on the critic.

        Args:
            future_k: How many steps ahead to sample future states

        Returns:
            Training metrics
        """
        # Sample batch from replay buffer
        batch = self.replay_buffer.sample(self.batch_size, future_k=future_k)

        if batch is None:
            return {'loss': 0.0, 'accuracy': 0.0}

        state_actions, future_states, time_steps = batch

        # Get embeddings
        with torch.no_grad():
            sa_embeddings = self.critic(state_actions)
            fs_embeddings = self.critic(future_states)

        # Train critic
        metrics = self.trainer.train_step(sa_embeddings, fs_embeddings, time_steps)

        self.train_steps += 1
        return metrics

    def save(self, path: str):
        """Save agent checkpoint."""
        self.trainer.save_checkpoint(path)

    def load(self, path: str):
        """Load agent checkpoint."""
        self.trainer.load_checkpoint(path)


def collect_episode(
    env: gym.Env,
    agent: DeepRLAgent,
    max_steps: int = 1000,
    random_prob: float = 1.0
) -> Tuple[float, int]:
    """
    Collect one episode of experience.

    Args:
        env: Gymnasium environment
        agent: RL agent
        max_steps: Maximum steps per episode
        random_prob: Probability of random action

    Returns:
        total_reward: Sum of rewards
        steps: Number of steps taken
    """
    state, _ = env.reset()
    total_reward = 0
    steps = 0

    for _ in range(max_steps):
        # Select action
        action = agent.select_action(state, random_prob=random_prob)

        # Clip action to valid range
        action = np.clip(action, -1, 1)

        # Take step
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Store transition
        agent.replay_buffer.add(state, action, next_state, reward, done)

        total_reward += reward
        steps += 1
        state = next_state

        if done:
            break

    return total_reward, steps


def main():
    """
    Main training loop with Gymnasium environment.
    """
    print("=" * 80)
    print("Deep RL with Gymnasium - 1024 Layer Critic")
    print("=" * 80)

    # Environment
    env_name = "Ant-v4"  # Or try: "HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"

    try:
        env = gym.make(env_name)
        print(f"\nEnvironment: {env_name}")
        print(f"State dimension: {env.observation_space.shape[0]}")
        print(f"Action dimension: {env.action_space.shape[0]}")
    except:
        print(f"\nEnvironment {env_name} not available, using Pendulum-v1")
        env = gym.make("Pendulum-v1")
        print(f"State dimension: {env.observation_space.shape[0]}")
        print(f"Action dimension: {env.action_space.shape[0]}")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # Configuration
    config = {
        'state_dim': state_dim,
        'action_dim': action_dim,
        'hidden_dim': 256,
        'num_layers': 512,  # 1024 layers total
        'batch_size': 256,
        'learning_rate': 3e-4,
        'num_episodes': 100,
        'train_freq': 1,  # Train every N episodes
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")

    # Create agent
    agent = DeepRLAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        device=config['device']
    )

    # Training loop
    print("\nStarting training...")
    episode_rewards = []
    start_time = time.time()

    for episode in range(config['num_episodes']):
        # Collect episode (start with random, gradually reduce)
        random_prob = max(0.1, 1.0 - episode / 50)
        reward, steps = collect_episode(env, agent, random_prob=random_prob)
        episode_rewards.append(reward)

        # Train critic
        if len(agent.replay_buffer) >= config['batch_size'] and episode % config['train_freq'] == 0:
            # Multiple training steps per episode
            train_metrics = []
            for _ in range(10):  # 10 gradient steps
                metrics = agent.train_step(future_k=8)
                train_metrics.append(metrics)

            # Average metrics
            avg_loss = np.mean([m['loss'] for m in train_metrics])
            avg_acc = np.mean([m['accuracy'] for m in train_metrics])

            # Log progress
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(episode_rewards[-10:])
                elapsed = time.time() - start_time
                print(f"Episode {episode + 1}/{config['num_episodes']} | "
                      f"Reward: {avg_reward:.2f} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"Acc: {avg_acc:.4f} | "
                      f"Buffer: {len(agent.replay_buffer)} | "
                      f"Time: {elapsed:.1f}s")

        # Save checkpoint
        if (episode + 1) % 50 == 0:
            agent.save(f"checkpoints/agent_ep{episode + 1}.pt")

    # Final statistics
    print("\n" + "=" * 80)
    print("Training Complete!")
    print(f"Total time: {time.time() - start_time:.2f}s")
    print(f"Average reward (last 20 episodes): {np.mean(episode_rewards[-20:]):.2f}")
    print(f"Buffer size: {len(agent.replay_buffer)}")
    print(f"Training steps: {agent.train_steps}")

    # Save final model
    agent.save("checkpoints/final_agent.pt")

    env.close()


if __name__ == "__main__":
    main()
