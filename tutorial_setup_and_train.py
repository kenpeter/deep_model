"""
COMPLETE TUTORIAL: Setting Up Environment and Training the 1024-Layer Agent

This tutorial shows you step-by-step how to:
1. Set up a Gymnasium environment
2. Create the deep RL agent
3. Let the agent explore and collect data
4. Train the agent on collected data
5. Visualize results

NO DATASET NEEDED - Agent generates its own data!
"""

import torch
import numpy as np
import gymnasium as gym
from typing import Tuple, Dict, List
import time
from collections import deque

from deep_residual_critic import create_1024_layer_critic, DeepResidualCritic
from contrastive_loss import GoalConditionedContrastiveLoss


# ============================================================================
# STEP 1: Simple Replay Buffer (Where Agent Stores Collected Data)
# ============================================================================

class SimpleReplayBuffer:
    """
    Stores experience collected by the agent.
    This is NOT a pre-collected dataset - it's filled during training!
    """
    def __init__(self, capacity: int = 50000):
        self.buffer = deque(maxlen=capacity)
        print(f"Created replay buffer with capacity: {capacity}")

    def add(self, state, action, next_state, reward, done):
        """Add a single transition to the buffer."""
        self.buffer.append({
            'state': state,
            'action': action,
            'next_state': next_state,
            'reward': reward,
            'done': done
        })

    def sample(self, batch_size: int, future_k: int = 8):
        """
        Sample a batch for training.
        Uses Hindsight Experience Replay (HER) logic.
        """
        if len(self.buffer) < batch_size + future_k:
            return None

        # Random indices
        indices = np.random.randint(0, len(self.buffer) - future_k, size=batch_size)

        states = []
        actions = []
        future_states = []
        time_steps = []

        for idx in indices:
            # Current transition
            transition = self.buffer[idx]
            state = transition['state']
            action = transition['action']

            # Sample a future state (k steps ahead)
            k = np.random.randint(1, min(future_k + 1, len(self.buffer) - idx))
            future_transition = self.buffer[idx + k]
            future_state = future_transition['state']

            states.append(state)
            actions.append(action)
            future_states.append(future_state)
            time_steps.append(k)

        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.FloatTensor(np.array(actions))
        future_states = torch.FloatTensor(np.array(future_states))
        time_steps = torch.FloatTensor(time_steps)

        return states, actions, future_states, time_steps

    def __len__(self):
        return len(self.buffer)


# ============================================================================
# STEP 2: Simple Agent That Explores and Learns
# ============================================================================

class DeepRLAgent:
    """
    Complete RL agent that:
    - Explores the environment
    - Collects data in replay buffer
    - Trains on collected data
    """
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 512,  # 1024 total layers
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        print(f"\n{'='*80}")
        print(f"Creating Deep RL Agent")
        print(f"{'='*80}")

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device

        # Create the deep critic network
        print(f"Building {num_layers * 2}-layer network...")
        self.critic = create_1024_layer_critic(
            input_dim=state_dim + action_dim,
            hidden_dim=hidden_dim,
            embedding_dim=hidden_dim
        ).to(device)

        print(f"✓ Model created: {self.critic.get_depth()} layers, {self.critic.get_num_params():,} params")

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.critic.parameters(),
            lr=3e-4,
            weight_decay=1e-4
        )

        # Loss function
        self.criterion = GoalConditionedContrastiveLoss(temperature=0.1)

        # Replay buffer (starts empty!)
        self.replay_buffer = SimpleReplayBuffer(capacity=50000)

        # Statistics
        self.total_steps = 0
        self.training_steps = 0

        print(f"✓ Agent ready to explore and learn!")
        print(f"{'='*80}\n")

    def select_action(self, state: np.ndarray, epsilon: float = 0.1) -> np.ndarray:
        """
        Select action for exploration.

        For now uses random exploration, but you can replace with:
        - Learned policy
        - Goal-conditioned action selection
        - Curiosity-driven exploration
        """
        # Random exploration (epsilon-greedy)
        if np.random.rand() < epsilon or self.training_steps < 100:
            # Pure random exploration
            action = np.random.uniform(-1, 1, size=self.action_dim)
        else:
            # Could use learned policy here
            # For now, still random with some noise
            action = np.random.uniform(-1, 1, size=self.action_dim)

        return action

    def train_step(self, batch_size: int = 256) -> Dict:
        """
        Perform one training step on the critic.
        """
        # Sample batch from replay buffer
        batch = self.replay_buffer.sample(batch_size, future_k=8)

        if batch is None:
            return {'loss': 0.0, 'accuracy': 0.0, 'buffer_size': len(self.replay_buffer)}

        states, actions, future_states, time_steps = batch

        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        future_states = future_states.to(self.device)
        time_steps = time_steps.to(self.device)

        # Concatenate state and action for current state-action pairs
        state_actions = torch.cat([states, actions], dim=-1)

        # For future states, we need dummy actions (zeros)
        # In full implementation, these would be goal-conditioned actions
        dummy_actions = torch.zeros_like(actions)
        future_state_actions = torch.cat([future_states, dummy_actions], dim=-1)

        # Forward pass
        self.critic.train()
        sa_embeddings = self.critic(state_actions)
        fs_embeddings = self.critic(future_state_actions)

        # Compute loss
        loss, info = self.criterion(sa_embeddings, fs_embeddings, time_steps)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)

        # Update weights
        self.optimizer.step()

        self.training_steps += 1

        return {
            'loss': info['loss'],
            'accuracy': info['accuracy'],
            'grad_norm': grad_norm.item(),
            'buffer_size': len(self.replay_buffer),
            'training_steps': self.training_steps
        }


# ============================================================================
# STEP 3: Collect Episode (Agent Explores Environment)
# ============================================================================

def collect_episode(
    env: gym.Env,
    agent: DeepRLAgent,
    max_steps: int = 1000,
    epsilon: float = 1.0,
    render: bool = False
) -> Tuple[float, int]:
    """
    Let the agent explore the environment for one episode.

    The agent:
    1. Takes actions (random or learned)
    2. Observes results
    3. Stores data in replay buffer

    Args:
        env: Gymnasium environment
        agent: RL agent
        max_steps: Maximum steps per episode
        epsilon: Exploration probability (1.0 = fully random)
        render: Whether to render the environment

    Returns:
        total_reward: Sum of rewards received
        steps: Number of steps taken
    """
    state, _ = env.reset()
    total_reward = 0.0
    steps = 0

    for step in range(max_steps):
        # Agent selects action
        action = agent.select_action(state, epsilon=epsilon)

        # Clip action to valid range for the environment
        action = np.clip(action, env.action_space.low, env.action_space.high)

        # Take step in environment
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Store transition in replay buffer (THIS IS KEY!)
        agent.replay_buffer.add(state, action, next_state, reward, done)
        agent.total_steps += 1

        # Update for next iteration
        total_reward += reward
        steps += 1
        state = next_state

        if render:
            env.render()

        if done:
            break

    return total_reward, steps


# ============================================================================
# STEP 4: Main Training Loop (Putting It All Together)
# ============================================================================

def main():
    """
    Complete training pipeline:
    1. Create environment
    2. Create agent
    3. Collect data through exploration
    4. Train on collected data
    5. Repeat!
    """

    print("\n")
    print("*" * 80)
    print("*" + " " * 78 + "*")
    print("*" + "  COMPLETE TUTORIAL: Training 1024-Layer Deep RL Agent".center(78) + "*")
    print("*" + " " * 78 + "*")
    print("*" * 80)
    print("\n")

    # ========================================================================
    # CONFIGURATION
    # ========================================================================

    config = {
        'env_name': 'Pendulum-v1',  # Start with simple environment
        'num_episodes': 50,          # Number of episodes to collect
        'max_steps_per_episode': 200,
        'batch_size': 256,
        'train_frequency': 1,        # Train every N episodes
        'num_train_steps': 10,       # Gradient steps per training
        'hidden_dim': 256,
        'num_layers': 16,            # Start with 32 layers (16 blocks) for speed
        # Use 512 for full 1024 layers: 'num_layers': 512
    }

    print("Configuration:")
    print("-" * 80)
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("-" * 80)
    print()

    # ========================================================================
    # STEP 1: CREATE ENVIRONMENT
    # ========================================================================

    print("STEP 1: Creating Environment")
    print("-" * 80)

    try:
        env = gym.make(config['env_name'])
        print(f"✓ Environment: {config['env_name']}")
        print(f"✓ State dimension: {env.observation_space.shape[0]}")
        print(f"✓ Action dimension: {env.action_space.shape[0]}")
        print(f"✓ Action range: [{env.action_space.low[0]:.1f}, {env.action_space.high[0]:.1f}]")
    except Exception as e:
        print(f"Error creating environment: {e}")
        print("Falling back to Pendulum-v1")
        env = gym.make("Pendulum-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    print()

    # ========================================================================
    # STEP 2: CREATE AGENT
    # ========================================================================

    print("STEP 2: Creating Agent")
    print("-" * 80)

    agent = DeepRLAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers']
    )

    # ========================================================================
    # STEP 3: TRAINING LOOP
    # ========================================================================

    print("STEP 3: Training Loop (Exploration + Learning)")
    print("-" * 80)
    print()

    episode_rewards = []
    training_losses = []
    start_time = time.time()

    for episode in range(config['num_episodes']):
        # ----------------------------------------------------------------------
        # EXPLORATION PHASE: Let agent collect data
        # ----------------------------------------------------------------------

        # Gradually reduce exploration (epsilon decay)
        epsilon = max(0.1, 1.0 - episode / 30)

        # Collect one episode
        reward, steps = collect_episode(
            env,
            agent,
            max_steps=config['max_steps_per_episode'],
            epsilon=epsilon
        )

        episode_rewards.append(reward)

        # ----------------------------------------------------------------------
        # TRAINING PHASE: Train on collected data
        # ----------------------------------------------------------------------

        # Only train if we have enough data
        if len(agent.replay_buffer) >= config['batch_size']:
            if episode % config['train_frequency'] == 0:
                # Perform multiple gradient steps
                train_metrics_list = []
                for _ in range(config['num_train_steps']):
                    metrics = agent.train_step(batch_size=config['batch_size'])
                    train_metrics_list.append(metrics)

                # Average metrics
                avg_loss = np.mean([m['loss'] for m in train_metrics_list])
                avg_accuracy = np.mean([m['accuracy'] for m in train_metrics_list])
                avg_grad_norm = np.mean([m['grad_norm'] for m in train_metrics_list])

                training_losses.append(avg_loss)

                # --------------------------------------------------------------
                # LOGGING
                # --------------------------------------------------------------

                if (episode + 1) % 5 == 0:
                    avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
                    elapsed = time.time() - start_time

                    print(f"Episode {episode + 1}/{config['num_episodes']}")
                    print(f"  Reward (avg 10): {avg_reward:>8.2f}")
                    print(f"  Loss:            {avg_loss:>8.4f}")
                    print(f"  Accuracy:        {avg_accuracy:>8.4f}")
                    print(f"  Grad Norm:       {avg_grad_norm:>8.2f}")
                    print(f"  Buffer Size:     {len(agent.replay_buffer):>8,}")
                    print(f"  Total Steps:     {agent.total_steps:>8,}")
                    print(f"  Epsilon:         {epsilon:>8.2f}")
                    print(f"  Time:            {elapsed:>8.1f}s")
                    print()
        else:
            # Still collecting initial data
            if (episode + 1) % 10 == 0:
                print(f"Episode {episode + 1}: Collecting data... (buffer: {len(agent.replay_buffer)}/{config['batch_size']})")

    # ========================================================================
    # STEP 4: RESULTS
    # ========================================================================

    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)

    total_time = time.time() - start_time

    print(f"\nFinal Statistics:")
    print(f"  Total episodes:       {config['num_episodes']}")
    print(f"  Total steps collected: {agent.total_steps:,}")
    print(f"  Training steps:       {agent.training_steps:,}")
    print(f"  Buffer size:          {len(agent.replay_buffer):,}")
    print(f"  Total time:           {total_time:.1f} seconds")
    print(f"  Average reward (last 10): {np.mean(episode_rewards[-10:]):.2f}")

    if len(training_losses) > 0:
        print(f"  Final loss:           {training_losses[-1]:.4f}")

    print("\n" + "=" * 80)
    print("Key Takeaways:")
    print("=" * 80)
    print("✓ NO dataset needed - agent collected its own data!")
    print(f"✓ Agent explored environment and collected {agent.total_steps:,} transitions")
    print(f"✓ Trained {agent.training_steps:,} times on collected data")
    print("✓ This is SELF-SUPERVISED RL - no rewards or demos required!")
    print("=" * 80)

    env.close()


# ============================================================================
# STEP 5: Different Environment Examples
# ============================================================================

def try_different_environments():
    """
    Show how to use different environments.
    """
    print("\n" + "=" * 80)
    print("Available Environments to Try")
    print("=" * 80)

    environments = [
        ("Pendulum-v1", "Simple continuous control", 3, 1),
        ("CartPole-v1", "Classic discrete control", 4, 1),
        ("MountainCarContinuous-v0", "Continuous mountain car", 2, 1),
        ("Ant-v4", "Quadruped locomotion (complex)", 27, 8),
        ("Humanoid-v4", "Bipedal locomotion (very complex)", 376, 17),
        ("HalfCheetah-v4", "2D running", 17, 6),
    ]

    print("\nEnvironment options:")
    print("-" * 80)
    for name, description, state_dim, action_dim in environments:
        print(f"  {name:30s} - {description:30s} (state:{state_dim:3d}, action:{action_dim:2d})")

    print("\nTo use a different environment, modify the config in main():")
    print("  config['env_name'] = 'Ant-v4'  # For quadruped locomotion")
    print()


if __name__ == "__main__":
    # Run the main training loop
    main()

    # Show other environment options
    try_different_environments()

    print("\n" + "=" * 80)
    print("Next Steps:")
    print("=" * 80)
    print("1. Try different environments (modify env_name in config)")
    print("2. Scale up to 1024 layers (set num_layers=512)")
    print("3. Increase training episodes for better performance")
    print("4. Add visualization of learned behaviors")
    print("=" * 80 + "\n")
