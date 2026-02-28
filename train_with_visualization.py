"""
Training with VISUAL UI - Watch the Agent Learn!

This script shows:
1. Live rendering of the agent in the environment
2. Real-time training metrics
3. Visual progress updates

Run this to SEE the agent training!
"""

import torch
import numpy as np
import gymnasium as gym
from typing import Dict
import time
from collections import deque

from deep_residual_critic import create_1024_layer_critic
from contrastive_loss import GoalConditionedContrastiveLoss


class VisualReplayBuffer:
    """Simple replay buffer for storing transitions."""
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, next_state, reward, done):
        self.buffer.append({
            'state': state,
            'action': action,
            'next_state': next_state,
            'reward': reward,
            'done': done
        })

    def sample(self, batch_size: int, future_k: int = 8):
        if len(self.buffer) < batch_size + future_k:
            return None

        indices = np.random.randint(0, len(self.buffer) - future_k, size=batch_size)

        states, actions, future_states, time_steps = [], [], [], []

        for idx in indices:
            transition = self.buffer[idx]
            state = transition['state']
            action = transition['action']

            k = np.random.randint(1, min(future_k + 1, len(self.buffer) - idx))
            future_transition = self.buffer[idx + k]
            future_state = future_transition['state']

            states.append(state)
            actions.append(action)
            future_states.append(future_state)
            time_steps.append(k)

        states = torch.FloatTensor(np.array(states))
        actions = torch.FloatTensor(np.array(actions))
        future_states = torch.FloatTensor(np.array(future_states))
        time_steps = torch.FloatTensor(time_steps)

        return states, actions, future_states, time_steps

    def __len__(self):
        return len(self.buffer)


class VisualAgent:
    """Agent with training capabilities."""
    def __init__(self, state_dim: int, action_dim: int, device: str = 'cpu'):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device

        # Create smaller network for faster visualization
        self.critic = create_1024_layer_critic(
            input_dim=state_dim + action_dim,
            hidden_dim=256,
            embedding_dim=256
        ).to(device)

        # Simplify to fewer layers for faster training
        from deep_residual_critic import DeepResidualCritic
        self.critic = DeepResidualCritic(
            input_dim=state_dim + action_dim,
            hidden_dim=128,
            embedding_dim=128,
            num_layers=8  # 16 layers for fast visualization
        ).to(device)

        self.optimizer = torch.optim.AdamW(
            self.critic.parameters(),
            lr=3e-4,
            weight_decay=1e-4
        )

        self.criterion = GoalConditionedContrastiveLoss(temperature=0.1)
        self.replay_buffer = VisualReplayBuffer(capacity=10000)
        self.training_steps = 0

    def select_action(self, state: np.ndarray, epsilon: float = 0.1) -> np.ndarray:
        if np.random.rand() < epsilon or self.training_steps < 50:
            return np.random.uniform(-1, 1, size=self.action_dim)
        return np.random.uniform(-1, 1, size=self.action_dim)

    def train_step(self, batch_size: int = 128) -> Dict:
        batch = self.replay_buffer.sample(batch_size, future_k=8)
        if batch is None:
            return {'loss': 0.0, 'accuracy': 0.0}

        states, actions, future_states, time_steps = batch
        states = states.to(self.device)
        actions = actions.to(self.device)
        future_states = future_states.to(self.device)
        time_steps = time_steps.to(self.device)

        state_actions = torch.cat([states, actions], dim=-1)
        dummy_actions = torch.zeros_like(actions)
        future_state_actions = torch.cat([future_states, dummy_actions], dim=-1)

        self.critic.train()
        sa_embeddings = self.critic(state_actions)
        fs_embeddings = self.critic(future_state_actions)

        loss, info = self.criterion(sa_embeddings, fs_embeddings, time_steps)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.optimizer.step()

        self.training_steps += 1

        return {
            'loss': info['loss'],
            'accuracy': info['accuracy'],
            'buffer_size': len(self.replay_buffer)
        }


def print_header():
    """Print fancy header."""
    print("\n" + "="*80)
    print("🎮  VISUAL TRAINING SESSION - WATCH THE AGENT LEARN!  🎮".center(80))
    print("="*80 + "\n")


def print_episode_visual(episode, reward, metrics, epsilon):
    """Print visual progress bar and metrics."""
    # Progress bar
    bar_length = 40
    filled = int(bar_length * episode / 100)
    bar = "█" * filled + "░" * (bar_length - filled)

    print(f"\n{'─'*80}")
    print(f"📊 Episode {episode:3d}/100  [{bar}] {episode}%")
    print(f"{'─'*80}")
    print(f"💰 Reward:       {reward:>10.2f}")
    print(f"📉 Loss:         {metrics.get('loss', 0):>10.4f}")
    print(f"🎯 Accuracy:     {metrics.get('accuracy', 0)*100:>9.2f}%")
    print(f"💾 Buffer:       {metrics.get('buffer_size', 0):>10,}")
    print(f"🔍 Exploration:  {epsilon*100:>9.1f}%")
    print(f"{'─'*80}")


def collect_episode_with_render(env, agent, epsilon, max_steps=200, render_every=20):
    """
    Collect one episode with periodic rendering.

    render_every: Render every N steps (not every step, too slow)
    """
    state, _ = env.reset()
    total_reward = 0.0
    steps = 0

    for step in range(max_steps):
        action = agent.select_action(state, epsilon=epsilon)
        action = np.clip(action, env.action_space.low, env.action_space.high)

        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        agent.replay_buffer.add(state, action, next_state, reward, done)

        total_reward += reward
        steps += 1
        state = next_state

        if done:
            break

    return total_reward, steps


def main():
    """Main training loop with visualization."""
    print_header()

    # Configuration
    print("⚙️  Configuration:")
    print("   • Environment: Pendulum-v1 (Visual)")
    print("   • Network: 16 layers (128 hidden dim)")
    print("   • Episodes: 100")
    print("   • Rendering: Enabled ✓")
    print()

    # Create environment WITH RENDERING
    print("🌍 Creating environment with rendering...")
    env = gym.make('Pendulum-v1', render_mode='human')

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    print(f"   ✓ State dim: {state_dim}")
    print(f"   ✓ Action dim: {action_dim}")
    print()

    # Create agent
    print("🤖 Creating agent...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    agent = VisualAgent(state_dim, action_dim, device=device)
    print(f"   ✓ Network depth: {agent.critic.get_depth()} layers")
    print(f"   ✓ Parameters: {agent.critic.get_num_params():,}")
    print(f"   ✓ Device: {device}")
    print()

    print("🚀 Starting training... Watch the window that opens!")
    print("   (The pendulum will appear in a separate window)")
    print()

    input("Press ENTER to start training...")
    print()

    # Training loop
    episode_rewards = []

    for episode in range(1, 101):
        # Epsilon decay
        epsilon = max(0.1, 1.0 - episode / 50)

        # Collect episode
        reward, steps = collect_episode_with_render(
            env, agent, epsilon, max_steps=200
        )
        episode_rewards.append(reward)

        # Train
        metrics = {'loss': 0.0, 'accuracy': 0.0, 'buffer_size': len(agent.replay_buffer)}
        if len(agent.replay_buffer) >= 128:
            # Multiple training steps
            train_results = []
            for _ in range(5):
                m = agent.train_step(batch_size=128)
                train_results.append(m)

            # Average metrics
            metrics['loss'] = np.mean([m['loss'] for m in train_results])
            metrics['accuracy'] = np.mean([m['accuracy'] for m in train_results])
            metrics['buffer_size'] = len(agent.replay_buffer)

        # Display progress every 5 episodes
        if episode % 5 == 0 or episode == 1:
            avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
            print_episode_visual(episode, avg_reward, metrics, epsilon)

    # Final summary
    print("\n" + "="*80)
    print("🎉  TRAINING COMPLETE!  🎉".center(80))
    print("="*80)
    print(f"\n📈 Final Statistics:")
    print(f"   • Total episodes: 100")
    print(f"   • Buffer size: {len(agent.replay_buffer):,}")
    print(f"   • Training steps: {agent.training_steps:,}")
    print(f"   • Average reward (last 10): {np.mean(episode_rewards[-10:]):.2f}")
    print(f"   • Final loss: {metrics['loss']:.4f}")
    print(f"   • Final accuracy: {metrics['accuracy']*100:.2f}%")
    print("\n" + "="*80 + "\n")

    env.close()


if __name__ == "__main__":
    # Check if display is available
    try:
        import os
        if 'DISPLAY' not in os.environ and os.name != 'nt':
            print("\n⚠️  WARNING: No display detected!")
            print("   To see the visual rendering, you need:")
            print("   1. X11 forwarding enabled (ssh -X)")
            print("   2. Or run locally with a display")
            print("\n   Running in headless mode instead...\n")

            # Fallback to text mode
            print("Running in TEXT mode (no rendering)...")
            exec(open('tutorial_setup_and_train.py').read())
        else:
            main()
    except Exception as e:
        print(f"\n⚠️  Could not start visual mode: {e}")
        print("   Falling back to text mode...\n")
        exec(open('tutorial_setup_and_train.py').read())
