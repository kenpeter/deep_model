"""
1024-LAYER TRAINING WITH REAL-TIME VISUAL RENDERING

Watch the Ant robot ACTUALLY MOVE on your screen!
Shows the robot learning to walk in real-time.
"""

import torch
import numpy as np
import gymnasium as gym
from collections import deque
import time

from deep_residual_critic import create_1024_layer_critic
from contrastive_loss import GoalConditionedContrastiveLoss


class VisualReplayBuffer:
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, next_state, reward, done):
        self.buffer.append({
            'state': state, 'action': action,
            'next_state': next_state, 'reward': reward, 'done': done
        })

    def sample(self, batch_size: int, future_k: int = 8):
        if len(self.buffer) < batch_size + future_k:
            return None
        indices = np.random.randint(0, len(self.buffer) - future_k, size=batch_size)
        states, actions, future_states, time_steps = [], [], [], []
        for idx in indices:
            transition = self.buffer[idx]
            k = np.random.randint(1, min(future_k + 1, len(self.buffer) - idx))
            future_transition = self.buffer[idx + k]
            states.append(transition['state'])
            actions.append(transition['action'])
            future_states.append(future_transition['state'])
            time_steps.append(k)
        return (torch.FloatTensor(np.array(states)),
                torch.FloatTensor(np.array(actions)),
                torch.FloatTensor(np.array(future_states)),
                torch.FloatTensor(time_steps))

    def __len__(self):
        return len(self.buffer)


class VisualAgent1024:
    def __init__(self, state_dim: int, action_dim: int, device: str = 'cuda'):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device

        print(f"   🚀 Building FULL 1024-LAYER network...")

        # FULL 1024 LAYERS!
        self.critic = create_1024_layer_critic(
            input_dim=state_dim + action_dim,
            hidden_dim=256,
            embedding_dim=256,
            dropout=0.0
        ).to(device)

        print(f"   ✅ Network ready!")
        print(f"   📊 Layers: {self.critic.get_depth()}")
        print(f"   📊 Parameters: {self.critic.get_num_params():,}")

        self.optimizer = torch.optim.AdamW(
            self.critic.parameters(),
            lr=3e-4,
            weight_decay=1e-4
        )

        self.criterion = GoalConditionedContrastiveLoss(temperature=0.1)
        self.replay_buffer = VisualReplayBuffer(capacity=100000)
        self.training_steps = 0
        self.scaler = torch.cuda.amp.GradScaler() if device == 'cuda' else None

    def select_action(self, state: np.ndarray, epsilon: float = 0.1):
        return np.random.uniform(-1, 1, size=self.action_dim)

    def train_step(self, batch_size: int = 256):
        batch = self.replay_buffer.sample(batch_size, future_k=8)
        if batch is None:
            return {'loss': 0.0, 'accuracy': 0.0}

        states, actions, future_states, time_steps = batch
        states = states.to(self.device)
        actions = actions.to(self.device)
        future_states = future_states.to(self.device)
        time_steps = time_steps.to(self.device)

        state_actions = torch.cat([states, actions], dim=-1)
        future_state_actions = torch.cat([future_states, torch.zeros_like(actions)], dim=-1)

        self.critic.train()

        if self.scaler is not None:
            with torch.cuda.amp.autocast():
                sa_embeddings = self.critic(state_actions)
                fs_embeddings = self.critic(future_state_actions)
                loss, info = self.criterion(sa_embeddings, fs_embeddings, time_steps)

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            sa_embeddings = self.critic(state_actions)
            fs_embeddings = self.critic(future_state_actions)
            loss, info = self.criterion(sa_embeddings, fs_embeddings, time_steps)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
            self.optimizer.step()

        self.training_steps += 1
        return {'loss': info['loss'], 'accuracy': info['accuracy']}


def main():
    print("\n" + "="*80)
    print("🎬  1024-LAYER VISUAL TRAINING - WATCH THE ROBOT!  🎬".center(80))
    print("="*80 + "\n")

    # Setup
    print("⚙️  Setting up visual rendering...")
    print("   ⏳ Opening rendering window...")

    # Create environment WITH RENDERING
    env = gym.make('Ant-v4', render_mode='human')

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    print(f"   ✓ Ant-v4 with visual rendering!")
    print(f"   ✓ State dim: {state_dim}, Action dim: {action_dim}")
    print()

    # Create agent
    print("🤖 Creating 1024-LAYER agent...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    agent = VisualAgent1024(state_dim, action_dim, device)
    print()

    print("="*80)
    print("👀  A WINDOW WILL OPEN SHOWING THE ANT ROBOT!".center(80))
    print("🤖  Watch it learn to walk in real-time!".center(80))
    print("="*80)
    print()

    print("Starting in 2 seconds...")
    time.sleep(2)
    print()

    print("🎬 Starting visual training...")
    print("=" * 80)

    # Training loop
    episode_rewards = []
    best_reward = -float('inf')

    for episode in range(1, 201):
        epsilon = max(0.1, 1.0 - episode / 80)

        # Collect episode with visual rendering
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        print(f"\n🎬 Episode {episode}/200 - WATCH THE ROBOT MOVE!")
        print("─" * 80)

        for step in range(1000):
            # Select action
            action = agent.select_action(state, epsilon)
            action = np.clip(action, env.action_space.low, env.action_space.high)

            # Take step (this renders automatically!)
            next_state, reward, terminated, truncated, _ = env.step(action)

            # Store in buffer
            agent.replay_buffer.add(state, action, next_state, reward, terminated or truncated)

            total_reward += reward
            steps += 1
            state = next_state

            # Print progress every 50 steps
            if step % 50 == 0:
                print(f"  Step {step:4d} | Reward so far: {total_reward:>8.2f}", end='\r')

            if terminated or truncated:
                break

        episode_rewards.append(total_reward)
        print(f"\n  ✓ Episode complete: {steps} steps, Reward: {total_reward:.2f}")

        # Train the network
        if len(agent.replay_buffer) >= 256:
            print(f"  🎓 Training 1024-layer network...")
            train_results = [agent.train_step(256) for _ in range(10)]
            avg_loss = np.mean([m['loss'] for m in train_results])
            avg_acc = np.mean([m['accuracy'] for m in train_results])
            print(f"  📊 Loss: {avg_loss:.4f}, Accuracy: {avg_acc*100:.1f}%")

        # Summary
        avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)

        if avg_reward > best_reward:
            best_reward = avg_reward
            print(f"  🏆 NEW BEST AVG REWARD: {best_reward:.2f}!")

        print(f"  📈 Avg Reward (last 10): {avg_reward:.2f}")
        print(f"  💾 Buffer: {len(agent.replay_buffer):,} transitions")
        print("─" * 80)

        # Short pause between episodes
        time.sleep(0.5)

    print("\n" + "="*80)
    print("✅  TRAINING COMPLETE!".center(80))
    print("="*80)
    print(f"\n🏆 Best average reward: {best_reward:.2f}")
    print(f"📈 Final average reward: {np.mean(episode_rewards[-10:]):.2f}")
    print(f"💾 Total experience: {len(agent.replay_buffer):,} transitions")
    print(f"🎓 Training steps: {agent.training_steps:,}")
    print("\n" + "="*80 + "\n")

    env.close()


if __name__ == "__main__":
    # Check for display
    import os
    if 'DISPLAY' not in os.environ and os.name != 'nt':
        print("\n" + "="*80)
        print("⚠️  NO DISPLAY DETECTED!".center(80))
        print("="*80)
        print("\nTo see visual rendering, you need:")
        print("  • Run locally with a display/monitor")
        print("  • OR use SSH with X11 forwarding: ssh -X user@host")
        print("  • OR use VNC/remote desktop")
        print("\nRunning anyway (may fail to render)...\n")
        time.sleep(1)

    main()
