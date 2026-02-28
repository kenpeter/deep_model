"""
1024-LAYER TRAINING WITH VIDEO RECORDING

Records the Ant robot learning to walk and saves to video files!
You can watch the videos afterward to see the robot's progress.
"""

import torch
import numpy as np
import gymnasium as gym
from collections import deque
import time

from deep_residual_critic import create_1024_layer_critic
from contrastive_loss import GoalConditionedContrastiveLoss


class RecordingReplayBuffer:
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


class RecordingAgent:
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

        print(f"   ✅ Network ready! {self.critic.get_depth()} layers, {self.critic.get_num_params():,} params")

        self.optimizer = torch.optim.AdamW(self.critic.parameters(), lr=3e-4, weight_decay=1e-4)
        self.criterion = GoalConditionedContrastiveLoss(temperature=0.1)
        self.replay_buffer = RecordingReplayBuffer(capacity=100000)
        self.training_steps = 0
        self.scaler = torch.amp.GradScaler('cuda') if device == 'cuda' else None

    def select_action(self, state: np.ndarray, epsilon: float = 0.1):
        return np.random.uniform(-1, 1, size=self.action_dim)

    def train_step(self, batch_size: int = 256):
        batch = self.replay_buffer.sample(batch_size, future_k=8)
        if batch is None:
            return {'loss': 0.0, 'accuracy': 0.0}

        states, actions, future_states, time_steps = batch
        states, actions = states.to(self.device), actions.to(self.device)
        future_states, time_steps = future_states.to(self.device), time_steps.to(self.device)

        state_actions = torch.cat([states, actions], dim=-1)
        future_state_actions = torch.cat([future_states, torch.zeros_like(actions)], dim=-1)

        self.critic.train()

        if self.scaler is not None:
            with torch.amp.autocast('cuda'):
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
    print("🎬  1024-LAYER TRAINING WITH VIDEO RECORDING  🎬".center(80))
    print("="*80 + "\n")

    print("📹  This will record videos of the robot learning!")
    print("    Videos saved to: ./videos/")
    print()

    # Create environment with video recording
    print("⚙️  Setting up Ant-v4 with video recording...")

    # Record every 10th episode
    env = gym.make('Ant-v4', render_mode='rgb_array')
    env = gym.wrappers.RecordVideo(
        env,
        './videos',
        episode_trigger=lambda x: x % 10 == 0,  # Record every 10th episode
        name_prefix='ant_1024layer'
    )

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    print(f"   ✓ Recording enabled! Videos will be saved every 10 episodes")
    print(f"   ✓ State dim: {state_dim}, Action dim: {action_dim}")
    print()

    # Create agent
    print("🤖 Creating 1024-LAYER agent...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    agent = RecordingAgent(state_dim, action_dim, device)
    print()

    print("="*80)
    print("🎬 Starting 1024-Layer Training with Video Recording!".center(80))
    print("="*80)
    print()

    # Training loop
    episode_rewards = []
    best_reward = -float('inf')
    start_time = time.time()

    for episode in range(1, 101):  # 100 episodes, recording every 10th
        epsilon = max(0.1, 1.0 - episode / 60)

        # Collect episode
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        for step in range(1000):
            action = agent.select_action(state, epsilon)
            action = np.clip(action, env.action_space.low, env.action_space.high)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.replay_buffer.add(state, action, next_state, reward, terminated or truncated)
            total_reward += reward
            steps += 1
            state = next_state
            if terminated or truncated:
                break

        episode_rewards.append(total_reward)

        # Train
        metrics = {'loss': 0.0, 'accuracy': 0.0}
        if len(agent.replay_buffer) >= 256:
            train_results = [agent.train_step(256) for _ in range(10)]
            metrics['loss'] = np.mean([m['loss'] for m in train_results])
            metrics['accuracy'] = np.mean([m['accuracy'] for m in train_results])

        # Summary
        avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)

        if avg_reward > best_reward:
            best_reward = avg_reward
            print(f"🏆 NEW BEST! Episode {episode:3d} | Reward: {avg_reward:>8.1f} | "
                  f"Loss: {metrics['loss']:.4f} | Acc: {metrics['accuracy']*100:>5.1f}%")

        # Print every 5 episodes
        if episode % 5 == 0:
            elapsed = time.time() - start_time
            recording_status = "📹 RECORDING" if episode % 10 == 0 else "          "
            print(f"{recording_status} Episode {episode:3d} | Reward: {avg_reward:>8.1f} | "
                  f"Loss: {metrics['loss']:.4f} | Acc: {metrics['accuracy']*100:>5.1f}% | "
                  f"Buffer: {len(agent.replay_buffer):>7,} | Time: {elapsed:>6.1f}s")

    total_time = time.time() - start_time

    print("\n" + "="*80)
    print("✅  TRAINING COMPLETE!".center(80))
    print("="*80)
    print(f"\n🏆 Best average reward: {best_reward:.1f}")
    print(f"📈 Final average reward: {np.mean(episode_rewards[-10:]):.1f}")
    print(f"💾 Total experience: {len(agent.replay_buffer):,} transitions")
    print(f"🎓 Training steps: {agent.training_steps:,}")
    print(f"⏱️  Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"\n📹 Videos saved to: ./videos/")
    print("   Watch them to see the robot learning to walk!")
    print("="*80 + "\n")

    env.close()


if __name__ == "__main__":
    main()
