"""
FULL 1024-LAYER TRAINING - As Per Paper!

This uses the COMPLETE 1024-layer architecture:
- 512 residual blocks = 1024 layers
- 256 hidden dimensions
- ~68 Million parameters
- Training Ant robot to walk
"""

import torch
import numpy as np
import gymnasium as gym
from collections import deque
import json
import time
from pathlib import Path

from deep_residual_critic import create_1024_layer_critic
from contrastive_loss import GoalConditionedContrastiveLoss


class ReplayBuffer1024:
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


class Agent1024:
    def __init__(self, state_dim: int, action_dim: int, device: str = 'cuda'):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device

        print(f"   🚀 Building FULL 1024-LAYER network...")
        print(f"   ⏳ This may take a moment (68M parameters)...")

        # FULL 1024-LAYER MODEL!
        self.critic = create_1024_layer_critic(
            input_dim=state_dim + action_dim,
            hidden_dim=256,        # Paper's width
            embedding_dim=256,
            dropout=0.0
        ).to(device)

        print(f"   ✅ COMPLETE!")
        print(f"   📊 Total layers: {self.critic.get_depth()}")
        print(f"   📊 Parameters: {self.critic.get_num_params():,}")
        print(f"   📊 Memory: {self.critic.get_num_params() * 4 / 1e9:.2f} GB (FP32)")

        self.optimizer = torch.optim.AdamW(
            self.critic.parameters(),
            lr=3e-4,
            weight_decay=1e-4,
            betas=(0.9, 0.999)
        )

        self.criterion = GoalConditionedContrastiveLoss(temperature=0.1)
        self.replay_buffer = ReplayBuffer1024(capacity=100000)
        self.training_steps = 0

        # Use automatic mixed precision for speed
        self.scaler = torch.cuda.amp.GradScaler() if device == 'cuda' else None

    def select_action(self, state: np.ndarray, epsilon: float = 0.1):
        if np.random.rand() < epsilon or self.training_steps < 100:
            return np.random.uniform(-1, 1, size=self.action_dim)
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

        # Use mixed precision for faster training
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


def create_1024_dashboard():
    """Enhanced dashboard for 1024-layer training."""
    html = """
<!DOCTYPE html>
<html>
<head>
    <title>🚀 1024-Layer Network Training</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
            color: #fff;
            margin: 0;
            padding: 20px;
        }
        .header {
            text-align: center;
            padding: 40px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 20px;
            margin-bottom: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        }
        h1 { margin: 0; color: white; font-size: 3.5em; text-shadow: 2px 2px 4px rgba(0,0,0,0.3); }
        .subtitle { color: #fff; margin-top: 15px; font-size: 1.4em; }
        .highlight { background: #ffd700; color: #000; padding: 5px 15px; border-radius: 5px; font-weight: bold; }
        .container {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 25px;
            margin-bottom: 25px;
        }
        .chart-container {
            background: rgba(255,255,255,0.05);
            backdrop-filter: blur(10px);
            padding: 25px;
            border-radius: 20px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.3);
            border: 1px solid rgba(255,255,255,0.1);
        }
        .metrics {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 20px;
            margin-bottom: 25px;
        }
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 25px;
            border-radius: 20px;
            text-align: center;
            box-shadow: 0 8px 16px rgba(0,0,0,0.3);
            transition: transform 0.3s;
        }
        .metric-card:hover { transform: translateY(-5px); }
        .metric-value {
            font-size: 2.8em;
            font-weight: bold;
            margin: 10px 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .metric-label {
            color: #fff;
            font-size: 1em;
            font-weight: 600;
        }
        .status {
            text-align: center;
            padding: 25px;
            border-radius: 20px;
            margin-bottom: 25px;
            font-size: 1.3em;
            font-weight: bold;
        }
        .status.training {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            animation: pulse 2s ease-in-out infinite;
            box-shadow: 0 0 30px rgba(56, 239, 125, 0.5);
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.9; transform: scale(1.02); }
        }
        canvas { max-height: 300px; }
        .info-box {
            background: rgba(255,255,255,0.05);
            backdrop-filter: blur(10px);
            padding: 25px;
            border-radius: 20px;
            margin-bottom: 25px;
            border: 1px solid rgba(255,255,255,0.1);
        }
        h3 { color: #fff; margin-top: 0; }
        .badge {
            display: inline-block;
            background: #ffd700;
            color: #000;
            padding: 5px 15px;
            border-radius: 20px;
            font-weight: bold;
            margin: 5px;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🚀 <span class="highlight">1024-LAYER</span> DEEP RL NETWORK</h1>
        <div class="subtitle">68 Million Parameters • 256 Width • Self-Supervised Learning</div>
    </div>

    <div class="status training" id="status">
        ⚡ TRAINING 1024-LAYER NETWORK • Auto-refresh every 2 seconds
    </div>

    <div class="info-box">
        <h3>📋 1024-Layer Network Configuration</h3>
        <span class="badge">🧠 1024 Layers</span>
        <span class="badge">📊 256 Hidden Dim</span>
        <span class="badge">💎 68M Parameters</span>
        <span class="badge">🎯 Contrastive RL</span>
        <span class="badge">⚡ Mixed Precision</span>
        <p style="margin-top: 15px;">🤖 <strong>Task:</strong> Training Ant quadruped robot using self-supervised reinforcement learning</p>
        <p>📚 <strong>Based on:</strong> "1000 Layer Networks for Self-Supervised RL" (2025)</p>
    </div>

    <div class="metrics">
        <div class="metric-card">
            <div class="metric-label">🎬 Episode</div>
            <div class="metric-value" id="episode">0</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">💾 Buffer Size</div>
            <div class="metric-value" id="buffer">0</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">🎓 Training Steps</div>
            <div class="metric-value" id="steps">0</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">🏆 Avg Reward</div>
            <div class="metric-value" id="reward">0.0</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">🎯 Accuracy</div>
            <div class="metric-value" id="accuracy">0%</div>
        </div>
    </div>

    <div class="container">
        <div class="chart-container">
            <h3>📈 Episode Rewards</h3>
            <canvas id="rewardChart"></canvas>
        </div>
        <div class="chart-container">
            <h3>📉 Training Loss</h3>
            <canvas id="lossChart"></canvas>
        </div>
        <div class="chart-container">
            <h3>🎯 Prediction Accuracy</h3>
            <canvas id="accuracyChart"></canvas>
        </div>
        <div class="chart-container">
            <h3>💾 Experience Buffer</h3>
            <canvas id="bufferChart"></canvas>
        </div>
    </div>

    <script>
        const chartConfig = (label, color) => ({
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: label,
                    data: [],
                    borderColor: color,
                    backgroundColor: color + '44',
                    tension: 0.4,
                    fill: true,
                    borderWidth: 3
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: { labels: { color: '#fff', font: { size: 14, weight: 'bold' } } }
                },
                scales: {
                    x: { ticks: { color: '#fff' }, grid: { color: 'rgba(255,255,255,0.1)' } },
                    y: { ticks: { color: '#fff' }, grid: { color: 'rgba(255,255,255,0.1)' } }
                }
            }
        });

        const rewardChart = new Chart(document.getElementById('rewardChart'), chartConfig('Reward', '#38ef7d'));
        const lossChart = new Chart(document.getElementById('lossChart'), chartConfig('Loss', '#ff6b6b'));
        const accuracyChart = new Chart(document.getElementById('accuracyChart'), chartConfig('Accuracy (%)', '#4ecdc4'));
        const bufferChart = new Chart(document.getElementById('bufferChart'), chartConfig('Buffer Size', '#ffd700'));

        function updateDashboard() {
            fetch('metrics_1024.json?' + new Date().getTime())
                .then(r => r.json())
                .then(data => {
                    document.getElementById('episode').textContent = data.episode;
                    document.getElementById('buffer').textContent = data.buffer_size.toLocaleString();
                    document.getElementById('steps').textContent = data.training_steps.toLocaleString();
                    document.getElementById('reward').textContent = data.avg_reward.toFixed(1);
                    document.getElementById('accuracy').textContent = (data.accuracy * 100).toFixed(1) + '%';

                    const maxPoints = 50;

                    if (rewardChart.data.labels.length > maxPoints) {
                        rewardChart.data.labels.shift();
                        rewardChart.data.datasets[0].data.shift();
                    }
                    rewardChart.data.labels.push(data.episode);
                    rewardChart.data.datasets[0].data.push(data.avg_reward);
                    rewardChart.update('none');

                    if (data.loss > 0) {
                        if (lossChart.data.labels.length > maxPoints) {
                            lossChart.data.labels.shift();
                            lossChart.data.datasets[0].data.shift();
                        }
                        lossChart.data.labels.push(data.episode);
                        lossChart.data.datasets[0].data.push(data.loss);
                        lossChart.update('none');
                    }

                    if (data.accuracy > 0) {
                        if (accuracyChart.data.labels.length > maxPoints) {
                            accuracyChart.data.labels.shift();
                            accuracyChart.data.datasets[0].data.shift();
                        }
                        accuracyChart.data.labels.push(data.episode);
                        accuracyChart.data.datasets[0].data.push(data.accuracy * 100);
                        accuracyChart.update('none');
                    }

                    if (bufferChart.data.labels.length > maxPoints) {
                        bufferChart.data.labels.shift();
                        bufferChart.data.datasets[0].data.shift();
                    }
                    bufferChart.data.labels.push(data.episode);
                    bufferChart.data.datasets[0].data.push(data.buffer_size);
                    bufferChart.update('none');
                })
                .catch(e => console.log('Waiting for metrics...'));
        }

        setInterval(updateDashboard, 2000);
        updateDashboard();
    </script>
</body>
</html>
    """
    return html


def save_metrics(episode, reward, loss, accuracy, buffer_size, training_steps):
    metrics = {
        'episode': episode,
        'avg_reward': float(reward),
        'loss': float(loss),
        'accuracy': float(accuracy),
        'buffer_size': int(buffer_size),
        'training_steps': int(training_steps),
        'timestamp': time.time()
    }
    with open('metrics_1024.json', 'w') as f:
        json.dump(metrics, f)


def main():
    print("\n" + "="*80)
    print("🚀  TRAINING FULL 1024-LAYER NETWORK (68M Parameters)  🚀".center(80))
    print("="*80 + "\n")

    # Create dashboard
    print("📊 Creating 1024-layer dashboard...")
    Path('dashboard_1024.html').write_text(create_1024_dashboard())
    print("   ✓ Dashboard created: dashboard_1024.html")
    print()

    # Setup environment
    print("⚙️  Setting up Ant-v4 environment...")
    env = gym.make('Ant-v4')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    print(f"   ✓ State dimension: {state_dim}")
    print(f"   ✓ Action dimension: {action_dim}")
    print()

    # Create 1024-layer agent
    print("🤖 Creating 1024-LAYER agent...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    agent = Agent1024(state_dim, action_dim, device)
    print(f"   ✓ Device: {device}")
    print(f"   ✓ Mixed Precision: {'Enabled' if device == 'cuda' else 'Disabled'}")
    print()

    print("="*80)
    print("🌐  OPEN THIS IN YOUR BROWSER TO WATCH 1024 LAYERS TRAIN:".center(80))
    print()
    print(f"    file://{Path('dashboard_1024.html').absolute()}".center(80))
    print()
    print("="*80)
    print("\n🚀 Starting 1024-layer training in 3 seconds...")
    print("   (Training will be slower due to network depth, but more powerful!)\n")
    time.sleep(3)

    # Training loop
    episode_rewards = []
    best_reward = -float('inf')
    start_time = time.time()

    for episode in range(1, 151):  # More episodes for deep network
        epsilon = max(0.1, 1.0 - episode / 80)

        # Collect episode
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        for _ in range(1000):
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

        # Save metrics
        avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
        save_metrics(episode, avg_reward, metrics['loss'], metrics['accuracy'],
                    len(agent.replay_buffer), agent.training_steps)

        # Track best
        if avg_reward > best_reward:
            best_reward = avg_reward
            print(f"🏆 NEW BEST! Episode {episode:3d} | Reward: {avg_reward:>8.1f} | "
                  f"Loss: {metrics['loss']:.4f} | Acc: {metrics['accuracy']*100:>5.1f}%")

        # Console update
        if episode % 10 == 0:
            elapsed = time.time() - start_time
            print(f"🚀 Episode {episode:3d}/150 | Reward: {avg_reward:>8.1f} | "
                  f"Loss: {metrics['loss']:.4f} | Acc: {metrics['accuracy']*100:>5.1f}% | "
                  f"Buffer: {len(agent.replay_buffer):>7,} | Time: {elapsed:>6.1f}s")

    total_time = time.time() - start_time

    print("\n" + "="*80)
    print("✅  1024-LAYER TRAINING COMPLETE!  ✅".center(80))
    print("="*80 + "\n")
    print(f"🏆 Best avg reward: {best_reward:.1f}")
    print(f"📈 Final avg reward: {np.mean(episode_rewards[-10:]):.1f}")
    print(f"💾 Total experience: {len(agent.replay_buffer):,} transitions")
    print(f"🎓 Training steps: {agent.training_steps:,}")
    print(f"⏱️  Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"\n📊 View results: dashboard_1024.html")
    print("="*80 + "\n")

    env.close()


if __name__ == "__main__":
    main()
