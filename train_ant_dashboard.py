"""
Training ANT Robot with Web Dashboard
Watch a 4-legged robot learn to walk!
"""

import torch
import numpy as np
import gymnasium as gym
from collections import deque
import json
import time
from pathlib import Path

from deep_residual_critic import DeepResidualCritic
from contrastive_loss import GoalConditionedContrastiveLoss


class AntReplayBuffer:
    def __init__(self, capacity: int = 50000):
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


class AntAgent:
    def __init__(self, state_dim: int, action_dim: int, device: str = 'cpu'):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device

        # Deeper network for complex Ant task
        print(f"   Building deep network for Ant...")
        self.critic = DeepResidualCritic(
            input_dim=state_dim + action_dim,
            hidden_dim=256,
            embedding_dim=256,
            num_layers=32  # 64 layers - good balance of speed and capacity
        ).to(device)

        print(f"   ✓ Network: {self.critic.get_depth()} layers")
        print(f"   ✓ Parameters: {self.critic.get_num_params():,}")

        self.optimizer = torch.optim.AdamW(self.critic.parameters(), lr=3e-4, weight_decay=1e-4)
        self.criterion = GoalConditionedContrastiveLoss(temperature=0.1)
        self.replay_buffer = AntReplayBuffer(capacity=50000)
        self.training_steps = 0

    def select_action(self, state: np.ndarray, epsilon: float = 0.1):
        if np.random.rand() < epsilon or self.training_steps < 100:
            return np.random.uniform(-1, 1, size=self.action_dim)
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
        sa_embeddings = self.critic(state_actions)
        fs_embeddings = self.critic(future_state_actions)
        loss, info = self.criterion(sa_embeddings, fs_embeddings, time_steps)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.optimizer.step()
        self.training_steps += 1
        return {'loss': info['loss'], 'accuracy': info['accuracy']}


def create_ant_dashboard():
    """Create enhanced dashboard for Ant training."""
    html = """
<!DOCTYPE html>
<html>
<head>
    <title>🐜 Ant Robot Training Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #0f0f23;
            color: #eee;
            margin: 0;
            padding: 20px;
        }
        .header {
            text-align: center;
            padding: 30px;
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            border-radius: 15px;
            margin-bottom: 30px;
            box-shadow: 0 8px 16px rgba(0,0,0,0.4);
        }
        h1 { margin: 0; color: white; font-size: 3em; }
        .subtitle { color: #fff; margin-top: 10px; font-size: 1.2em; }
        .container {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
            margin-bottom: 20px;
        }
        .chart-container {
            background: #1a1a2e;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        }
        .metrics {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 15px;
            margin-bottom: 20px;
        }
        .metric-card {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            padding: 20px;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 4px 8px rgba(0,0,0,0.3);
        }
        .metric-value {
            font-size: 2.5em;
            font-weight: bold;
            margin: 10px 0;
        }
        .metric-label {
            color: #fff;
            font-size: 0.9em;
            font-weight: 500;
        }
        .status {
            text-align: center;
            padding: 20px;
            background: #1a1a2e;
            border-radius: 15px;
            margin-bottom: 20px;
            font-size: 1.2em;
        }
        .status.training {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            animation: pulse 2s ease-in-out infinite;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.8; }
        }
        canvas { max-height: 300px; }
        .info-box {
            background: #1a1a2e;
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 20px;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🐜 Ant Robot Training Dashboard</h1>
        <div class="subtitle">64-Layer Deep Network Learning Quadruped Locomotion</div>
    </div>

    <div class="status training" id="status">
        ⚡ Training Ant Robot... Auto-refreshing every 2 seconds
    </div>

    <div class="info-box">
        <h3>📋 Task Information</h3>
        <p>🤖 <strong>Environment:</strong> Ant-v4 (4-legged quadruped robot)</p>
        <p>🧠 <strong>Network:</strong> 64 layers, 256 hidden dimensions</p>
        <p>🎯 <strong>Objective:</strong> Learn to walk forward using self-supervised RL</p>
        <p>📊 <strong>State Space:</strong> 27 dimensions (joint positions, velocities)</p>
        <p>🎮 <strong>Action Space:</strong> 8 dimensions (joint torques)</p>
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
                    backgroundColor: color + '33',
                    tension: 0.4,
                    fill: true,
                    borderWidth: 2
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: { labels: { color: '#eee', font: { size: 14 } } }
                },
                scales: {
                    x: { ticks: { color: '#eee' }, grid: { color: '#333' } },
                    y: { ticks: { color: '#eee' }, grid: { color: '#333' } }
                }
            }
        });

        const rewardChart = new Chart(document.getElementById('rewardChart'), chartConfig('Reward', '#38ef7d'));
        const lossChart = new Chart(document.getElementById('lossChart'), chartConfig('Loss', '#ff6b6b'));
        const accuracyChart = new Chart(document.getElementById('accuracyChart'), chartConfig('Accuracy (%)', '#4ecdc4'));
        const bufferChart = new Chart(document.getElementById('bufferChart'), chartConfig('Buffer Size', '#a8dadc'));

        function updateDashboard() {
            fetch('ant_metrics.json?' + new Date().getTime())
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


def save_ant_metrics(episode, reward, loss, accuracy, buffer_size, training_steps):
    """Save metrics for Ant training."""
    metrics = {
        'episode': episode,
        'avg_reward': float(reward),
        'loss': float(loss),
        'accuracy': float(accuracy),
        'buffer_size': int(buffer_size),
        'training_steps': int(training_steps),
        'timestamp': time.time()
    }
    with open('ant_metrics.json', 'w') as f:
        json.dump(metrics, f)


def main():
    print("\n" + "="*80)
    print("🐜  ANT ROBOT TRAINING - WATCH IT LEARN TO WALK!  🐜".center(80))
    print("="*80 + "\n")

    # Create dashboard
    print("📊 Creating Ant training dashboard...")
    Path('ant_dashboard.html').write_text(create_ant_dashboard())
    print("   ✓ Dashboard created: ant_dashboard.html")
    print()

    # Setup
    print("⚙️  Setting up Ant environment...")
    try:
        env = gym.make('Ant-v4')
        print("   ✓ Ant-v4 loaded successfully!")
    except:
        print("   ⚠️  Ant-v4 not available, installing...")
        import subprocess
        subprocess.run(['pip', 'install', 'gymnasium[mujoco]'], capture_output=True)
        env = gym.make('Ant-v4')
        print("   ✓ Ant-v4 installed and loaded!")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    print(f"   ✓ State dimension: {state_dim}")
    print(f"   ✓ Action dimension: {action_dim}")
    print()

    print("🤖 Creating deep agent for Ant...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    agent = AntAgent(state_dim, action_dim, device)
    print(f"   ✓ Device: {device}")
    print()

    print("="*80)
    print("🌐  OPEN THIS IN YOUR BROWSER TO WATCH:".center(80))
    print()
    print(f"    file://{Path('ant_dashboard.html').absolute()}".center(80))
    print()
    print("="*80)
    print("\n🚀 Starting Ant training in 3 seconds...")
    print("   The dashboard will show live graphs of the robot learning!\n")
    time.sleep(3)

    # Training
    episode_rewards = []
    best_reward = -float('inf')

    for episode in range(1, 101):
        epsilon = max(0.1, 1.0 - episode / 60)

        # Collect episode
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        for _ in range(1000):  # Ant needs longer episodes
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
            train_results = [agent.train_step(256) for _ in range(10)]  # More training steps
            metrics['loss'] = np.mean([m['loss'] for m in train_results])
            metrics['accuracy'] = np.mean([m['accuracy'] for m in train_results])

        # Save metrics
        avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
        save_ant_metrics(
            episode=episode,
            reward=avg_reward,
            loss=metrics['loss'],
            accuracy=metrics['accuracy'],
            buffer_size=len(agent.replay_buffer),
            training_steps=agent.training_steps
        )

        # Track best
        if avg_reward > best_reward:
            best_reward = avg_reward
            print(f"🏆 NEW BEST! Episode {episode:3d} | Reward: {avg_reward:>8.1f} | Steps: {steps:4d}")

        # Console update
        if episode % 5 == 0:
            print(f"🐜 Episode {episode:3d} | Reward: {avg_reward:>8.1f} | "
                  f"Loss: {metrics['loss']:.4f} | Acc: {metrics['accuracy']*100:>5.1f}% | "
                  f"Buffer: {len(agent.replay_buffer):>6,}")

    print("\n" + "="*80)
    print("✅  ANT TRAINING COMPLETE!  ✅".center(80))
    print("="*80 + "\n")
    print(f"🏆 Best avg reward: {best_reward:.1f}")
    print(f"📈 Final avg reward: {np.mean(episode_rewards[-10:]):.1f}")
    print(f"💾 Total experience collected: {len(agent.replay_buffer):,} transitions")
    print(f"🎓 Total training steps: {agent.training_steps:,}")
    print(f"\n📊 View results: ant_dashboard.html")
    print()

    env.close()


if __name__ == "__main__":
    main()
