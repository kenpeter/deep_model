"""
Web-Based Training Dashboard

Opens a browser window showing:
- Real-time training graphs
- Episode rewards
- Loss curves
- Buffer statistics
- Live training metrics

Run this to see training in your BROWSER!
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


class DashboardReplayBuffer:
    def __init__(self, capacity: int = 10000):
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


class DashboardAgent:
    def __init__(self, state_dim: int, action_dim: int, device: str = 'cpu'):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device

        # Smaller network for faster training visualization
        self.critic = DeepResidualCritic(
            input_dim=state_dim + action_dim,
            hidden_dim=128,
            embedding_dim=128,
            num_layers=8  # 16 layers total
        ).to(device)

        self.optimizer = torch.optim.AdamW(self.critic.parameters(), lr=3e-4, weight_decay=1e-4)
        self.criterion = GoalConditionedContrastiveLoss(temperature=0.1)
        self.replay_buffer = DashboardReplayBuffer(capacity=10000)
        self.training_steps = 0

    def select_action(self, state: np.ndarray, epsilon: float = 0.1):
        return np.random.uniform(-1, 1, size=self.action_dim)

    def train_step(self, batch_size: int = 128):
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


def create_html_dashboard():
    """Create HTML dashboard for live visualization."""
    html = """
<!DOCTYPE html>
<html>
<head>
    <title>Deep RL Training Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #1a1a2e;
            color: #eee;
            margin: 0;
            padding: 20px;
        }
        .header {
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 10px;
            margin-bottom: 30px;
        }
        h1 { margin: 0; color: white; font-size: 2.5em; }
        .subtitle { color: #ddd; margin-top: 10px; }
        .container {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
            margin-bottom: 20px;
        }
        .chart-container {
            background: #16213e;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        }
        .metrics {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 15px;
            margin-bottom: 20px;
        }
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }
        .metric-value {
            font-size: 2em;
            font-weight: bold;
            margin: 10px 0;
        }
        .metric-label {
            color: #ddd;
            font-size: 0.9em;
        }
        .status {
            text-align: center;
            padding: 15px;
            background: #16213e;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .status.training { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }
        canvas { max-height: 300px; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🚀 Deep RL Training Dashboard</h1>
        <div class="subtitle">1024-Layer Network Training Monitor</div>
    </div>

    <div class="status training" id="status">
        ⚡ Training in Progress... Auto-refreshing every 2 seconds
    </div>

    <div class="metrics">
        <div class="metric-card">
            <div class="metric-label">Episode</div>
            <div class="metric-value" id="episode">0</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Buffer Size</div>
            <div class="metric-value" id="buffer">0</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Training Steps</div>
            <div class="metric-value" id="steps">0</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Avg Reward</div>
            <div class="metric-value" id="reward">0.0</div>
        </div>
    </div>

    <div class="container">
        <div class="chart-container">
            <canvas id="rewardChart"></canvas>
        </div>
        <div class="chart-container">
            <canvas id="lossChart"></canvas>
        </div>
        <div class="chart-container">
            <canvas id="accuracyChart"></canvas>
        </div>
        <div class="chart-container">
            <canvas id="bufferChart"></canvas>
        </div>
    </div>

    <script>
        // Initialize charts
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
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: { labels: { color: '#eee' } }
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

        // Update dashboard
        function updateDashboard() {
            fetch('metrics.json?' + new Date().getTime())
                .then(r => r.json())
                .then(data => {
                    document.getElementById('episode').textContent = data.episode;
                    document.getElementById('buffer').textContent = data.buffer_size.toLocaleString();
                    document.getElementById('steps').textContent = data.training_steps.toLocaleString();
                    document.getElementById('reward').textContent = data.avg_reward.toFixed(2);

                    // Update charts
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

        // Auto-refresh
        setInterval(updateDashboard, 2000);
        updateDashboard();
    </script>
</body>
</html>
    """
    return html


def save_metrics(episode, reward, loss, accuracy, buffer_size, training_steps):
    """Save metrics to JSON for dashboard."""
    metrics = {
        'episode': episode,
        'avg_reward': float(reward),
        'loss': float(loss),
        'accuracy': float(accuracy),
        'buffer_size': int(buffer_size),
        'training_steps': int(training_steps),
        'timestamp': time.time()
    }
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f)


def main():
    print("\n" + "="*80)
    print("🌐  WEB DASHBOARD TRAINING".center(80))
    print("="*80 + "\n")

    # Create HTML dashboard
    print("📊 Creating web dashboard...")
    Path('dashboard.html').write_text(create_html_dashboard())
    print("   ✓ Dashboard created: dashboard.html")
    print()

    # Setup
    print("⚙️  Setting up training...")
    env = gym.make('Pendulum-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    agent = DashboardAgent(state_dim, action_dim, device)

    print(f"   ✓ Environment: Pendulum-v1")
    print(f"   ✓ Network: {agent.critic.get_depth()} layers")
    print(f"   ✓ Parameters: {agent.critic.get_num_params():,}")
    print()

    print("="*80)
    print("🚀  OPEN THIS FILE IN YOUR BROWSER:".center(80))
    print()
    print(f"    file://{Path('dashboard.html').absolute()}".center(80))
    print()
    print("="*80)
    print("\n⏳ Starting training in 3 seconds...")
    print("   (The dashboard will auto-update every 2 seconds)\n")
    time.sleep(3)

    # Training
    episode_rewards = []

    for episode in range(1, 101):
        epsilon = max(0.1, 1.0 - episode / 50)

        # Collect episode
        state, _ = env.reset()
        total_reward = 0
        for _ in range(200):
            action = agent.select_action(state, epsilon)
            action = np.clip(action, env.action_space.low, env.action_space.high)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.replay_buffer.add(state, action, next_state, reward, terminated or truncated)
            total_reward += reward
            state = next_state
            if terminated or truncated:
                break

        episode_rewards.append(total_reward)

        # Train
        metrics = {'loss': 0.0, 'accuracy': 0.0}
        if len(agent.replay_buffer) >= 128:
            train_results = [agent.train_step(128) for _ in range(5)]
            metrics['loss'] = np.mean([m['loss'] for m in train_results])
            metrics['accuracy'] = np.mean([m['accuracy'] for m in train_results])

        # Save metrics for dashboard
        avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
        save_metrics(
            episode=episode,
            reward=avg_reward,
            loss=metrics['loss'],
            accuracy=metrics['accuracy'],
            buffer_size=len(agent.replay_buffer),
            training_steps=agent.training_steps
        )

        # Console update
        if episode % 10 == 0:
            print(f"Episode {episode:3d} | Reward: {avg_reward:8.2f} | "
                  f"Loss: {metrics['loss']:.4f} | Acc: {metrics['accuracy']*100:.2f}%")

    print("\n" + "="*80)
    print("✅  TRAINING COMPLETE!".center(80))
    print("="*80 + "\n")
    print(f"📊 View final results in: dashboard.html")
    print(f"📈 Final reward: {np.mean(episode_rewards[-10:]):.2f}")
    print()

    env.close()


if __name__ == "__main__":
    main()
