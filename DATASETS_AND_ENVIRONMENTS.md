# Datasets and Environments for 1000-Layer Deep RL

## TL;DR: No Traditional Dataset Required

This paper **does not use a pre-collected dataset**. Instead, it uses **simulated environments** where agents generate their own training data through exploration.

## JaxGCRL Environments

### What is JaxGCRL?

**JaxGCRL** is a GPU-accelerated suite of goal-conditioned RL environments implemented in JAX. It provides:

- **Fast simulation**: Hundreds of millions of steps in hours (GPU-accelerated)
- **Goal-conditioned tasks**: Agent learns to reach commanded goals
- **Self-supervised learning**: No rewards or demonstrations needed
- **Diverse tasks**: Locomotion, navigation, manipulation

### Official Repository

```bash
# The paper's code repository (check the paper website for the link)
# Typically: https://github.com/kvfrans/1000-layer-rl
```

### Environment Categories

#### 1. Locomotion Tasks
- **Ant**: Quadruped robot navigation
- **Humanoid**: Bipedal walking/running
- Variants: Ant Big Maze, Humanoid U-Maze, Humanoid Big Maze

#### 2. Navigation Tasks
- **U-Maze**: Navigate around U-shaped obstacles
- **Big Maze**: Larger, more complex mazes
- **Grid environments**: Discrete navigation

#### 3. Manipulation Tasks
- **Arm Binpick**: Robotic arm picking objects from bins
- **Arm Binpick Hard**: More challenging manipulation

## How Data Collection Works

### Traditional RL (with dataset):
```
1. Collect expert demonstrations → Save to dataset
2. Load dataset → Train policy
3. Deploy policy
```

### Self-Supervised RL (this paper):
```
1. Agent explores environment randomly
2. Collects (state, action, next_state) tuples
3. Stores in replay buffer (online)
4. Trains with contrastive loss (CRL)
5. Repeat: explore → collect → train
```

### Data Generation Pipeline

```python
# Pseudocode for data collection
for episode in range(num_episodes):
    state = env.reset()
    goal = sample_random_goal()

    for step in range(max_steps):
        # Explore (random or learned policy)
        action = policy.sample(state, goal)

        # Collect data
        next_state, reward, done = env.step(action)

        # Store in replay buffer
        replay_buffer.add(state, action, next_state, goal)

        # Train on collected data
        if len(replay_buffer) > batch_size:
            batch = replay_buffer.sample(batch_size)
            loss = train_step(model, batch)

        state = next_state
```

### Key Insight: Hindsight Experience Replay (HER)

Even "failed" trajectories become useful training data:

```python
# Original trajectory (failed to reach goal)
trajectory = [(s0, a0, s1), (s1, a1, s2), ..., (sn-1, an-1, sn)]
original_goal = g_intended
reached_goal = False  # Failed!

# HER relabeling (makes it a "success")
# Relabel with the goal we actually reached
new_goal = sn  # Final state becomes the goal
# Now the trajectory is a "successful" example of reaching new_goal!
replay_buffer.add(trajectory, new_goal, success=True)
```

This dramatically increases **signal density** - every trajectory becomes useful training data.

## Setting Up Environments

### Option 1: JaxGCRL (Original from Paper)

```bash
# Clone the repository
git clone https://github.com/[paper-repo]/jaxgcrl
cd jaxgcrl

# Install dependencies
conda create -n jaxgcrl python=3.10
conda activate jaxgcrl
pip install jax jaxlib mujoco dm_control

# Run example
python train.py --env ant_umaze --depth 64
```

### Option 2: Gymnasium/MuJoCo (Alternative)

Our code already supports Gymnasium environments:

```bash
# Already installed in our conda environment
conda activate deep_model

# Test with Gymnasium
python gymnasium_example.py
```

**Available environments:**
- `Ant-v4`: Quadruped locomotion
- `Humanoid-v4`: Bipedal locomotion
- `HalfCheetah-v4`: 2D running
- `Walker2d-v4`: 2D walking
- `Hopper-v4`: Hopping
- `Pendulum-v1`: Simple control

### Option 3: Install MuJoCo (for full physics)

```bash
conda activate deep_model

# Install MuJoCo
pip install mujoco mujoco-py

# Install additional Gymnasium environments
pip install gymnasium[mujoco]
pip install gymnasium[box2d]
```

## Data Scale in the Paper

### Training Configuration

From the paper's experiments:

| Environment | Steps Collected | Training Time | GPU |
|------------|----------------|---------------|-----|
| Ant U-Maze | ~100M steps | Few hours | Single GPU |
| Humanoid Big Maze | ~200M steps | ~6-12 hours | Single GPU |
| Arm Binpick | ~50M steps | Few hours | Single GPU |

### Batch Size Scaling

The paper tests various batch sizes:
- **Small**: 128
- **Medium**: 256
- **Large**: 512, 1024, 2048

**Key finding**: Deep networks (64+ layers) benefit significantly from large batch sizes, while shallow networks (4 layers) do not.

## Reproducing Paper Results

### Minimal Setup

```python
# Our implementation already supports goal-conditioned RL
from gymnasium_example import DeepRLAgent, collect_episode
import gymnasium as gym

# Create environment
env = gym.make("Ant-v4")

# Create 1024-layer agent
agent = DeepRLAgent(
    state_dim=env.observation_space.shape[0],
    action_dim=env.action_space.shape[0],
    num_layers=512,  # 1024 layers total
    batch_size=256
)

# Collect data and train
for episode in range(1000):
    reward, steps = collect_episode(env, agent)

    # Agent automatically stores data and trains
    if len(agent.replay_buffer) > 256:
        metrics = agent.train_step()
```

### Full Paper Setup (with JaxGCRL)

To exactly replicate the paper, you'll need:

1. **JaxGCRL environments** (check paper's GitHub)
2. **GPU-accelerated simulation** (JAX with GPU)
3. **Large-scale training** (100M+ steps)

```bash
# Expected structure from paper
git clone [paper-repo-url]
cd 1000-layer-rl

# Install JAX with GPU
pip install --upgrade "jax[cuda11_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

# Run paper experiments
python train.py \
    --env humanoid_umaze \
    --depth 1024 \
    --width 256 \
    --batch_size 2048 \
    --num_steps 100000000
```

## Key Differences from Supervised Learning

| Aspect | Supervised Learning | This Paper (Self-Supervised RL) |
|--------|-------------------|--------------------------------|
| **Data Source** | Pre-collected dataset (ImageNet, etc.) | Generated online through exploration |
| **Labels** | Human annotations | Self-generated (HER relabeling) |
| **Data Scale** | Fixed dataset size | Unlimited (generate as needed) |
| **Collection Time** | Months/years of human labeling | Hours of GPU simulation |
| **Signal Density** | Every example is labeled | HER makes every trajectory useful |

## Summary

**Q: Where is the dataset?**
**A: There is no pre-collected dataset!**

The agent:
1. Explores simulated environments (Ant, Humanoid, etc.)
2. Collects its own experience data
3. Uses HER to relabel trajectories
4. Trains on self-generated data
5. Repeats millions of times

**To get started:**
- Use our `gymnasium_example.py` with standard Gymnasium envs
- Or install JaxGCRL from the paper's repository for exact replication
- Agent generates data automatically during training

**Data generation is built into the training loop** - no separate dataset download required!
