# 1024-Layer Deep Residual Critic for Self-Supervised RL

Implementation of ultra-deep neural networks for Reinforcement Learning based on the paper "1000 Layer Networks for Self-Supervised RL".

## Key Features

- **1024-layer architecture** with residual connections
- **256 hidden dimensions** (width) for efficient parameter scaling
- **Contrastive RL (InfoNCE)** objective for stable training
- **Large batch size support** (128-2048) that unlocks deep network performance
- **Mixed precision training** for efficiency
- **Layer normalization** and **Swish activation** for training stability

## Architecture Overview

### Depth vs Width Scaling

The paper demonstrates that **depth scaling** (more layers) is far more effective than **width scaling** (more neurons per layer):

| Approach | Parameter Efficiency | Performance Gains | Emergent Behaviors |
|----------|---------------------|-------------------|-------------------|
| Width (2048 units) | O(n²) | Marginal | Quantitative |
| Depth (1024 layers) | O(n) | Significant (up to 50×) | Qualitative |

### Network Components

1. **Residual Blocks**: Each block contains:
   - Layer Normalization → Swish → Linear → Layer Normalization → Swish → Linear
   - Residual connection for gradient flow
   - 512 blocks = 1024 layers

2. **Input/Output Projections**:
   - Input: Projects state or state-action to hidden dimension
   - Output: Projects to embedding dimension with optional L2 normalization

3. **Contrastive Learning**:
   - InfoNCE loss treats RL as classification
   - More stable than TD-error regression for deep networks
   - Supports in-batch negatives or explicit negative sampling

## Installation

### Using Conda (Recommended)

```bash
# Create conda environment
conda create -n deep_model python=3.10 -y
conda activate deep_model

# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install transformers==5.2.0 numpy gymnasium tqdm wandb tensorboard
```

## Dataset / Environment

**Important**: This implementation uses **self-supervised RL** - there is **no pre-collected dataset** required!

- Agent explores simulated environments (Ant, Humanoid, etc.)
- Collects its own experience through interaction
- Uses Hindsight Experience Replay (HER) to make all data useful
- Trains with Contrastive RL (InfoNCE) objective

See `DATASETS_AND_ENVIRONMENTS.md` for detailed information about environments and data collection.

## Usage

### 1. Create a 1024-layer Critic

```python
from deep_residual_critic import create_1024_layer_critic

# For state-action input
model = create_1024_layer_critic(
    input_dim=32,      # state_dim + action_dim
    hidden_dim=256,    # Width of network
    embedding_dim=256, # Output embedding size
    dropout=0.0
)

print(f"Total layers: {model.get_depth()}")  # 1026 layers
print(f"Parameters: {model.get_num_params():,}")  # ~66M parameters
```

### 2. Train with Contrastive Loss

```python
from train_deep_rl import DeepRLTrainer
from contrastive_loss import GoalConditionedContrastiveLoss

# Create trainer
trainer = DeepRLTrainer(
    model=model,
    learning_rate=3e-4,
    batch_size=256,     # Large batches work better with deep networks!
    temperature=0.1,
    device='cuda'
)

# Training step
loss, metrics = trainer.criterion(
    state_action_embeddings,  # (batch, embed_dim)
    future_state_embeddings,  # (batch, embed_dim)
    time_steps                # (batch,)
)
```

### 3. Run Training Example

```bash
conda activate deep_model
python train_deep_rl.py
```

This will:
- Create a 1024-layer model (~66M parameters)
- Train with batch size 256 using contrastive learning
- Save checkpoints every 500 steps
- Log training metrics (loss, accuracy, gradient norms)

### 4. Watch Robot Training with Your Eyes (Visual Mode)

See the Ant robot actually moving on your screen while it learns to walk.

**Requirements:**
```bash
pip install mujoco gymnasium[mujoco]
```

**Run visual training:**
```bash
conda activate deep_model
python train_1024_visual.py
```

This opens a **popup window** showing the Ant-v4 robot in real-time. The robot starts moving randomly, then gradually learns to walk as training progresses.

**What you will see:**
- A 3D rendered Ant robot in a MuJoCo physics simulation
- The robot falling and stumbling at first (early episodes)
- Gradually improving movement and coordination
- Terminal shows live stats: episode number, reward, training steps

**Requirements for the window to open:**
- Must have a display/monitor connected (not headless server)
- For remote SSH: use `ssh -X user@host` (X11 forwarding)
- For headless servers: use a VNC or remote desktop session

**Alternative - Simpler Pendulum environment:**
```bash
python train_with_visualization.py
```
Uses Pendulum-v1 instead of Ant. Faster to see improvement, good for testing the setup.

## Model Specifications

### Default Configuration (1024 layers)

```python
{
    'hidden_dim': 256,         # Width of each layer
    'num_layers': 512,         # Residual blocks (512 × 2 = 1024 layers)
    'embedding_dim': 256,      # Output dimension
    'total_depth': 1026,       # Including input/output projections
    'total_params': ~66M,      # Parameter count
    'memory_fp32': ~264 MB,    # Memory in fp32
    'memory_fp16': ~132 MB     # Memory in fp16 (mixed precision)
}
```

### Scaling to Different Depths

```python
from deep_residual_critic import DeepResidualCritic

# 256 layers (128 blocks)
model_256 = DeepResidualCritic(
    input_dim=32,
    hidden_dim=256,
    num_layers=128
)

# 512 layers (256 blocks)
model_512 = DeepResidualCritic(
    input_dim=32,
    hidden_dim=256,
    num_layers=256
)

# 2048 layers (1024 blocks) - even deeper!
model_2048 = DeepResidualCritic(
    input_dim=32,
    hidden_dim=256,
    num_layers=1024
)
```

## Key Insights from the Paper

### 1. Emergent Behaviors at Critical Depths

Performance doesn't scale smoothly - instead, agents unlock new capabilities at specific depth thresholds:

- **Depth 4**: Basic movement (agent falls toward goal)
- **Depth 16**: Walking upright
- **Depth 64**: Complex navigation
- **Depth 256**: Advanced acrobatics (vaulting, complex maneuvers)

### 2. Batch Size Matters (Only for Deep Networks)

- **Shallow networks** (4-16 layers): Batch size 128-2048 → no difference
- **Deep networks** (64+ layers): Larger batches → significant performance boost
- Larger models can "absorb" more information from high-throughput data

### 3. Improved Exploration

Deep networks learn better state representations:
- **Shallow networks**: Simple Euclidean distance (ignores obstacles)
- **Deep networks**: Learn environment topology (understands walls, paths)
- More "spread out" embeddings near the goal

### 4. Linear Parameter Scaling

Unlike width scaling (quadratic), depth scaling is parameter-efficient:
- 2048-width network: ~8.4M params per layer → 67M total (16 layers)
- 1024-layer network: ~66K params per layer → 66M total (1024 layers)

## File Structure

```
deep_model/
├── deep_residual_critic.py   # Core model architecture
├── contrastive_loss.py        # InfoNCE and contrastive RL losses
├── train_deep_rl.py           # Training script with example
├── gymnasium_example.py       # Integration with Gymnasium environments
└── README.md                  # This file
```

## Advanced Usage

### Custom Residual Blocks

```python
from deep_residual_critic import ResidualBlock

# Create custom block with dropout
block = ResidualBlock(hidden_dim=256, dropout=0.1)
```

### State-Action Critic Wrapper

```python
from deep_residual_critic import StateActionCritic

# Automatically handles state-action concatenation
critic = StateActionCritic(
    state_dim=24,
    action_dim=8,
    hidden_dim=256,
    num_layers=512
)

# Forward pass with separate inputs
embedding = critic(state, action)  # Automatically concatenates
```

### Different Contrastive Losses

```python
from contrastive_loss import (
    InfoNCELoss,              # Basic contrastive loss
    ContrastiveRLLoss,        # RL-specific with goal masking
    GoalConditionedContrastiveLoss  # Future state prediction
)

# Basic InfoNCE
loss_fn = InfoNCELoss(temperature=0.1)
loss = loss_fn(query_emb, positive_emb, negative_emb)

# Goal-conditioned (used in paper)
loss_fn = GoalConditionedContrastiveLoss(
    temperature=0.1,
    future_discount=0.99
)
loss, info = loss_fn(current_emb, future_emb, time_steps)
```

## Performance Tips

1. **Use large batch sizes** (256-2048) for deep networks
2. **Enable mixed precision** training for 2× speedup
3. **Gradient clipping** (max_norm=10.0) prevents instability
4. **Cosine learning rate schedule** works well
5. **AdamW optimizer** with weight_decay=1e-4

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{deeprl1000layers,
  title={1000 Layer Networks for Self-Supervised RL},
  author={[Authors]},
  journal={[Journal]},
  year={2024}
}
```

## License

MIT License - see LICENSE file for details

## Requirements

- Python 3.10+
- PyTorch 2.0+
- transformers 5.2.0
- gymnasium (for RL environments)
- CUDA-capable GPU recommended (but works on CPU)
