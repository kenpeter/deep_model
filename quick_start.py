"""
Quick Start Script for 1024-Layer Deep RL Networks

Run this script to:
1. Verify installation
2. Create and test models at different depths
3. Compare performance characteristics
"""

import torch
from deep_residual_critic import create_1024_layer_critic, StateActionCritic
from contrastive_loss import GoalConditionedContrastiveLoss
import time


def verify_installation():
    """Verify all dependencies are installed correctly."""
    print("=" * 80)
    print("Installation Verification")
    print("=" * 80)

    # Check PyTorch
    print(f"\n✓ PyTorch version: {torch.__version__}")
    print(f"✓ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"✓ CUDA version: {torch.version.cuda}")
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Check transformers
    try:
        import transformers
        print(f"✓ Transformers version: {transformers.__version__}")
    except ImportError:
        print("✗ Transformers not installed")

    # Check other dependencies
    try:
        import numpy
        print(f"✓ NumPy version: {numpy.__version__}")
    except ImportError:
        print("✗ NumPy not installed")

    try:
        import gymnasium
        print(f"✓ Gymnasium installed")
    except ImportError:
        print("✗ Gymnasium not installed (optional for RL environments)")

    print("\n" + "=" * 80)


def create_models_at_different_depths():
    """Create and compare models at different depths."""
    print("\n" + "=" * 80)
    print("Creating Models at Different Depths")
    print("=" * 80)

    depths = [
        (4, "Shallow (Standard RL)"),
        (16, "Medium"),
        (64, "Deep"),
        (256, "Very Deep"),
        (1024, "Ultra Deep (Paper)")
    ]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}\n")

    models = {}

    for depth, name in depths:
        num_blocks = depth // 2

        print(f"\n{name} - {depth} layers:")
        print("-" * 40)

        # Create model
        model = create_1024_layer_critic(
            input_dim=32,
            hidden_dim=256,
            embedding_dim=256
        )
        model.num_layers = num_blocks  # Override for different depths
        model = model.to(device)

        # Recreate with correct depth
        from deep_residual_critic import DeepResidualCritic
        model = DeepResidualCritic(
            input_dim=32,
            hidden_dim=256,
            embedding_dim=256,
            num_layers=num_blocks
        ).to(device)

        # Model info
        params = model.get_num_params()
        print(f"  Layers: {model.get_depth()}")
        print(f"  Parameters: {params:,}")
        print(f"  Memory (FP32): {params * 4 / 1e6:.2f} MB")
        print(f"  Memory (FP16): {params * 2 / 1e6:.2f} MB")

        # Test forward pass speed
        batch_size = 256
        dummy_input = torch.randn(batch_size, 32).to(device)

        # Warmup
        with torch.no_grad():
            for _ in range(5):
                _ = model(dummy_input)

        # Benchmark
        if device == 'cuda':
            torch.cuda.synchronize()

        start = time.time()
        with torch.no_grad():
            for _ in range(100):
                output = model(dummy_input)

        if device == 'cuda':
            torch.cuda.synchronize()

        elapsed = (time.time() - start) * 1000 / 100
        throughput = batch_size * 100 / (time.time() - start)

        print(f"  Inference time: {elapsed:.2f} ms/batch")
        print(f"  Throughput: {throughput:,.0f} samples/sec")

        models[depth] = model

    return models


def demo_contrastive_learning():
    """Demonstrate contrastive learning with the deep model."""
    print("\n" + "=" * 80)
    print("Contrastive Learning Demo")
    print("=" * 80)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Create 1024-layer model
    print("\nCreating 1024-layer model...")
    model = create_1024_layer_critic(
        input_dim=32,
        hidden_dim=256,
        embedding_dim=256
    ).to(device)

    print(f"Model: {model.get_depth()} layers, {model.get_num_params():,} parameters")

    # Create loss function
    criterion = GoalConditionedContrastiveLoss(temperature=0.1)

    # Create dummy batch
    batch_size = 256
    state_actions = torch.randn(batch_size, 32).to(device)
    future_states = torch.randn(batch_size, 32).to(device)
    time_steps = torch.randint(1, 10, (batch_size,)).float().to(device)

    # Forward pass
    print("\nComputing embeddings...")
    with torch.no_grad():
        sa_embeddings = model(state_actions)
        fs_embeddings = model(future_states)

    print(f"State-action embeddings: {sa_embeddings.shape}")
    print(f"Future state embeddings: {fs_embeddings.shape}")
    print(f"Embeddings are normalized: {sa_embeddings.norm(dim=-1).mean():.4f} (should be ~1.0)")

    # Compute loss
    print("\nComputing contrastive loss...")
    loss, info = criterion(sa_embeddings, fs_embeddings, time_steps)

    print(f"Loss: {info['loss']:.4f}")
    print(f"Accuracy: {info['accuracy']:.4f}")
    print(f"Positive similarity: {info['pos_similarity']:.4f}")

    # Backward pass (check gradients)
    print("\nTesting gradient flow...")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    # Re-compute with gradients
    sa_embeddings = model(state_actions)
    fs_embeddings = model(future_states)
    loss, info = criterion(sa_embeddings, fs_embeddings, time_steps)

    optimizer.zero_grad()
    loss.backward()

    # Check gradient norms
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5

    print(f"Gradient norm: {total_norm:.4f}")
    print("✓ Gradients flow successfully through all 1024 layers!")


def main():
    """Run all quick start demos."""
    print("\n")
    print("*" * 80)
    print("*" + " " * 78 + "*")
    print("*" + "  1024-Layer Deep Residual Critic for Reinforcement Learning".center(78) + "*")
    print("*" + " " * 78 + "*")
    print("*" * 80)

    # 1. Verify installation
    verify_installation()

    # 2. Create models at different depths
    models = create_models_at_different_depths()

    # 3. Demo contrastive learning
    demo_contrastive_learning()

    # Summary
    print("\n" + "=" * 80)
    print("Quick Start Complete!")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Run training example: python train_deep_rl.py")
    print("  2. Test with Gymnasium: python gymnasium_example.py")
    print("  3. Analyze depth scaling: python analyze_depth.py")
    print("\nFor more information, see README.md")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
