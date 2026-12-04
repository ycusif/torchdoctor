
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchdoctor import Doctor


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    # Build a small model directly on the GPU.
    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    # Attach TorchDoctor to the model and optimizer.
    doctor = Doctor(model, optimizer, every=1)
    doctor.attach()

    # Enable FP16 mixed precision.
    scaler = torch.amp.GradScaler("cuda")

    steps = 20

    for step in range(steps):
        x = torch.randn(64, 128, device=device)
        y = torch.randint(0, 10, (64,), device=device)

        optimizer.zero_grad(set_to_none=True)

        # Forward pass with automatic mixed precision.
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            predictions = model(x)
            loss = F.cross_entropy(predictions, y)

        # Scale loss before backward propagation.
        scaler.scale(loss).backward()

        # Unscale and perform optimizer update if gradients are finite.
        scaler.step(optimizer)
        scaler.update()

        doctor.record_loss(train=loss.detach())

        print(
            f"Step {step + 1}/{steps} | "
            f"Loss: {loss.item():.4f} | "
            f"Scale: {scaler.get_scale():.0f}"
        )

    torch.cuda.synchronize()

    print("\nGPU test completed.")
    print("Optimizer steps observed:", doctor.clock.step)
    print("Training health:", doctor.health())
    print("\n", doctor.report())

    doctor.remove()


if __name__ == "__main__":
    main()
