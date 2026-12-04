import torch
import torch.nn as nn


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            3,
            8,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x))


model = SimpleModel()


# Deliberately create a broken condition.
# The large negative bias pushes the convolution output
# toward negative values, which ReLU turns into zeros.
with torch.no_grad():
    model.conv.bias.fill_(-10)


zero_rates = []
hook_handles = []


def my_hook(module, input, output):

    print("HOOK RAN")
    print("Output shape:", output.shape)

    # Diagnostic calculations do not need autograd.
    with torch.no_grad():

        mean = output.mean()

        zero_rate = (
            (output == 0).sum().float()
            / output.numel()
        )

        # Per-channel zero rate.
        # Output shape: [B, C, H, W]
        # Reduce B, H and W, keeping C.
        channel_zero_rates = (
            (output == 0).float()
            .mean(dim=(0, 2, 3))
        )

    print("Mean:", mean.item())
    print("Overall zero rate:", zero_rate.item())
    print("Per-channel zero rates:", channel_zero_rates.tolist())

    zero_rates.append(zero_rate.item())


# Find every ReLU automatically and attach the hook.
for name, module in model.named_modules():

    if isinstance(module, nn.ReLU):

        print("Found ReLU:", name)

        handle = module.register_forward_hook(my_hook)
        hook_handles.append(handle)


x = torch.randn(1, 3, 32, 32)


# Simulate several forward passes.
for step in range(5):

    print(f"\nStep {step + 1}")

    output = model(x)


print("\nOverall zero rates:")
print(zero_rates)


# Remove all hooks.
for handle in hook_handles:
    handle.remove()

hook_handles.clear()

print("\nHooks removed.")