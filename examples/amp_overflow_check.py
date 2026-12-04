
import torch
import torch.nn as nn

from torchdoctor import Doctor


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))

    model = nn.Linear(4, 1, bias=False).to(device)

    with torch.no_grad():
        model.weight.fill_(0.1)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    doctor = Doctor(model, optimizer, every=1)
    doctor.attach()

    scaler = torch.amp.GradScaler("cuda", init_scale=65536.0)

    x = torch.ones(16, 4, device=device)
    weights_before = model.weight.detach().clone()

    # TEST 1: Deliberately trigger gradient overflow.
    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        predictions = model(x)
        loss = predictions.float().sum() * 2.0

    scale_before = scaler.get_scale()

    print("\n--- Overflow test ---")
    print("Loss:", loss.item())
    print("Loss finite:", torch.isfinite(loss).item())
    print("Scale before:", scale_before)
    print("Doctor steps before:", doctor.clock.step)

    scaler.scale(loss).backward()

    has_nonfinite_grad = any(
        p.grad is not None and not torch.isfinite(p.grad).all()
        for p in model.parameters()
    )

    print("Non-finite gradients detected:", has_nonfinite_grad)

    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()

    scale_after = scaler.get_scale()
    weights_after = model.weight.detach().clone()

    print("Scale after:", scale_after)
    print("Doctor steps after:", doctor.clock.step)
    print("Weights unchanged:", torch.equal(weights_before, weights_after))

    assert torch.isfinite(loss)
    assert has_nonfinite_grad
    assert scale_after < scale_before
    assert doctor.clock.step == 0
    assert torch.equal(weights_before, weights_after)

    print("PASS: Overflow and skipped update verified.")

    # TEST 2: Recover using smaller, finite gradients.
    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        predictions = model(x)
        recovery_loss = predictions.float().mean() * 0.1

    scaler.scale(recovery_loss).backward()

    recovery_has_nonfinite_grad = any(
        p.grad is not None and not torch.isfinite(p.grad).all()
        for p in model.parameters()
    )

    print("\n--- Recovery test ---")
    print("Recovery loss:", recovery_loss.item())
    print("Recovery loss finite:", torch.isfinite(recovery_loss).item())
    print("Recovery gradients finite:", not recovery_has_nonfinite_grad)

    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()

    weights_after_recovery = model.weight.detach().clone()

    print("Scale after recovery:", scaler.get_scale())
    print("Doctor steps after recovery:", doctor.clock.step)
    print(
        "Weights changed:",
        not torch.equal(weights_before, weights_after_recovery)
    )

    assert torch.isfinite(recovery_loss)
    assert not recovery_has_nonfinite_grad
    assert doctor.clock.step == 1
    assert not torch.equal(weights_before, weights_after_recovery)

    print("PASS: Recovery and successful optimizer update verified.")

    doctor.remove()


if __name__ == "__main__":
    main()

