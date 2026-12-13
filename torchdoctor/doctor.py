
"""The Doctor: one object that attaches every monitor and builds the report.

Usage:

    doctor = Doctor(model, optimizer)
    doctor.attach()
    for x, y in loader:
        ...
        loss.backward()
        optimizer.step()
        doctor.record_loss(train=loss)
    print(doctor.report())

When each batch calls the root model in training mode, recording immediately
before or after optimizer.step() uses the same zero-based training loss step
and sampling decision. The clock counts completed optimizer.step() calls.

With optimizer=None only activations, numerics and losses are available.
Call doctor.step() once per training iteration yourself.
"""

import warnings

from .activations import ActivationMonitor
from .core import Clock, merge_findings
from .gradients import GradientMonitor
from .losses import LossMonitor
from .numerics import NumericsMonitor
from .report import health_of, render_report
from .updates import UpdateMonitor


class _LossStepContext:
    """Keep the model's forward hook independent of Doctor and its optimizer."""

    def __init__(self):
        self.last_completed_step = None

    def __call__(self, module, inputs):
        if module.training:
            self.last_completed_step = None


class Doctor:
    def __init__(self, model, optimizer=None, every=10, checks=None, options=None):
        self.model = model
        self.optimizer = optimizer
        self.every = every
        self.options = options or {}

        valid_checks = {
            "activations",
            "gradients",
            "updates",
            "losses",
            "numerics",
        }

        wanted = set(checks) if checks is not None else valid_checks.copy()

        unknown = wanted - valid_checks
        if unknown:
            raise ValueError(f"unknown checks: {sorted(unknown)}")

        if optimizer is None and wanted & {"gradients", "updates"}:
            warnings.warn(
                "No optimizer given: gradient and update checks are disabled."
            )
            wanted -= {"gradients", "updates"}

        self.checks = wanted
        self.clock = Clock()
        self.monitors = {}
        self._optimizer_handles = []
        self._forward_handle = None
        self._loss_context = _LossStepContext()
        self._attached = False

    # ---- lifecycle ------------------------------------------------------

    def _build(self):
        if self.monitors:
            return

        shared = {"clock": self.clock}
        monitors = {}

        def opts(name, **defaults):
            return {
                **defaults,
                **self.options.get(name, {}),
            }

        if "activations" in self.checks:
            monitors["activations"] = ActivationMonitor(
                self.model,
                **shared,
                **opts("activations", every=self.every),
            )

        if "numerics" in self.checks:
            monitors["numerics"] = NumericsMonitor(
                self.model,
                **shared,
                **opts("numerics", every=1),
            )

        if "gradients" in self.checks:
            monitors["gradients"] = GradientMonitor(
                self.model,
                **shared,
                **opts("gradients", every=self.every),
            )

        if "updates" in self.checks:
            monitors["updates"] = UpdateMonitor(
                self.model,
                **shared,
                **opts("updates", every=self.every),
            )

        if "losses" in self.checks:
            monitors["losses"] = LossMonitor(
                **shared,
                **opts("losses", every=1),
            )

        # Only publish the monitors after construction succeeds.
        self.monitors = monitors

    def attach(self):
        if self._attached:
            return

        self._build()
        attempted_monitors = []

        try:
            for monitor in self.monitors.values():
                # Include the current monitor in rollback because attach()
                # itself could fail after registering some hooks.
                attempted_monitors.append(monitor)
                monitor.attach()

            if self.optimizer is not None:
                handle = self.optimizer.register_step_pre_hook(
                    self._before_step
                )
                self._optimizer_handles.append(handle)

                handle = self.optimizer.register_step_post_hook(
                    self._after_step
                )
                self._optimizer_handles.append(handle)

                if "losses" in self.monitors:
                    try:
                        self._forward_handle = self.model.register_forward_pre_hook(
                            self._loss_context
                        )
                    except (AttributeError, RuntimeError, TypeError) as exc:
                        raise RuntimeError(
                            "Cannot register the root model forward pre-hook required "
                            "for optimizer-backed losses. Use a model that supports "
                            "forward pre-hooks or omit 'losses' from checks."
                        ) from exc

            self._attached = True

        except Exception:
            # Roll back all monitors, including a partially attached one.
            for monitor in reversed(attempted_monitors):
                try:
                    monitor.remove()
                except Exception:
                    pass

            # Roll back any optimizer hooks registered before the failure.
            handles = self._optimizer_handles
            self._optimizer_handles = []

            for handle in reversed(handles):
                try:
                    handle.remove()
                except Exception:
                    pass

            self._attached = False
            raise

    def remove(self):
        errors = []

        # Attempt every monitor cleanup, even if one fails.
        for monitor in reversed(list(self.monitors.values())):
            try:
                monitor.remove()
            except Exception as exc:
                errors.append(exc)

        # Attempt every Doctor hook cleanup.
        handles = self._optimizer_handles
        self._optimizer_handles = []
        if self._forward_handle is not None:
            handles.append(self._forward_handle)
            self._forward_handle = None
        self._loss_context.last_completed_step = None

        for handle in reversed(handles):
            try:
                handle.remove()
            except Exception as exc:
                errors.append(exc)

        self._attached = False

        if errors:
            raise errors[0]

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()

    # ---- stepping -------------------------------------------------------

    def _before_step(self, optimizer, args, kwargs):
        self._loss_context.last_completed_step = None
        for monitor in self.monitors.values():
            monitor.before_optimizer_step()

    def _after_step(self, optimizer, args, kwargs):
        for monitor in self.monitors.values():
            monitor.after_optimizer_step()

        completed_step = self.clock.step
        self.step()
        self._loss_context.last_completed_step = completed_step

    def step(self):
        """Finish one training step."""
        self._loss_context.last_completed_step = None
        for monitor in self.monitors.values():
            monitor.end_step()

        self.clock.step += 1

    # ---- user API -------------------------------------------------------

    def record_loss(self, train=None, val=None):
        """Record training loss before or after the optimizer update.

        The completed zero-based update remains current for training loss until
        the next training-mode root model call. Direct forward() calls bypass
        this boundary. Validation uses the clock at recording.
        """
        monitor = self.monitors.get("losses")

        if monitor is not None:
            step = self._loss_context.last_completed_step
            monitor._record_at(self.clock.step if step is None else step, train, val)

    def findings(self):
        collected = []

        for monitor in self.monitors.values():
            collected.extend(monitor.findings())

        return merge_findings(collected)

    def health(self):
        return health_of(self.findings())

    def report(self, width=50):
        return render_report(self.findings(), self.clock.step, width)

    def print_report(self):
        print(self.report())
