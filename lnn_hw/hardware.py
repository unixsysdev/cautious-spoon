import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class HardwareTauEmulator(nn.Module):
    """
    Emulates a hardware path for inverse time constants (1/tau):
    - positivity via softplus applied upstream
    - log-space quantization to `levels`
    - multiplicative programming noise
    - slow multiplicative drift (ppm/s), updated per forward call by Δt
    - write-cost regularizer on commanded quantized values (pre-noise/drift)
    Notes:
      * Drift is tracked per 'unit' (last dimension) and broadcast across batch.
      * We keep a running penalty of |q_t - q_{t-1}| to proxy endurance/write cost.
    """
    def __init__(self, levels=16, inv_tau_min=1e2, inv_tau_max=1e6,
                 noise_std=0.0, drift_ppm_per_s=0.0):
        super().__init__()
        assert levels >= 2, "Need at least 2 quantization levels"
        self.levels = levels
        self.inv_tau_min = inv_tau_min
        self.inv_tau_max = inv_tau_max
        self.noise_std = noise_std
        self.drift_ppm_per_s = drift_ppm_per_s

        # Buffers are created lazily when shape is known
        self.register_buffer("_drift_state", None, persistent=False)
        self.register_buffer("_last_q_cmd", None, persistent=False)
        self.register_buffer("_write_cost_accum", torch.zeros(1), persistent=False)

        # Precompute quantization grid in log-space when bounds/levels change
        self._refresh_grid()

    def _refresh_grid(self):
        grid = torch.logspace(math.log10(self.inv_tau_min),
                              math.log10(self.inv_tau_max),
                              self.levels)
        self.register_buffer("_grid", grid, persistent=False)

    def calibrate(self):
        """Reset drift to 1.0 (no drift)."""
        if self._drift_state is not None:
            self._drift_state.fill_(1.0)

    def reset_state(self):
        """Reset drift, last commanded q, and write-cost accumulator."""
        self._drift_state = None
        self._last_q_cmd = None
        self._write_cost_accum = torch.zeros(1, device=self._grid.device)

    def _ensure_buffers(self, n_units: int, device):
        if (self._drift_state is None) or (self._drift_state.numel() != n_units) or (self._drift_state.device != device):
            self._drift_state = torch.ones(n_units, device=device)
            self._last_q_cmd = None
            self._write_cost_accum = torch.zeros(1, device=device)

    def quantize_log(self, inv_tau_pos: torch.Tensor):
        """Quantize positive values to nearest log-space level within [min, max]."""
        v = inv_tau_pos.clamp(self.inv_tau_min, self.inv_tau_max)
        # Compute nearest neighbor in log-space
        v_log = torch.log10(v)
        g_log = torch.log10(self._grid)
        diff_log = (v_log.unsqueeze(-1) - g_log).abs()
        idx = diff_log.argmin(dim=-1)  # [..., N]
        q = self._grid[idx]
        return q

    def forward(self, inv_tau_pos: torch.Tensor, dt_s: float, training: bool = True):
        """
        inv_tau_pos: [..., N] positive unconstrained inverse taus (after softplus upstream).
        dt_s:        time step in seconds (used for drift update).
        Returns:
            inv_tau_effective: [..., N] after quantization, noise, and drift.
        Also updates: write cost accumulator and drift state.
        """
        assert dt_s > 0.0, "dt_s must be positive"
        device = inv_tau_pos.device
        n_units = inv_tau_pos.shape[-1]
        self._ensure_buffers(n_units, device)

        # 1) Log-space quantization (commanded value)
        q_cmd = self.quantize_log(inv_tau_pos)

        # 2) Write-cost accumulation on *commanded* changes
        if self._last_q_cmd is not None:
            denom = self._last_q_cmd.clamp_min(1e-12)
            delta = (q_cmd - self._last_q_cmd).abs() / denom
            self._write_cost_accum += delta.mean()
        self._last_q_cmd = q_cmd.detach()

        # 3) Programming noise (multiplicative, per-batch)
        if self.noise_std > 0.0 and training:
            noise = torch.normal(mean=1.0, std=self.noise_std, size=q_cmd.shape, device=device)
        else:
            noise = 1.0

        # 4) Slow drift update (ppm/s): multiplicative
        if training and self.drift_ppm_per_s != 0.0:
            sigma = (self.drift_ppm_per_s * 1e-6) * dt_s
            step = torch.normal(mean=0.0, std=sigma, size=(n_units,), device=device)
            self._drift_state = self._drift_state * (1.0 + step)
        drift = self._drift_state
        while drift.dim() < q_cmd.dim():
            drift = drift.unsqueeze(0)

        inv_tau_eff = q_cmd * noise * drift
        return inv_tau_eff

    def write_cost(self, reset: bool = True):
        """Return accumulated write-cost (scalar tensor)."""
        val = self._write_cost_accum.clone()
        if reset:
            self._write_cost_accum.zero_()
        return val
