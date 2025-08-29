import torch
import torch.nn as nn
import torch.nn.functional as F
from .hardware import HardwareTauEmulator

def mlp(in_dim, hidden, out_dim, layers=2, act='tanh'):
    assert layers >= 1
    mods = []
    d = in_dim
    for i in range(layers-1):
        mods += [nn.Linear(d, hidden), nn.Tanh() if act=='tanh' else nn.ReLU()]
        d = hidden
    mods += [nn.Linear(d, out_dim)]
    return nn.Sequential(*mods)

class CfCCell(nn.Module):
    """
    Closed-form continuous-time cell:
      h_{t+dt} = exp(-dt * inv_tau) * h_t + (1 - exp(-dt * inv_tau)) * u(x_t, h_t)
    where inv_tau = softplus(tau_net([x_t, h_t])) -> HardwareTauEmulator (quantize + drift).
    """
    def __init__(self, input_dim, hidden_dim,
                 tau_levels=16, inv_tau_min=1e2, inv_tau_max=1e6,
                 noise_std=0.0, drift_ppm_per_s=0.0,
                 u_hidden=128, tau_hidden=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.u_net = mlp(input_dim + hidden_dim, u_hidden, hidden_dim, layers=2, act='tanh')
        self.tau_net = mlp(input_dim + hidden_dim, tau_hidden, hidden_dim, layers=1, act='relu')
        self.tau_hw = HardwareTauEmulator(levels=tau_levels,
                                          inv_tau_min=inv_tau_min, inv_tau_max=inv_tau_max,
                                          noise_std=noise_std, drift_ppm_per_s=drift_ppm_per_s)

    def reset_hw(self):
        self.tau_hw.reset_state()

    def calibrate_hw(self):
        self.tau_hw.calibrate()

    def forward(self, x_seq, h0=None, dt_s=1e-3, training=True):
        """
        x_seq: [B, T, D_in]
        returns: h_seq [B, T, H], last_h [B, H], write_cost scalar
        """
        B, T, D = x_seq.shape
        H = self.hidden_dim
        device = x_seq.device
        h = torch.zeros(B, H, device=device) if h0 is None else h0

        h_seq = []
        self.tau_hw.reset_state()
        write_cost_accum = 0.0

        for t in range(T):
            xt = x_seq[:, t, :]
            z = torch.cat([xt, h], dim=-1)
            inv_tau_raw = F.softplus(self.tau_net(z)) + 1e-6
            inv_tau = self.tau_hw(inv_tau_raw, dt_s=dt_s, training=training)

            u = torch.tanh(self.u_net(z))
            alpha = 1.0 - torch.exp(-inv_tau * dt_s)   # [B, H]
            h = (1.0 - alpha) * h + alpha * u
            h_seq.append(h.unsqueeze(1))

            write_cost_accum = write_cost_accum + self.tau_hw.write_cost(reset=True)

        h_seq = torch.cat(h_seq, dim=1)  # [B, T, H]
        return h_seq, h, write_cost_accum

class LTCCell(nn.Module):
    """
    Minimal LTC-like ODE cell solved by RK4 per step.
    ODE: dh/dt = -inv_tau * h + f(x, h)
    inv_tau: same hardware emulator path as CfC.
    f(x,h) is a small MLP to drive the system.
    """
    def __init__(self, input_dim, hidden_dim,
                 tau_levels=16, inv_tau_min=1e2, inv_tau_max=1e6,
                 noise_std=0.0, drift_ppm_per_s=0.0,
                 f_hidden=128, tau_hidden=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.f_net = mlp(input_dim + hidden_dim, f_hidden, hidden_dim, layers=2, act='tanh')
        self.tau_net = mlp(input_dim + hidden_dim, tau_hidden, hidden_dim, layers=1, act='relu')
        self.tau_hw = HardwareTauEmulator(levels=tau_levels,
                                          inv_tau_min=inv_tau_min, inv_tau_max=inv_tau_max,
                                          noise_std=noise_std, drift_ppm_per_s=drift_ppm_per_s)

    def reset_hw(self):
        self.tau_hw.reset_state()

    def calibrate_hw(self):
        self.tau_hw.calibrate()

    def _f(self, x, h, inv_tau):
        z = torch.cat([x, h], dim=-1)
        drive = torch.tanh(self.f_net(z))
        return -inv_tau * h + drive

    def forward(self, x_seq, h0=None, dt_s=1e-3, training=True, rk_substeps=1):
        """
        x_seq: [B, T, D_in]
        returns: h_seq [B, T, H], last_h [B, H], write_cost scalar
        """
        B, T, D = x_seq.shape
        H = self.hidden_dim
        device = x_seq.device
        h = torch.zeros(B, H, device=device) if h0 is None else h0

        h_seq = []
        self.tau_hw.reset_state()
        write_cost_accum = 0.0

        for t in range(T):
            xt = x_seq[:, t, :]
            z = torch.cat([xt, h], dim=-1)
            inv_tau_raw = torch.nn.functional.softplus(self.tau_net(z)) + 1e-6
            inv_tau = self.tau_hw(inv_tau_raw, dt_s=dt_s, training=training)

            dt = dt_s / rk_substeps
            for _ in range(rk_substeps):
                k1 = self._f(xt, h, inv_tau)
                k2 = self._f(xt, h + 0.5 * dt * k1, inv_tau)
                k3 = self._f(xt, h + 0.5 * dt * k2, inv_tau)
                k4 = self._f(xt, h + dt * k3, inv_tau)
                h = h + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

            h_seq.append(h.unsqueeze(1))
            write_cost_accum = write_cost_accum + self.tau_hw.write_cost(reset=True)

        h_seq = torch.cat(h_seq, dim=1)
        return h_seq, h, write_cost_accum
