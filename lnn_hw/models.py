import torch
import torch.nn as nn
from .cells import CfCCell, LTCCell

class ConvEncoder(nn.Module):
    """A tiny CNN to compress frames [B, T, C, H, W] into features [B, T, D]."""
    def __init__(self, in_channels=2, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.proj = nn.Linear(64, out_dim)

    def forward(self, x_frames):
        # x_frames: [B, T, C, H, W]
        B, T, C, H, W = x_frames.shape
        x = x_frames.reshape(B*T, C, H, W)
        f = self.net(x).reshape(B*T, 64)
        f = self.proj(f)
        f = f.reshape(B, T, -1)
        return f  # [B, T, out_dim]

class CfCNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_classes,
                 tau_levels=16, inv_tau_min=1e2, inv_tau_max=1e6,
                 noise_std=0.0, drift_ppm_per_s=0.0):
        super().__init__()
        self.cell = CfCCell(input_dim=input_dim, hidden_dim=hidden_dim,
                            tau_levels=tau_levels, inv_tau_min=inv_tau_min, inv_tau_max=inv_tau_max,
                            noise_std=noise_std, drift_ppm_per_s=drift_ppm_per_s)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x_seq, dt_s=1e-3, training=True, return_write_cost=False):
        h_seq, h_last, wcost = self.cell(x_seq, dt_s=dt_s, training=training)
        logits = self.head(h_last)  # last-state classifier
        return (logits, wcost) if return_write_cost else logits

class LTCNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_classes,
                 tau_levels=16, inv_tau_min=1e2, inv_tau_max=1e6,
                 noise_std=0.0, drift_ppm_per_s=0.0):
        super().__init__()
        self.cell = LTCCell(input_dim=input_dim, hidden_dim=hidden_dim,
                            tau_levels=tau_levels, inv_tau_min=inv_tau_min, inv_tau_max=inv_tau_max,
                            noise_std=noise_std, drift_ppm_per_s=drift_ppm_per_s)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x_seq, dt_s=1e-3, training=True, return_write_cost=False):
        h_seq, h_last, wcost = self.cell(x_seq, dt_s=dt_s, training=training)
        logits = self.head(h_last)
        return (logits, wcost) if return_write_cost else logits
