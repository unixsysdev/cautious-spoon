import argparse, os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from lnn_hw.models import CfCNet, LTCNet, ConvEncoder
from lnn_hw.utils import train_one_epoch, evaluate
from datasets.dvs_gesture import DVSGestureFrames, collate_frames

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=str, default='./data')
    ap.add_argument('--model', choices=['cfc','ltc'], default='cfc')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--levels', type=int, default=16)
    ap.add_argument('--drift-ppm', type=float, default=0.0)
    ap.add_argument('--noise-std', type=float, default=0.0)
    ap.add_argument('--inv-tau-min', type=float, default=1e2)
    ap.add_argument('--inv-tau-max', type=float, default=1e6)
    ap.add_argument('--frames', type=int, default=20)
    ap.add_argument('--downsample', type=float, default=0.25)
    ap.add_argument('--dt-ms', type=float, default=5.0)
    ap.add_argument('--write-cost-lambda', type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dt_s = args.dt_ms / 1000.0

    train_ds = DVSGestureFrames(root=args.root, train=True, frames=args.frames, downsample=args.downsample)
    val_ds   = DVSGestureFrames(root=args.root, train=False, frames=args.frames, downsample=args.downsample)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_frames, num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, collate_fn=collate_frames, num_workers=2)

    # CNN encoder to get per-frame features
    encoder = ConvEncoder(in_channels=2, out_dim=args.hidden//2).to(device)

    # Define a tiny wrapper model that passes encoder features to the temporal cell
    class SeqModel(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        def forward(self, x_frames, dt_s=1e-3, training=True, return_write_cost=False):
            # x_frames: [B, T, C, H, W]
            feats = encoder(x_frames)           # [B, T, D]
            logits, wcost = backbone(feats, dt_s=dt_s, training=training, return_write_cost=True)
            return (logits, wcost) if return_write_cost else logits

    n_classes = 11  # DVS128 Gesture has 11 categories
    common = dict(tau_levels=args.levels, inv_tau_min=args.inv_tau_min, inv_tau_max=args.inv_tau_max,
                  noise_std=args.noise_std, drift_ppm_per_s=args.drift_ppm)

    # Use the encoder output dim (we set out_dim=args.hidden//2 above)
    input_dim = args.hidden // 2

    if args.model == 'cfc':
        backbone = CfCNet(input_dim=input_dim, hidden_dim=args.hidden, n_classes=n_classes, **common).to(device)
    else:
        backbone = LTCNet(input_dim=input_dim, hidden_dim=args.hidden, n_classes=n_classes, **common).to(device)

    model = SeqModel(backbone=backbone, head=None).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(encoder.parameters()), lr=args.lr)

    for epoch in range(1, args.epochs+1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device, dt_s=dt_s,
                                          write_cost_lambda=args.write_cost_lambda)
        va_loss, va_acc = evaluate(model, val_loader, device, dt_s=dt_s)
        print(f"Epoch {epoch:02d}: train loss {tr_loss:.4f}, acc {tr_acc:.3f} | val loss {va_loss:.4f}, acc {va_acc:.3f}")

if __name__ == '__main__':
    main()
