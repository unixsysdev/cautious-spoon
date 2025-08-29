import argparse, os
import torch
from torch.utils.data import DataLoader
from lnn_hw.models import CfCNet, LTCNet
from lnn_hw.utils import train_one_epoch, evaluate
from datasets.neuro_morse import NeuroMorse, collate_pad

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['cfc','ltc'], default='cfc')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--levels', type=int, default=16)
    ap.add_argument('--drift-ppm', type=float, default=0.0)
    ap.add_argument('--noise-std', type=float, default=0.0)
    ap.add_argument('--inv-tau-min', type=float, default=1e2)
    ap.add_argument('--inv-tau-max', type=float, default=1e6)
    ap.add_argument('--samples', type=int, default=4000)
    ap.add_argument('--val-samples', type=int, default=800)
    ap.add_argument('--unit', type=int, default=8, help='Morse time unit (samples per dot)')
    ap.add_argument('--dt-ms', type=float, default=1.0, help='integration step in milliseconds')
    ap.add_argument('--write-cost-lambda', type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dt_s = args.dt_ms / 1000.0

    train_ds = NeuroMorse(split='train', samples=args.samples, unit=args.unit)
    val_ds   = NeuroMorse(split='val',   samples=args.val_samples, unit=args.unit)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_pad, num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, collate_fn=collate_pad, num_workers=2)

    input_dim = 1
    n_classes = 10
    common = dict(tau_levels=args.levels, inv_tau_min=args.inv_tau_min, inv_tau_max=args.inv_tau_max,
                  noise_std=args.noise_std, drift_ppm_per_s=args.drift_ppm)
    if args.model == 'cfc':
        model = CfCNet(input_dim=input_dim, hidden_dim=args.hidden, n_classes=n_classes, **common)
    else:
        model = LTCNet(input_dim=input_dim, hidden_dim=args.hidden, n_classes=n_classes, **common)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs+1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device, dt_s=dt_s,
                                          write_cost_lambda=args.write_cost_lambda)
        va_loss, va_acc = evaluate(model, val_loader, device, dt_s=dt_s)
        print(f"Epoch {epoch:02d}: train loss {tr_loss:.4f}, acc {tr_acc:.3f} | val loss {va_loss:.4f}, acc {va_acc:.3f}")

if __name__ == '__main__':
    main()
