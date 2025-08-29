import argparse, itertools, csv, time
import torch
from torch.utils.data import DataLoader
from lnn_hw.models import CfCNet, LTCNet
from lnn_hw.utils import train_one_epoch, evaluate
from datasets.neuro_morse import NeuroMorse, collate_pad

def parse_grid(arg):
    return [float(x) if '.' in x or 'e' in x.lower() else int(x) for x in arg.split(',')]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['cfc','ltc'], default='cfc')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--grid-levels', type=str, default='8,16,32')
    ap.add_argument('--grid-drift', type=str, default='0,25,100')
    ap.add_argument('--grid-noise', type=str, default='0.0,0.02')
    ap.add_argument('--dt-ms', type=float, default=1.0)
    ap.add_argument('--write-cost-lambda', type=float, default=0.0)
    ap.add_argument('--samples', type=int, default=4000)
    ap.add_argument('--val-samples', type=int, default=800)
    ap.add_argument('--out', type=str, default='ablations_results.csv')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dt_s = args.dt_ms / 1000.0

    train_ds = NeuroMorse(split='train', samples=args.samples)
    val_ds   = NeuroMorse(split='val',   samples=args.val_samples)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_pad, num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, collate_fn=collate_pad, num_workers=2)

    grid_levels = parse_grid(args.grid_levels)
    grid_drift  = parse_grid(args.grid_drift)
    grid_noise  = parse_grid(args.grid_noise)

    rows = []
    for L, Dppm, Nstd in itertools.product(grid_levels, grid_drift, grid_noise):
        common = dict(tau_levels=int(L), inv_tau_min=1e2, inv_tau_max=1e6,
                      noise_std=float(Nstd), drift_ppm_per_s=float(Dppm))
        if args.model == 'cfc':
            model = CfCNet(input_dim=1, hidden_dim=args.hidden, n_classes=10, **common).to(device)
        else:
            model = LTCNet(input_dim=1, hidden_dim=args.hidden, n_classes=10, **common).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        t0 = time.time()
        for _ in range(args.epochs):
            train_one_epoch(model, train_loader, opt, device, dt_s=dt_s,
                            write_cost_lambda=args.write_cost_lambda)
        val_loss, val_acc = evaluate(model, val_loader, device, dt_s=dt_s)
        dt = time.time() - t0

        rows.append(dict(levels=L, drift_ppm=Dppm, noise_std=Nstd,
                         val_acc=val_acc, val_loss=val_loss, seconds=dt))
        print(f"[levels={L}, drift={Dppm} ppm, noise={Nstd}] -> val_acc={val_acc:.3f}, time={dt:.1f}s")

    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Saved results to {args.out}")

if __name__ == '__main__':
    main()
