import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

def train_one_epoch(model, loader, optimizer, device, dt_s=1e-3, write_cost_lambda=0.0):
    model.train()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for batch in tqdm(loader, desc='train', leave=False):
        x, y = batch
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits, wcost = model(x, dt_s=dt_s, training=True, return_write_cost=True)
        ce = F.cross_entropy(logits, y)
        loss = ce + write_cost_lambda * wcost
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=-1)
            total_acc += (pred == y).float().sum().item()
            n += x.size(0)
    return total_loss / n, total_acc / n

@torch.no_grad()
def evaluate(model, loader, device, dt_s=1e-3):
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for batch in tqdm(loader, desc='eval', leave=False):
        x, y = batch
        x = x.to(device)
        y = y.to(device)
        logits = model(x, dt_s=dt_s, training=False)
        ce = F.cross_entropy(logits, y)
        total_loss += ce.item() * x.size(0)
        pred = logits.argmax(dim=-1)
        total_acc += (pred == y).float().sum().item()
        n += x.size(0)
    return total_loss / n, total_acc / n
