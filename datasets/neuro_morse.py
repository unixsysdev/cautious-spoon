import torch
from torch.utils.data import Dataset
import random

# A compact "Morse-like" pattern library for 10 classes (0..9)
MORSE = {
    0: "-----", 1: ".----", 2: "..---", 3: "...--", 4: "....-",
    5: ".....", 6: "-....", 7: "--...", 8: "---..", 9: "----."
}

def synthesize_morse_sequence(symbols: str, unit=8, dot_amp=1.0, noise_std=0.05):
    """
    Build a 1D temporal signal from a dot/dash string:
      dot '.'  -> tone for 1 unit
      dash '-' -> tone for 3 units
      intra-symbol gap: 1 unit of zero
    Returns: torch.FloatTensor [T, 1]
    """
    seq = []
    for i, s in enumerate(symbols):
        dur = 1 if s == '.' else 3
        seq += [dot_amp] * (dur * unit)
        if i < len(symbols) - 1:
            seq += [0.0] * unit
    x = torch.tensor(seq, dtype=torch.float32).unsqueeze(-1)
    if noise_std > 0.0:
        x = x + torch.randn_like(x) * noise_std
    return x

class NeuroMorse(Dataset):
    """
    Synthetic temporal classification dataset:
      - Classes 0..(num_classes-1) picked from the MORSE dict
      - Variable-length sequences based on patterns
      - Returns (sequence[T,1], label) with T depending on pattern
    """
    def __init__(self, split='train', num_classes=10, samples=5000, unit=8, noise_std=0.05, seed=123):
        super().__init__()
        assert 1 <= num_classes <= 10
        self.num_classes = num_classes
        self.unit = unit
        self.noise_std = noise_std
        self.rng = random.Random(seed + (0 if split=='train' else 1))

        self.items = []
        for _ in range(samples):
            y = self.rng.randrange(num_classes)
            pattern = MORSE[y]
            x = synthesize_morse_sequence(pattern, unit=unit, noise_std=noise_std)
            self.items.append((x, y))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]

def collate_pad(batch):
    """
    Pads variable-length sequences to max length in batch.
    Returns x: [B, T, 1], y: [B]
    """
    xs, ys = zip(*batch)
    T = max(x.shape[0] for x in xs)
    B = len(xs)
    out = torch.zeros(B, T, 1, dtype=torch.float32)
    for i, x in enumerate(xs):
        out[i, :x.shape[0], 0] = x[:, 0]
    y = torch.tensor(ys, dtype=torch.long)
    return out, y
