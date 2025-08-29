import torch
from torch.utils.data import Dataset

class DVSGestureFrames(Dataset):
    """
    Starter wrapper for DVS128 Gesture using `tonic`.
    Produces frame sequences [T, 2, H, W] and labels.
    You can change `n_time_bins` and spatial downsampling to taste.
    """
    def __init__(self, root, train=True, frames=20, downsample=0.25):
        super().__init__()
        try:
            import tonic
            from tonic import transforms
        except Exception as e:
            raise RuntimeError("`tonic` is required for DVSGesture. Install with `pip install tonic`.") from e

        sensor_h, sensor_w = 128, 128  # DVSGesture native
        H = int(sensor_h * downsample)
        W = int(sensor_w * downsample)

        # Note: `ToFrame` signature can differ by tonic versions. If this errors, adjust args below.
        # Common usage: transforms.ToFrame(sensor_size=(H, W, 2), n_time_bins=frames)
        self.transform = transforms.Compose([
            transforms.Downsample(spatial_factor=downsample),
            transforms.ToFrame(sensor_size=(H, W, 2), n_time_bins=frames),
        ])

        self.ds = tonic.datasets.DVSGesture(root=root, train=train, transform=self.transform)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        frames, label = self.ds[idx]     # frames: [T, H, W, C] or [T, C, H, W]
        x = torch.tensor(frames).float()

        # Try to make shape [T, C, H, W]
        if x.dim() == 4 and x.shape[-1] in (1, 2):  # [T, H, W, C]
            x = x.permute(0, 3, 1, 2).contiguous()
        elif x.dim() == 3:
            x = x.unsqueeze(1)

        if x.max() > 0:
            x = x / x.max()

        return x, int(label)

def collate_frames(batch):
    """
    Pads/truncates sequences to same T (based on max in batch). Here we assume fixed T from transform.
    Returns x: [B, T, C, H, W], y: [B]
    """
    xs, ys = zip(*batch)
    T = max(x.shape[0] for x in xs)
    B = len(xs)
    C, H, W = xs[0].shape[1:]
    out = torch.zeros(B, T, C, H, W, dtype=torch.float32)
    for i, x in enumerate(xs):
        t = x.shape[0]
        out[i, :t] = x
    y = torch.tensor(ys, dtype=torch.long)
    return out, y
