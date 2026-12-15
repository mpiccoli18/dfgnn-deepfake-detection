from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """
    Stochastic Depth / DropPath per sample.
    """
    
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        randomTensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        randomTensor.floor_()
        return x.div(keep_prob) * randomTensor


def getKnnIdxs(x: torch.Tensor, k: int) -> torch.Tensor:
    """
    Dynamically computes k-nearest neighbors in feature space.
    Args:
        x: (B, C, N) node features
        k: number of neighbors
    Returns:
        idx: (B, N, kEff) neighbor indices
    """
    B, C, N = x.shape
    kEff = min(k, max(1, N - 1))
    
    xTransposed = x.transpose(1, 2)  # Transpose to (B, N, C) for pairwise Euclidean distance
    
    dist = torch.cdist(xTransposed, xTransposed, p=2.0)  # (B, N, N)
    
    _, idx = torch.topk(dist, k=kEff + (1 if N > 1 else 0), dim=-1, largest=False) # Smallest distances (index 0 is self if N > 1)
    if N > 1:
        idx = idx[:, :, 1:]  # exclude self
    return idx


class MRGraphConv2d(nn.Module):
    """
    Max-Relative Graph Convolution operating on 2D patch grids.
    g(y_i) = [y_i, max_{j in N(i)} (y_j - y_i)] followed by 1x1 Conv (L_update) + PReLU.
    """
    def __init__(self, channels: int, k: int = 9):
        super().__init__()
        self.k = k
        self.update_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        N = H * W
        nodes = x.flatten(2)  # (B, C, N)

        if N == 1:
            # Edge case if spatial grid collapses to 1x1
            maxRelative = torch.zeros_like(nodes)
        else:
            nnIdx = getKnnIdxs(nodes, self.k)  # (B, N, kEff)
            kEff = nnIdx.shape[-1]

            # Gather neighbor features -> (B, C, N, kEff)
            batchIdx = torch.arange(B, device=x.device).view(B, 1, 1)
            nodes_t = nodes.transpose(1, 2)  # (B, N, C)
            neighbors = nodes_t[batchIdx, nnIdx].permute(0, 3, 1, 2)  # (B, C, N, kEff)

            # Max-relative aggregation: max_j (y_j - y_i)
            rel = neighbors - nodes.unsqueeze(-1)  # (B, C, N, kEff)
            maxRelative, _ = torch.max(rel, dim=-1)    # (B, C, N)

        # Concatenate [y_i, maxRelative] -> (B, 2C, H, W)
        agg = torch.cat([nodes, maxRelative], dim=1).view(B, 2 * C, H, W)
        return self.update_conv(agg)


class GraphNetBlock(nn.Module):
    """
    GraphNet sub-block:
    X = GraphConv(Y * L_in) * L_out + Y
    """
    def __init__(self, channels: int, k: int = 9, drop_path: float = 0.0):
        super().__init__()
        self.fc_in = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
        )
        self.graph_conv = MRGraphConv2d(channels, k=k)
        self.fc_out = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        out = self.fc_in(y)
        out = self.graph_conv(out)
        out = self.fc_out(out)
        return y + self.drop_path(out)


class FFNBlock(nn.Module):
    """
    Feed-Forward Network sub-block:
    Z = sigma(X * L_1) * L_2 + X
    """
    def __init__(self, channels: int, hidden_ratio: int = 4, drop_path: float = 0.0):
        super().__init__()
        hidden_dim = channels * hidden_ratio
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.PReLU(),
            nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop_path(self.ffn(x))


class SequentialBlock(nn.Module):
    """
    One Sequential Block = GraphNet + FFN.
    """
    def __init__(self, channels: int, k: int = 9, hidden_ratio: int = 4, drop_path: float = 0.0):
        super().__init__()
        self.graph_net = GraphNetBlock(channels, k=k, drop_path=drop_path)
        self.ffn = FFNBlock(channels, hidden_ratio=hidden_ratio, drop_path=drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.graph_net(x)
        x = self.ffn(x)
        return x


class ImageToVisualEmbedding(nn.Module):
    """
    Stem block:
    3 Conv2D + BatchNorm2D + PReLU layers reducing spatial size from HxW to (H/4)x(W/4).
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 80):
        super().__init__()
        mid_channels = out_channels // 2
        self.stem = nn.Sequential(
            # Stride 2 -> H/2 x W/2
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.PReLU(),
            # Stride 2 -> H/4 x W/4
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(),
            # Stride 1 refinement -> H/4 x W/4
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class DownsampleBlock(nn.Module):
    """
    Downsampling layer between pyramid stages.
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class DFGNN(nn.Module):
    """
    Full DFGNN Pyramid Architecture.
    Default settings:
      - blocks = [2, 2, 6, 2]
      - channels = [80, 160, 400, 640]
      - k = 9, hidden_ratio = 4, dropout = 0.6
    """
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        blocks=(2, 2, 6, 2),
        channels=(80, 160, 400, 640),
        k: int = 9,
        hidden_ratio: int = 4,
        dropout: float = 0.6,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        self.stem = ImageToVisualEmbedding(in_channels=in_channels, out_channels=channels[0])

        total_blocks = sum(blocks)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)]
        block_idx = 0

        stages = []
        for stage_i, (num_b, ch) in enumerate(zip(blocks, channels)):
            if stage_i > 0:
                stages.append(DownsampleBlock(channels[stage_i - 1], ch))
            stage_blocks = []
            for _ in range(num_b):
                stage_blocks.append(
                    SequentialBlock(
                        channels=ch,
                        k=k,
                        hidden_ratio=hidden_ratio,
                        drop_path=dpr[block_idx],
                    )
                )
                block_idx += 1
            stages.append(nn.Sequential(*stage_blocks))

        self.backbone = nn.Sequential(*stages)

        # Classification head
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels[-1], 1024, kernel_size=1, bias=True),
            nn.BatchNorm2d(1024),
            nn.PReLU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(1024, num_classes, kernel_size=1, bias=True),
        )

    def _tensor_summary(self, name: str, t: torch.Tensor) -> str:
        tf = t.detach().float()
        return (
            f"{name}: shape={tuple(t.shape)} dtype={t.dtype} "
            f"min={tf.min().item():.4g} max={tf.max().item():.4g} "
            f"mean={tf.mean().item():.4g} std={tf.std().item():.4g} "
            f"zeros={(tf == 0).float().mean().item():.2%} "
            f"nan={torch.isnan(tf).sum().item()} inf={torch.isinf(tf).sum().item()}"
        )

    def forwardFeatures(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.backbone(x)
        return x

    def forward(
            self,
            x: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
            debug_log: bool = False,
            ablate_zero: bool = False,
        ) -> torch.Tensor:
            if debug_log:
                print(f"[DEBUG DFGNN.forward] ablate_zero={ablate_zero!r} | " + self._tensor_summary("x", x))
                if labels is not None and labels.shape[0] == x.shape[0]:
                    for cls_val in (0, 1):
                        mask = labels == cls_val
                        if mask.any():
                            print(
                                f"[DEBUG DFGNN.forward] label={cls_val} (n={int(mask.sum().item())}) -> "
                                + self._tensor_summary("x_cls", x[mask])
                            )

            if ablate_zero:
                x = torch.zeros_like(x)

            x = self.forwardFeatures(x)
            logits = self.head(x).flatten(1)  # (B, num_classes)
            return logits

if __name__ == "__main__":
    model = DFGNN(in_channels=3, num_classes=2)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Total parameters: {total_params:.2f}M")