from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_val: float) -> torch.Tensor:
        ctx.lambda_val = lambda_val
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.lambda_val * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_val: float = 1.0) -> None:
        super().__init__()
        self.lambda_val = lambda_val

    def set_lambda(self, lambda_val: float) -> None:
        self.lambda_val = float(lambda_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_val)


def compute_log_stft_batch(x: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    bsz, n_ch, n_t = x.shape
    flat = x.reshape(bsz * n_ch, n_t)
    spec = torch.stft(
        flat,
        n_fft=64,
        hop_length=16,
        win_length=64,
        window=window.to(x.device),
        return_complex=True,
    )
    mag = torch.log1p(torch.abs(spec[:, 1:20, :]))
    return mag.reshape(bsz, n_ch, mag.shape[1], mag.shape[2])


class SpectralTemporalEncoder(nn.Module):
    def __init__(
        self,
        n_channels: int = 22,
        n_samples: int = 480,
        hidden_dim: int = 192,
        dropout: float = 0.2,
        use_spectral: bool = True,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.hidden_dim = hidden_dim
        self.use_spectral = use_spectral

        self.temporal_net = nn.Sequential(
            nn.Conv1d(n_channels, 48, kernel_size=15, stride=4, padding=7, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(48, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=4, dilation=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )
        temp_dim = 64 * 2

        if use_spectral:
            self.register_buffer("stft_window", torch.hann_window(64), persistent=False)
            self.spectral_net = nn.Sequential(
                nn.Conv2d(n_channels, 32, kernel_size=(3, 3), padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 2)),
                nn.Dropout(dropout),
                nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((2, 4)),
            )
            spec_dim = 64 * 2 * 4
        else:
            spec_dim = 0

        self.proj = nn.Sequential(
            nn.Linear(temp_dim + spec_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_feat = self.temporal_net(x)
        t_mean = t_feat.mean(dim=-1)
        t_std = t_feat.std(dim=-1)
        if self.use_spectral:
            s_in = compute_log_stft_batch(x, self.stft_window)
            s_feat = self.spectral_net(s_in).flatten(start_dim=1)
            fused = torch.cat([t_mean, t_std, s_feat], dim=-1)
        else:
            fused = torch.cat([t_mean, t_std], dim=-1)
        return self.proj(fused)


class DualSubspaceSSLModel(nn.Module):
    def __init__(
        self,
        mode: str,
        n_train_subjects: int,
        n_channels: int = 22,
        n_samples: int = 480,
        hidden_dim: int = 192,
        z_inv_dim: int = 96,
        z_id_dim: int = 48,
        patch_size: int = 40,
        dropout: float = 0.2,
        use_spectral: bool = True,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.z_inv_dim = z_inv_dim
        self.z_id_dim = z_id_dim
        self.patch_size = patch_size
        self.n_patches = n_samples // patch_size
        self.n_freq_bins = 19
        self.target_freq_bands = 6
        self.n_stft_frames = 31
        self.register_buffer("target_window", torch.hann_window(64), persistent=False)

        self.encoder = SpectralTemporalEncoder(
            n_channels=n_channels,
            n_samples=n_samples,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_spectral=use_spectral,
        )
        self.inv_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, z_inv_dim),
        )
        self.has_id_head = mode == "quarantine"
        if self.has_id_head:
            self.id_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, z_id_dim),
            )
            self.id_cls_head = nn.Linear(z_id_dim, n_train_subjects)
        else:
            self.id_head = None
            self.id_cls_head = None

        self.has_grl = mode in ("erase", "quarantine")
        if self.has_grl:
            self.grl = GradientReversalLayer(lambda_val=1.0)
            self.adv_head = nn.Sequential(
                nn.Linear(z_inv_dim, z_inv_dim),
                nn.GELU(),
                nn.Linear(z_inv_dim, n_train_subjects),
            )
        else:
            self.grl = None
            self.adv_head = None

        dec_in_dim = z_inv_dim + z_id_dim if self.has_id_head else z_inv_dim
        self.spec_decoder = nn.Sequential(
            nn.Linear(dec_in_dim, 192),
            nn.GELU(),
            nn.Linear(192, n_channels * self.target_freq_bands * 8),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.encoder(x)
        z_inv = self.inv_head(h)
        z_id = self.id_head(h) if self.has_id_head and self.id_head is not None else None
        return z_inv, z_id

    def compute_pooled_spec_target(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            spec = compute_log_stft_batch(x, self.target_window)
            pooled = F.adaptive_avg_pool2d(spec, (self.target_freq_bands, 8))
        return pooled

    def forward_mae(self, x_masked: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        z_inv, z_id = self.encode(x_masked)
        dec_in = torch.cat([z_inv, z_id], dim=-1) if z_id is not None else z_inv
        recon = self.spec_decoder(dec_in).reshape(x_masked.shape[0], self.n_channels, self.target_freq_bands, 8)
        adv_logits = self.adv_head(self.grl(z_inv)) if self.has_grl and self.grl is not None and self.adv_head is not None else None
        id_logits = self.id_cls_head(z_id) if self.has_id_head and self.id_cls_head is not None and z_id is not None else None
        return {
            "z_inv": z_inv,
            "z_id": z_id,
            "recon": recon,
            "adv_logits": adv_logits,
            "id_logits": id_logits,
        }

    def forward_contrastive(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z1, _ = self.encode(x1)
        z2, _ = self.encode(x2)
        return F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)


def vicreg_var_cov_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor]:
    z_centered = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + eps)
    var_loss = torch.mean(F.relu(gamma - std))
    bsz, dim = z_centered.shape
    if bsz <= 1:
        cov_loss = z.new_tensor(0.0)
    else:
        cov = (z_centered.T @ z_centered) / (bsz - 1)
        diag = torch.diag(torch.diag(cov))
        off_diag = cov - diag
        cov_loss = (off_diag.pow(2).sum()) / dim
    return var_loss, cov_loss


def cross_subspace_orthogonality_loss(z_inv: torch.Tensor, z_id: torch.Tensor) -> torch.Tensor:
    z1 = z_inv - z_inv.mean(dim=0, keepdim=True)
    z2 = z_id - z_id.mean(dim=0, keepdim=True)
    z1 = z1 / (z1.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
    z2 = z2 / (z2.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
    bsz = max(z_inv.shape[0] - 1, 1)
    cross_cov = (z1.T @ z2) / bsz
    return cross_cov.pow(2).mean()


def masked_time_patch(x: torch.Tensor, patch_size: int = 40, mask_ratio: float = 0.4) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, n_ch, n_t = x.shape
    n_patches = n_t // patch_size
    n_mask = max(1, int(round(n_patches * mask_ratio)))
    mask = torch.zeros((bsz, n_patches), dtype=torch.bool, device=x.device)
    rand = torch.rand((bsz, n_patches), device=x.device)
    topk = torch.topk(rand, k=n_mask, dim=1).indices
    mask.scatter_(1, topk, True)
    sample_mask = mask.repeat_interleave(patch_size, dim=1).unsqueeze(1).expand(-1, n_ch, -1)
    x_masked = x.clone()
    x_masked[sample_mask] = 0.0
    return x_masked, sample_mask


def apply_eeg_augmentations(
    x: torch.Tensor,
    spatial_dropout_prob: float = 0.15,
    freq_mask_prob: float = 0.15,
    noise_std: float = 0.05,
    use_spatial_dropout: bool = True,
) -> torch.Tensor:
    out = x.clone()
    bsz, n_ch, n_t = out.shape
    if use_spatial_dropout and spatial_dropout_prob > 0.0:
        ch_drop = torch.rand((bsz, n_ch, 1), device=out.device) < spatial_dropout_prob
        out = out.masked_fill(ch_drop, 0.0)
    if freq_mask_prob > 0.0:
        apply_mask = torch.rand(bsz, device=out.device) < freq_mask_prob
        if apply_mask.any():
            freq = torch.fft.rfft(out[apply_mask], dim=-1)
            n_f = freq.shape[-1]
            width = max(1, n_f // 10)
            start = int(torch.randint(1, max(2, n_f - width), (1,)).item())
            freq[:, :, start : start + width] = 0.0
            out[apply_mask] = torch.fft.irfft(freq, n=n_t, dim=-1)
    if noise_std > 0.0:
        out = out + noise_std * torch.randn_like(out)
    return out


def infonce_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    subject_ids: torch.Tensor,
    temperature: float = 0.2,
    within_subject_only: bool = False,
) -> torch.Tensor:
    bsz = z1.shape[0]
    logits = (z1 @ z2.T) / temperature
    labels = torch.arange(bsz, device=z1.device)
    if not within_subject_only:
        loss_a = F.cross_entropy(logits, labels)
        loss_b = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_a + loss_b)
    same_subj = subject_ids.unsqueeze(1) == subject_ids.unsqueeze(0)
    masked_logits = logits.masked_fill(~same_subj, -1e9)
    counts = same_subj.sum(dim=1)
    valid = counts >= 2
    if not valid.any():
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    loss_a = F.cross_entropy(masked_logits[valid], labels[valid])
    masked_logits_t = logits.T.masked_fill(~same_subj, -1e9)
    loss_b = F.cross_entropy(masked_logits_t[valid], labels[valid])
    return 0.5 * (loss_a + loss_b)
