"""Public model interface for PGCD."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .diffusion import SCHEDULE_LENGTH, ConditionalDiffusion
from .layers import ConditionalTrans, TemporalFeatureNorm, UnifiedEncoder


@dataclass
class ModelConfig:
    """Architecture, diffusion indices, and objective weights."""

    win_size: int = 512
    d_model: int = 512
    n_heads: int = 8
    e_layers: int = 1
    d_ff: int = 512
    num_prototypes: int = 10
    noise_steps: int = 100
    denoise_steps: int = 100
    delta: float = 1.0
    delta2: float = 1.0


class Model(nn.Module):
    """Prototype-guided diffusion on windows shaped [batch, time, features]."""

    def __init__(self, data_info, args):
        super().__init__()
        self.num_features = data_info["num_features"]
        self.window_size = args.win_size
        self.timesteps = args.noise_steps
        self.denoise_steps = args.denoise_steps
        self.delta = args.delta
        self.delta2 = args.delta2
        if args.d_model < 4 or args.d_model % 4:
            raise ValueError("d_model must be a positive multiple of 4 for the time embedding")
        if not 1 <= args.n_heads <= args.d_model:
            raise ValueError("n_heads must be between 1 and d_model")
        if not 1 <= self.window_size <= 5000:
            raise ValueError("win_size must be between 1 and 5000")
        if not 1 <= self.timesteps <= SCHEDULE_LENGTH:
            raise ValueError(f"noise_steps must be between 1 and {SCHEDULE_LENGTH}")
        if not 0 <= self.denoise_steps < SCHEDULE_LENGTH:
            raise ValueError(f"denoise_steps must be between 0 and {SCHEDULE_LENGTH - 1}")
        if args.num_prototypes < 1 or self.num_features < 1:
            raise ValueError("num_prototypes and num_features must be positive")

        self.norm = TemporalFeatureNorm(self.num_features)
        self.denoise_fn = ConditionalTrans(self.num_features, args)
        self.register_buffer("prototypes", torch.randn(args.num_prototypes, args.d_model))
        self.condition_projection = nn.Sequential(
            nn.Linear(args.d_model, 2 * args.d_model),
            nn.Identity(),
            nn.Linear(2 * args.d_model, self.num_features),
        )
        self.temperature = 0.1
        self.cond_scale = nn.Parameter(torch.tensor(0.2))
        self.unified_encoder = UnifiedEncoder(self.num_features, args)
        self.diffusion = ConditionalDiffusion()

    def get_prototype_condition(self, x):
        """Return the condition [B, L, C] and assignment probabilities [B, L, K]."""
        queries = self.unified_encoder(x)
        logits = torch.einsum("blc,cm->blm", queries, self.prototypes.T)
        weights = torch.softmax(logits / self.temperature, dim=-1)
        memory = torch.einsum("blm,mc->blc", weights, self.prototypes)
        return self.condition_projection(memory) * self.cond_scale, weights

    def prototype_consistency_loss(self, attn):
        """Return assignment entropy and the fixed bank's diversity statistic."""
        entropy = (-attn * torch.log(attn + 1e-12)).sum(dim=-1).mean()
        bank = F.normalize(self.prototypes, dim=-1)
        similarity = bank @ bank.T
        return entropy, torch.triu(similarity.square(), diagonal=1).mean()

    def _normalize(self, seq):
        if seq.ndim != 3 or seq.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(f"expected [batch, {self.window_size}, {self.num_features}]")
        return self.norm(seq.nan_to_num(0))

    def forward(self, seq, timestamp=None, label=None, epoch=None, is_train=True):
        """Return the objective and assignments, or reconstruction errors and perturbation."""
        if is_train:
            clean = self._normalize(seq)
            condition, weights = self.get_prototype_condition(clean)
            steps = torch.randint(self.timesteps, (seq.size(0),)).to(seq.device)
            noise_loss = self.diffusion.noise_loss(self.denoise_fn, clean, steps, condition)
            entropy, _ = self.prototype_consistency_loss(weights)
            return None, None, self.delta2 * noise_loss + self.delta * entropy, weights

        _, _, score, perturbation = self.forward_seq(seq, timestamp)
        window_score = score.mean(dim=1)
        return score, window_score, window_score.mean(), perturbation

    def forward_seq(self, seq, timestamp=None):
        """Return normalized input, reconstruction, per-step MSE, and initial perturbation."""
        clean = self._normalize(seq)
        condition, _ = self.get_prototype_condition(clean)
        reconstruction, perturbation = self.diffusion.reconstruct(
            self.denoise_fn, clean, condition, self.denoise_steps
        )
        score = (reconstruction - clean).square().mean(dim=2)
        return clean, reconstruction, score, perturbation
