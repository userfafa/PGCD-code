"""Feature normalization, prototype query encoder, and diffusion denoiser."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class TemporalFeatureNorm(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.norm = nn.BatchNorm1d(num_features)

    def forward(self, x):
        normalized = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return normalized.sigmoid().detach()


class Mixer(nn.Module):
    def __init__(self, win_size, d_model, dropout):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Linear(win_size, d_model),
            nn.ReLU(),
            nn.Linear(d_model, win_size),
            nn.Dropout(dropout),
        )
        self.channel = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.ReLU(),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.temporal(x.transpose(1, 2)).transpose(1, 2)
        return x + self.channel(x)


class UnifiedEncoder(nn.Module):
    def __init__(self, num_features, config, dropout=0.1):
        super().__init__()
        self.mixer = nn.ModuleList(
            Mixer(config.win_size, config.d_model, dropout) for _ in range(config.e_layers)
        )
        self.embed = nn.Linear(num_features, config.d_model)

    def forward(self, x):
        x = self.embed(x)
        for block in self.mixer:
            x = block(x)
        return x


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).float().unsqueeze(1)
        frequency = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("pe", encoding.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, num_features, d_model):
        super().__init__()
        # Keep the original attribute name for state_dict compatibility.
        self.tokenConv = nn.Conv1d(
            num_features, d_model, 3, padding=1, padding_mode="circular", bias=False
        )
        nn.init.kaiming_normal_(self.tokenConv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        return self.tokenConv(x.transpose(1, 2)).transpose(1, 2)


class DataEmbedding(nn.Module):
    def __init__(self, num_features, d_model, dropout):
        super().__init__()
        self.value_embedding = TokenEmbedding(num_features, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


class SinusoidalPositionEmbeddings(nn.Module):
    """Encode diffusion indices for the denoiser's time MLP."""

    def __init__(self, dim):
        super().__init__()
        self.half_dim = dim // 2

    def forward(self, time):
        spacing = math.log(10000) / max(self.half_dim - 1, 1)
        frequencies = torch.exp(torch.arange(self.half_dim, device=time.device) * -spacing)
        phases = time[:, None] * frequencies[None, :]
        return torch.cat((phases.sin(), phases.cos()), dim=-1)


class AttentionLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        width = (d_model // n_heads) * n_heads
        self.query_projection = nn.Linear(d_model, width)
        self.key_projection = nn.Linear(d_model, width)
        self.value_projection = nn.Linear(d_model, width)
        self.out_projection = nn.Linear(width, d_model)
        self.n_heads = n_heads
        self.dropout = dropout

    def forward(self, x):
        batch, length, _ = x.shape
        shape = (batch, length, self.n_heads, -1)

        # [B, L, H, D] -> [B, H, L, D]
        query = self.query_projection(x).view(shape).transpose(1, 2)
        key = self.key_projection(x).view(shape).transpose(1, 2)
        value = self.value_projection(x).view(shape).transpose(1, 2)

        # Compute self-attention along the temporal dimension.
        with sdpa_kernel(SDPBackend.MATH):
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=self.dropout if self.training else 0.0,
            )

        # [B, H, L, D] -> [B, L, H * D]
        out = out.transpose(1, 2).contiguous().view(batch, length, -1)

        return self.out_projection(out)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attention = AttentionLayer(d_model, n_heads, dropout)
        d_ff = d_ff or 4 * d_model
        self.conv1 = nn.Conv1d(d_model, d_ff, 1)
        self.conv2 = nn.Conv1d(d_ff, d_model, 1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.attention(x)))
        hidden = self.dropout(F.relu(self.conv1(x.transpose(1, 2))))
        hidden = self.dropout(self.conv2(hidden).transpose(1, 2))
        return self.norm2(x + hidden)


class EncoderBlock(nn.Module):
    def __init__(self, config, dropout):
        super().__init__()
        self.attn_layers = nn.ModuleList(
            EncoderLayer(config.d_model, config.n_heads, config.d_ff, dropout)
            for _ in range(config.e_layers)
        )
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, x):
        for layer in self.attn_layers:
            x = layer(x)
        return self.norm(x)


class ConditionalTrans(nn.Module):
    """Predict noise from a conditionally perturbed window and its diffusion index."""

    def __init__(self, num_features, config, dropout=0.1):
        super().__init__()
        width = config.d_model
        self.embedding = DataEmbedding(num_features, width, dropout)
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(width // 2),
            nn.Linear(width // 2, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.encoder = EncoderBlock(config, dropout)
        self.projection = nn.Linear(width, num_features)

    def forward(self, noisy, steps, condition=None):
        hidden = self.embedding(noisy) + self.time_mlp(steps).unsqueeze(1)
        return self.projection(self.encoder(hidden))
