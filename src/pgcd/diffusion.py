"""Linear diffusion schedule and the conditional sampling rule of PGCD."""

import torch
from torch import nn
from torch.nn import functional as F


SCHEDULE_LENGTH = 1001


class ConditionalDiffusion(nn.Module):
    def __init__(self):
        super().__init__()
        beta = torch.linspace(0.0001, 0.02, SCHEDULE_LENGTH)
        alpha = 1.0 - beta
        cumulative = alpha.cumprod(dim=0)
        previous = F.pad(cumulative[:-1], (1, 0), value=1.0)
        # Derived coefficients follow the model device and need no checkpoint entries.
        self.register_buffer("beta", beta, persistent=False)
        self.register_buffer("signal", cumulative.sqrt(), persistent=False)
        self.register_buffer("noise", (1.0 - cumulative).sqrt(), persistent=False)
        self.register_buffer("reciprocal", (1.0 / alpha).sqrt(), persistent=False)
        variance = beta * (1.0 - previous) / (1.0 - cumulative)
        self.register_buffer("variance", variance, persistent=False)

    def add_noise(self, clean, steps, condition, noise):
        signal = self.signal[steps, None, None]
        return signal * clean + (1 - signal) * condition + self.noise[steps, None, None] * noise

    def noise_loss(self, denoiser, clean, steps, condition):
        noise = torch.randn_like(clean)
        noisy = self.add_noise(clean, steps, condition, noise)
        return F.mse_loss(noise, denoiser(noisy, steps, condition))

    @torch.no_grad()
    def reconstruct(self, denoiser, clean, condition, denoise_steps):
        """Perturb at index K and reverse from K - 1 through zero."""
        steps = torch.full((clean.size(0),), denoise_steps, dtype=torch.long, device=clean.device)
        sample = self.add_noise(clean, steps, condition, torch.randn_like(clean))
        perturbation = sample - clean
        for index in reversed(range(denoise_steps)):
            steps.fill_(index)
            predicted_noise = denoiser(sample, steps, condition)
            reciprocal = self.reciprocal[index]
            sample = reciprocal * (
                sample - self.beta[index] * predicted_noise / self.noise[index]
            ) + (1 - reciprocal) * condition
            if index > 0:
                sample = sample + self.variance[index].sqrt() * torch.randn_like(sample)
        return sample, perturbation
