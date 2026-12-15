"""Spatial FiLM U-Net and scratch velocity diffusion with frozen VAE latents."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalBlock(nn.Module):
    def __init__(self, input_width, output_width):
        super().__init__()
        self.first = nn.Conv2d(input_width, output_width, 3, padding=1)
        self.norm = nn.GroupNorm(8, output_width)
        self.film = nn.Linear(256, 2 * output_width)
        self.second = nn.Conv2d(output_width, output_width, 3, padding=1)
        self.skip = nn.Conv2d(input_width, output_width, 1)

    def forward(self, values, context):
        scale, bias = self.film(context).chunk(2, dim=1)
        result = self.norm(self.first(values)) * (1 + scale[:, :, None, None]) + bias[:, :, None, None]
        return self.skip(values) + self.second(F.silu(result))


class SpatialGenerator(nn.Module):
    def __init__(self, input_width, method, has_rgb, base_width=32):
        super().__init__()
        self.method = method; self.has_rgb = has_rgb
        self.context = nn.Sequential(nn.Linear(input_width, 256), nn.SiLU(), nn.Linear(256, 256))
        self.time = nn.Sequential(nn.Linear(32, 256), nn.SiLU(), nn.Linear(256, 256))
        self.seed = nn.Parameter(torch.zeros(1, 4, 32, 32))
        channels = 8 if method == 'spatial_diffusion' and has_rgb else 4
        self.down1 = ConditionalBlock(channels, base_width)
        self.down2 = ConditionalBlock(base_width, 2*base_width)
        self.center = ConditionalBlock(2*base_width, 4*base_width)
        self.up2 = ConditionalBlock(6*base_width, 2*base_width)
        self.up1 = ConditionalBlock(3*base_width, base_width)
        self.output = nn.Conv2d(base_width, 4, 3, padding=1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)
        steps = torch.arange(101).float() / 100
        cosine = torch.cos((steps + .008) / 1.008 * math.pi / 2).square()
        beta = (1 - cosine[1:] / cosine[:-1]).clamp(max=.999)
        self.register_buffer('alpha_bar', (1-beta).cumprod(0))

    def denoise(self, values, visible, context, timesteps):
        context = self.context(context)
        if self.method == 'spatial_diffusion':
            frequencies = torch.exp(torch.arange(16, device=values.device) * (-math.log(10000) / 15))
            angles = timesteps[:, None] * frequencies[None]
            context = context + self.time(torch.cat([angles.sin(), angles.cos()], 1))
            if self.has_rgb: values = torch.cat([values, visible], 1)
        first = self.down1(values, context)
        second = self.down2(F.avg_pool2d(first, 2), context)
        center = self.center(F.avg_pool2d(second, 2), context)
        result = self.up2(torch.cat([F.interpolate(center, scale_factor=2, mode='nearest'), second], 1), context)
        result = self.up1(torch.cat([F.interpolate(result, scale_factor=2, mode='nearest'), first], 1), context)
        return self.output(F.silu(result))

    def forward(self, context, visible, target, noise, timesteps, sample=False):
        if self.method == 'spatial_unet':
            base = visible if self.has_rgb else self.seed.expand(len(context), -1, -1, -1)
            return base + self.denoise(base, visible, context, timesteps), context.new_zeros(len(context))
        if not sample:
            alpha = self.alpha_bar[timesteps][:, None, None, None]
            noisy = alpha.sqrt()*target + (1-alpha).sqrt()*noise
            velocity = self.denoise(noisy, visible, context, timesteps)
            objective = alpha.sqrt()*noise - (1-alpha).sqrt()*target
            clean = alpha.sqrt()*noisy - (1-alpha).sqrt()*velocity
            return clean, (velocity-objective).square().mean((1,2,3))
        values = noise
        schedule = torch.linspace(99, 0, 20, device=noise.device).round().long()
        for position, step in enumerate(schedule):
            steps = step.expand(len(context)); alpha = self.alpha_bar[step]
            velocity = self.denoise(values, visible, context, steps)
            clean = alpha.sqrt()*values - (1-alpha).sqrt()*velocity
            epsilon = (1-alpha).sqrt()*values + alpha.sqrt()*velocity
            previous = self.alpha_bar[schedule[position+1]] if position < len(schedule)-1 else values.new_tensor(1.)
            values = previous.sqrt()*clean + (1-previous).sqrt()*epsilon
        return values, context.new_zeros(len(context))
