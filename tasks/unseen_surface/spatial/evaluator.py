"""Exact existing frozen task probe and common pan-region image metrics."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
PROBE = PROJECT / 'tasks/perception/reference'
sys.path.insert(0, str(PROBE))
from network import AudioFusionNet


class FrozenProbe(nn.Module):
    def __init__(self):
        super().__init__()
        protocol = json.loads((PROJECT / 'tasks/unseen_surface/downstream/protocol.json').read_text())
        provenance = json.loads(Path('data/encoders/dinov2_provenance.json').read_text())
        assert hashlib.sha256(Path(provenance['checkpoint']).read_bytes()).hexdigest() == provenance['checkpoint_sha256']
        self.encoder = torch.hub.load(provenance['source_directory'], 'dinov2_vits14', source='local', pretrained=False)
        self.encoder.load_state_dict(torch.load(provenance['checkpoint'], map_location='cpu', weights_only=True))
        self.heads = nn.ModuleDict(); self.normalization = {}
        for target, task in [('food', 'food'), ('visible', 'state')]:
            self.normalization[target] = json.loads((PROBE / (task + '_normalization.json')).read_text())[target]
            self.heads[target] = nn.ModuleList()
            for job in [j for j in protocol['probe_jobs'] if j['target'] == target]:
                path = PROBE / 'trials' / job['name'] / 'model.pt'
                assert hashlib.sha256(path.read_bytes()).hexdigest() == job['checkpoint_sha256']
                model = AudioFusionNet('V', 9 if target == 'food' else 1, 768)
                model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                self.heads[target].append(model)
        self.eval().requires_grad_(False)

    def forward(self, images):
        pixels = [np.asarray(Image.fromarray(image.transpose(1, 2, 0)).resize((224, 224), Image.Resampling.BICUBIC)).copy() for image in images]
        values = torch.tensor(np.stack(pixels), device='cuda').permute(0, 3, 1, 2).float() / 255
        mean = values.new_tensor([.485, .456, .406])[None, :, None, None]
        scale = values.new_tensor([.229, .224, .225])[None, :, None, None]
        features = self.encoder((values - mean) / scale)[:, None].expand(-1, 3, -1)
        outputs = {}
        for target in ['food', 'visible']:
            normal = self.normalization[target]['rgb']
            vision = (features - features.new_tensor(normal['mean'])) / features.new_tensor(normal['std'])
            predictions = []
            for model in self.heads[target]:
                result = model(vision, vision.new_zeros(len(vision), 768), vision.new_zeros(len(vision), 16, 11), torch.ones(len(vision), dtype=torch.long, device='cuda'))
                predictions.append(result.softmax(1) if target == 'food' else result + self.normalization[target]['target']['mean'][0])
            outputs[target] = torch.stack(predictions).mean(0).cpu().numpy()
        return outputs


def image_metrics(prediction, target, mask, perceptual):
    """Per-image errors; SSIM matches the original valid Gaussian/pan convention."""
    mask = mask[:, None].float(); pixels = 3 * mask.sum((1, 2, 3))
    error = prediction - target
    mae = (error.abs() * mask).sum((1, 2, 3)) / pixels
    mse = (error.square() * mask).sum((1, 2, 3)) / pixels
    coordinate = torch.arange(11, device=prediction.device) - 5
    gaussian = torch.exp(-coordinate.square() / (2 * 1.5 ** 2)); gaussian /= gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :])[None, None].repeat(3, 1, 1, 1)
    mx = F.conv2d(prediction, kernel, groups=3); my = F.conv2d(target, kernel, groups=3)
    vx = (F.conv2d(prediction.square(), kernel, groups=3) - mx.square()).clamp_min(0)
    vy = (F.conv2d(target.square(), kernel, groups=3) - my.square()).clamp_min(0)
    covariance = F.conv2d(prediction * target, kernel, groups=3) - mx * my
    ssim_map = ((2 * mx * my + .0001) * (2 * covariance + .0009)) / ((mx.square() + my.square() + .0001) * (vx + vy + .0009))
    interior = mask[:, :, 5:-5, 5:-5]
    ssim = (ssim_map * interior).sum((1, 2, 3)) / (3 * interior.sum((1, 2, 3)))
    lpips = perceptual(2 * prediction - 1, 2 * target - 1).flatten()
    return torch.stack([mae, mse.sqrt(), -10 * mse.clamp_min(1e-12).log10(), ssim, lpips], 1)
