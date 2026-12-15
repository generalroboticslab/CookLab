"""Load the exact DINOv2 and BEATs assets recorded by CookLab."""

import hashlib
import json
import sys
from pathlib import Path

import torch


def load_encoders(assets, device):
    """Verify local encoder sources and pretrained weights before inference.

    Assets use the directory structure documented in docs/data.md.
    The contract hashes executable Python files and pretrained checkpoints.
    BEATs supplies token features without its classification predictor.
    Both encoders remain frozen throughout feature formation.
    The caller performs image normalization and audio resampling.
    """
    assets = Path(assets).resolve()
    contract = json.loads((Path(__file__).parent / 'encoders.json').read_text())
    for relative, expected in contract['source_hashes'].items():
        assert hashlib.sha256((assets / relative).read_bytes()).hexdigest() == expected, relative
    for name, spec in contract['weights'].items():
        assert hashlib.sha256((assets / spec['path']).read_bytes()).hexdigest() == spec['sha256'], name
    sys.path.insert(0, str(assets / 'beats'))
    from BEATs import BEATs, BEATsConfig

    checkpoint = torch.load(assets / contract['weights']['beats']['path'], map_location='cpu', weights_only=True)
    audio = BEATs(BEATsConfig(checkpoint['cfg']))
    assert audio.predictor is None
    audio.load_state_dict(checkpoint['model'], strict=True)
    visual = torch.hub.load(str(assets / 'dinov2'), 'dinov2_vits14', source='local', pretrained=False)
    visual.load_state_dict(torch.load(assets / contract['weights']['dinov2']['path'],
                                     map_location='cpu', weights_only=True), strict=True)
    visual = visual.to(device).eval().requires_grad_(False)
    audio = audio.to(device).eval().requires_grad_(False)
    assert not any(parameter.requires_grad for model in (visual, audio) for parameter in model.parameters())
    assert visual.embed_dim == 384
    assert audio.cfg.encoder_embed_dim == 768
    return visual, audio
