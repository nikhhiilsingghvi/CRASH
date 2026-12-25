import json

import numpy as np
import torch
import torch.nn as nn

from scripts.train_fusion import CrashPredictionSystem, FusionDataset, enable_mc_dropout


def small_model():
    torch.manual_seed(0)
    return CrashPredictionSystem(d_model=32, n_heads=4, n_layers=1, pretrained_backbone=False)


def inputs(batch=2, frames=6, vehicles=3):
    return torch.randn(batch, frames, 3, 64, 64), torch.randn(batch, 4, vehicles, 16)


def test_forward_shapes_and_gate():
    model = small_model().eval()
    vis, graph = inputs()
    with torch.no_grad():
        out = model(vis, graph)
    assert out['logits'].shape == (2, 2)
    assert torch.allclose(out['probabilities'].sum(-1), torch.ones(2), atol=1e-5)
    assert out['fusion_weights'].shape == (2, 3)
    assert torch.allclose(out['fusion_weights'].sum(-1), torch.ones(2), atol=1e-5)
    assert 'uncertainty' not in out


def test_fusion_gate_changes_the_prediction():
    model = small_model().eval()
    vis, graph = inputs()
    with torch.no_grad():
        before = model(vis, graph)['logits']
        model.fusion_gate[-2].bias.copy_(torch.tensor([20.0, -20.0, -20.0]))  # all weight on video
        after = model(vis, graph)['logits']
    assert not torch.allclose(before, after)


def test_mc_dropout_gives_uncertainty_without_touching_batchnorm():
    model = small_model()
    bn = next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    stats = bn.running_mean.clone()
    enable_mc_dropout(model)
    assert not bn.training
    assert all(m.training for m in model.modules() if isinstance(m, nn.Dropout))
    vis, graph = inputs()
    with torch.no_grad():
        out = model(vis, graph, mc_samples=8)
    assert out['uncertainty'].shape == (2,)
    assert (out['uncertainty'] > 0).all()
    assert torch.equal(bn.running_mean, stats)


def test_synthetic_graph_does_not_reveal_the_label(tmp_path):
    clip = tmp_path / 'clip.npy'
    np.save(clip, np.zeros((3, 8, 8, 3), dtype=np.uint8))
    graphs = []
    for label in (0, 1):
        manifest = tmp_path / f'm{label}.json'
        manifest.write_text(json.dumps([{'path': str(clip), 'label': label}]))
        _, graph, y = FusionDataset(str(manifest), seed=7)[0]
        assert y.item() == label
        graphs.append(graph)
    assert torch.equal(graphs[0], graphs[1])
