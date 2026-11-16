"""Dilated temporal convolution over tracking features, one half at a time."""
from pathlib import Path

import numpy as np
import torch
from torch import nn


class TemporalNetwork(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.input = nn.Conv1d(features, 48, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(48, 48, 3, dilation=d, padding=d), nn.GELU(),
                          nn.Dropout(.12), nn.Conv1d(48, 48, 1)) for d in (1, 2, 4, 8, 16))
        self.output = nn.Conv1d(48, 3, 1)

    def forward(self, x):
        x = self.input(x)
        for block in self.blocks:
            x = x + block(x)
        return self.output(x)


def standardize(x, center, scale):
    values = np.clip((x-center)/scale, -8, 8)
    return np.concatenate([np.nan_to_num(values), np.isfinite(x)], axis=1).astype(np.float32)


def swap(x):
    # Channel order is defined by features.geometry. Distances, contact evidence
    # and endpoint observations have a side; pitch and motion channels do not.
    perm = np.arange(x.shape[1])
    for h, a in ((0,2),(1,3),(9,10),(14,15),(19,20),(21,22),(23,24),(25,26),(28,29),(31,32)):
        perm[h], perm[a] = a, h
    for h in range(33,x.shape[1],2):
        perm[h], perm[h+1] = h+1, h
    return x[:, perm]


def load_temporal(path):
    with np.load(Path(path)) as data:
        center, scale = data["center"], data["scale"]
        net = TemporalNetwork(2*len(center))
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()})
    return net.eval(), center, scale


@torch.inference_mode()
def temporal_scores(model, x):
    net, center, scale = model
    inputs = np.stack([standardize(v, center, scale).T for v in (x, swap(x))])
    scores = net(torch.from_numpy(inputs)).numpy().transpose(0, 2, 1)
    return (scores[0]+scores[1][:, [1, 0, 2]])/2.
