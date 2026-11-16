"""Shared geometry for 5 Hz samples. Coordinates are metres from pitch centre."""
import warnings

import numpy as np
from scipy.ndimage import uniform_filter1d


def average(values, size):
    seen = np.isfinite(values)
    weights = uniform_filter1d(seen.astype(float), size, axis=0, mode="nearest")
    total = uniform_filter1d(np.where(seen, values, 0.).astype(float), size, axis=0, mode="nearest")
    return np.divide(total, weights, out=np.full_like(total, np.nan), where=weights > 1e-5)


def shift(values, offset):
    return values[np.clip(np.arange(len(values)) + offset, 0, len(values) - 1)]


def nearest_observations(ball):
    idx = np.arange(len(ball))
    seen = np.isfinite(ball).all(axis=1)
    past = np.maximum.accumulate(np.where(seen, idx, -len(ball)))
    future = np.minimum.accumulate(np.where(seen, idx, 2*len(ball))[::-1])[::-1]
    return idx, past, future


def geometry(ball, players, teams, pitch):
    idx, past, future = nearest_observations(ball)
    ball = ball.copy()
    # Linear interpolation over at most one second of occlusion.
    fill = (future - past <= 6) & (future > past) & (past >= 0) & (future < len(ball))
    t = ((idx[fill]-past[fill]) / (future[fill]-past[fill]))[:, None]
    ball[fill] = (1-t)*ball[past[fill]] + t*ball[future[fill]]
    d = np.linalg.norm(players - ball[:, None], axis=2)
    d[~np.isfinite(d)] = np.inf
    columns = []
    for team in (0, 1):
        closest = np.partition(d[:, teams == team], 1, axis=1)[:, :2]
        closest.sort(axis=1)
        closest[~np.isfinite(closest)] = np.nan
        columns.extend(closest.T)
    home, away = columns[0], columns[2]
    # Bounded contact evidence prevents a far-away nearest player dominating a pass.
    home_contact = np.exp(-np.square(home / 3.))
    away_contact = np.exp(-np.square(away / 3.))
    motion = np.linalg.norm(shift(players, 1) - shift(players, -1), axis=2) / .4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median_speed, high_speed = np.nanquantile(motion, [.5, .8], axis=1)
    ball_speed = np.linalg.norm(shift(ball, 1) - shift(ball, -1), axis=1) / .4
    edge = np.asarray(pitch) / 2 - np.abs(ball)
    columns.extend([ball_speed, edge[:, 0], edge[:, 1], median_speed, high_speed])
    for size in (5, 15):
        for signal in (home_contact, away_contact, median_speed, high_speed, ball_speed):
            columns.append(average(signal, size))
    for offset in (-5, -2, 2, 5):
        columns.extend(shift(signal, offset) for signal in (home_contact, away_contact))
    # Keep evidence of control on either side of a missing segment.
    for anchor in (past, future):
        at = np.clip(anchor, 0, len(ball)-1)
        valid = (anchor >= 0) & (anchor < len(ball))
        columns.append(np.minimum(np.abs(idx-anchor)/5, 30))
        columns.extend(np.where(valid, signal[at], np.nan) for signal in (home_contact, away_contact))
    return np.column_stack(columns).astype(np.float32)


def corrupt(ball, players, rng):
    """Provider-independent synthetic broadcast noise on external examples."""
    ball = ball.copy() + rng.normal(0, .65, ball.shape)
    players = players.copy() + rng.normal(0, .18, players.shape)
    for start in range(0, len(ball), 50):
        left = start + rng.integers(0, 40)
        ball[left:left + rng.integers(2, 35)] = np.nan
    for start in range(0, len(ball), 25):
        hidden = rng.random(players.shape[1]) < .15
        players[start:start+25, hidden] = np.nan
    return ball.astype(np.float32), players.astype(np.float32)


def decode(logits, penalty):
    """Most likely H/A/D sequence with a fixed cost for each state change."""
    costs = logits[0].astype(float)
    links = np.zeros((len(logits), 3), np.int8)
    states = np.arange(3)
    for i in range(1, len(logits)):
        winner = int(costs.argmax())
        switch = costs[winner] - penalty > costs
        links[i] = np.where(switch, winner, states)
        costs = costs[links[i]] + logits[i]
    result = np.empty(len(logits), np.int8)
    result[-1] = costs.argmax()
    for i in range(len(result)-1, 0, -1):
        result[i-1] = links[i, result[i]]
    return result


def export_trees(model, path):
    """Store only numeric tree parameters; inference uses no pickled objects."""
    nodes = [tree.nodes for stage in model._predictors for tree in stage]
    offsets = np.cumsum([0] + [len(n) for n in nodes])
    fields = ("feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf", "value")
    np.savez_compressed(path, bias=model._baseline_prediction.ravel(), offsets=offsets,
                        **{key: np.concatenate([n[key] for n in nodes]) for key in fields})


def tree_scores(model, x):
    scores = np.tile(model["bias"], (len(x), 1))
    rows = np.arange(len(x))
    for i, (start, stop) in enumerate(zip(model["offsets"][:-1], model["offsets"][1:])):
        pos = np.full(len(x), start)
        for _ in range(64):
            leaf = model["is_leaf"][pos].astype(bool)
            if leaf.all():
                break
            value = x[rows, model["feature_idx"][pos]]
            left = np.where(np.isnan(value), model["missing_go_to_left"][pos], value <= model["num_threshold"][pos])
            child = np.where(left, model["left"][pos], model["right"][pos])
            pos = np.where(leaf, pos, start + child)
        else:
            raise ValueError("invalid tree depth")
        scores[:, i % 3] += model["value"][pos]
    return scores
