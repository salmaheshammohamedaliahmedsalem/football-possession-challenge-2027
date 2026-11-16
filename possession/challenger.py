"""Train, select and test the temporal challenger on external data only."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from broadcast import TRAIN, VALID, TEST, read_broadcast
from features import corrupt, decode, geometry, tree_scores
from temporal import TemporalNetwork, load_temporal, standardize, swap, temporal_scores
from train_external import read_match

HERE = Path(__file__).resolve().parent
DFL_TRAIN = ("J03WMX", "J03WN1", "J03WPY", "J03WQQ")
DFL_VALID = "J03WOH"


def external(args, match, feature_fn=geometry):
    cache = args.cache / (match+".npz")
    if not cache.exists():
        dfl = match.startswith("J")
        halves = read_match(args.dfl, match) if dfl else read_broadcast(args.broadcast, match)
        arrays = {}
        rng = np.random.default_rng(sum(match.encode())+29)
        for half, (ball, players, teams, pitch, labels) in enumerate(halves):
            views = [(ball, players), corrupt(ball, players, rng)] if dfl else [(ball, players)]
            for v, (b, p) in enumerate(views):
                arrays[f"x{half}{v}"] = feature_fn(b, p, teams, pitch)
                arrays[f"y{half}{v}"] = labels
        np.savez_compressed(cache, **arrays)
    with np.load(cache) as saved:
        return [(saved[key], saved["y"+key[1:]]) for key in sorted(saved) if key.startswith("x")]


def train(args, groups_of_ids=(DFL_TRAIN, TRAIN), feature_fn=geometry, seed=4327, steps=600,
          filename="temporal.npz"):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    groups = [[sample for match in ids for sample in external(args, match, feature_fn)] for ids in groups_of_ids]
    values = np.concatenate([x[::5] for group in groups for x,_ in group])
    values = np.concatenate([values, swap(values)])
    lo, center, hi = np.nanquantile(values, [.1,.5,.9], axis=0).astype(np.float32)
    scale = np.maximum((hi-lo)/2., .05)
    windows = []
    for group in groups:
        group_rows = []
        for x, y in group:
            for flipped in (False,True):
                v = swap(x) if flipped else x
                target = np.choose(y,[1,0,2,3]) if flipped else y
                group_rows.append((standardize(v, center, scale),target))
        windows.append(group_rows)
    net = TemporalNetwork(2*len(center)).train()
    optim = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.005)
    batch, length = 20, 192
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=.0002)
    for step in range(steps):
        xs, ys = [], []
        for row in range(batch):
            group = windows[row%2]
            x, y = group[rng.integers(len(group))]
            start = rng.integers(len(y)-length+1)
            xs.append(x[start:start+length].T)
            ys.append(y[start:start+length])
        logits = net(torch.tensor(np.stack(xs)))
        target = torch.tensor(np.stack(ys), dtype=torch.long)
        # Discard edge padding and emphasize frames around handovers and restarts.
        target = target[:,24:-24]
        per_frame = F.cross_entropy(logits[:,:,24:-24], target, reduction="none", ignore_index=3)
        change = F.pad((target[:,1:] != target[:,:-1]).float(), (1,0))
        weights = 1 + .6*F.max_pool1d(change[:,None], 7, stride=1, padding=3)[:,0]
        loss = (per_frame*weights).sum() / (weights*(target != 3)).sum().clamp(min=1)
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
        optim.step()
        scheduler.step()
        if (step+1)%150 == 0:
            print(f"Training step {step+1}/{steps}", flush=True)
    np.savez_compressed(args.out/filename, center=center, scale=scale,
                        **{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})


def make_scores(args, match, models):
    trees, temporal = models
    return [(y, tree_scores(trees, x), temporal_scores(temporal, x)) for x,y in external(args, match)]


def score_match(samples, mix, penalty, metrics):
    rows = []
    for y, old, new in samples:
        seq = decode((1-mix)*old + mix*new, penalty)
        spell = metrics.spell_scores(y,seq,metrics.valid_runs(y))["mean_f1"]
        macro = metrics.macro_f1(metrics.scored_confusion(metrics.confusion(y,seq)))
        rows.append([spell,macro])
    return np.mean(rows,axis=0).tolist()


def main():
    parser = argparse.ArgumentParser()
    for option in ("dfl","broadcast","cache","metrics-dir","out"):
        parser.add_argument("--"+option,type=Path,required=True)
    args = parser.parse_args()
    args.dfl.mkdir(parents=True,exist_ok=True)
    args.cache.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    sys.path.insert(0,str(args.metrics_dir.resolve()))
    import possession_metrics as metrics
    train(args)
    with np.load(HERE/"model"/"trees.npz") as archive:
        models = (dict(archive), load_temporal(args.out/"temporal.npz"))
    valid = {m:make_scores(args,m,models) for m in (*VALID,DFL_VALID)}
    def objective(rows):
        return .5*rows[DFL_VALID][0] + .5*np.mean([rows[m][0] for m in VALID])
    grid = [(0,3)] + [(mix,p) for mix in (.5,1.) for p in (1,3,6,12)]
    trials = []
    for mix,p in grid:
        rows = {m:score_match(s,mix,p,metrics) for m,s in valid.items()}
        trials.append({"mix":mix,"penalty":p,"score":objective(rows),"validation":rows})
    incumbent = trials[0]
    best = max(trials,key=lambda t:t["score"])
    params = {key:best[key] for key in ("mix","penalty")}
    (args.out/"choice.json").write_text(json.dumps(params)+"\n")
    print("Frozen external validation choice",params,flush=True)
    tests = {}
    for match in TEST:
        samples = make_scores(args,match,models)
        tests[match] = {"incumbent":score_match(samples,0,3,metrics),
                        "selected":score_match(samples,**params,metrics=metrics)}
    avg = {k:np.mean([v[k] for v in tests.values()],axis=0).tolist() for k in ("incumbent","selected")}
    wins = sum(v["selected"][0] > v["incumbent"][0] for v in tests.values())
    promote = bool(best["score"] > incumbent["score"] and wins >= 2 and avg["selected"][0]>avg["incumbent"][0])
    report = {"metrics":["spellF1","macroF1"],"validation_trials":trials,"selection":params,
              "held_out":tests,"mean":avg,"wins":wins,"promote":promote}
    (args.out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"mean":avg,"wins":wins,"promote":promote}))


if __name__ == "__main__":
    main()
