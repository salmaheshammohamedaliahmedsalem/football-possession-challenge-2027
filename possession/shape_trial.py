"""External-only, match-disjoint selection of the team-shape challenger."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from broadcast import TRAIN, VALID
from challenger import DFL_TRAIN, DFL_VALID, HERE, external, score_match, train
from shape import shape_features
from temporal import load_temporal, temporal_scores

TRAIN_GAMES = TRAIN + VALID + ("1986691","1996435","1996436","2006229","2006363","2007448")
VALID_GAMES = ("2007721","2010085")
TEST_GAMES = ("2011166","2013725","2015213","2016236","2017461")
SEEDS = (719,2029)


def score_inputs(args, game, current, new_models):
    result = []
    for x,y in external(args,game,shape_features):
        old = temporal_scores(current,x[:,:33])
        new = np.mean([temporal_scores(m,x) for m in new_models],axis=0)
        result.append((y,old,new))
    return result


def main():
    parser = argparse.ArgumentParser()
    for flag in ("dfl","broadcast","cache","metrics-dir","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args = parser.parse_args()
    args.cache = args.cache / "shape67"
    for path in (args.dfl,args.cache,args.out):
        path.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    sys.path.insert(0,str(args.metrics_dir.resolve()))
    import possession_metrics as metrics
    models = []
    for seed in SEEDS:
        name = f"shape-{seed}.npz"
        train(args,(DFL_TRAIN,TRAIN_GAMES),shape_features,seed,1050,name)
        models.append(load_temporal(args.out/name))
    incumbent = load_temporal(HERE/"temporal_model"/"temporal.npz")
    validation = {g:score_inputs(args,g,incumbent,models) for g in (*VALID_GAMES,DFL_VALID)}
    trials = []
    for mix,penalty in [(0.,1)] + [(w,p) for w in (.5,1.) for p in (.5,1,2,4)]:
        per_game = {g:score_match(rows,mix,penalty,metrics) for g,rows in validation.items()}
        # Provider-balanced validation, unchanged from the previous experiment.
        score = .5*per_game[DFL_VALID][0]+.5*np.mean([per_game[g][0] for g in VALID_GAMES])
        trials.append(dict(mix=mix,penalty=penalty,score=score,games=per_game))
    best = max(trials,key=lambda t:t["score"])
    choice = {k:best[k] for k in ("mix","penalty")}
    (args.out/"choice.json").write_text(json.dumps(choice)+"\n")
    print("Choice frozen before opening holdouts",choice,flush=True)
    test = {}
    for game in TEST_GAMES:
        rows = score_inputs(args,game,incumbent,models)
        test[game] = {"previous":score_match(rows,0,1,metrics),
                      "selected":score_match(rows,**choice,metrics=metrics)}
    mean = {k:np.mean([r[k] for r in test.values()],axis=0).tolist() for k in ("previous","selected")}
    wins = sum(r["selected"][0]>r["previous"][0] for r in test.values())
    promote = bool(best["score"]>trials[0]["score"] and wins>=4 and mean["selected"][0]>mean["previous"][0])
    report = dict(metric_order=["spellF1","macroF1"],validation=trials,choice=choice,
                  holdout=test,mean=mean,wins=wins,promote=promote)
    (args.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(mean=mean,wins=wins,promote=promote)))


if __name__ == "__main__":
    main()
