# External model comparison

The incumbent uses 33 geometric and temporal features. The challenger appends 17 home/away feature pairs describing visible team extent and motion, ball location relative to each team, nearby passing options, player-ball closing speed and projected receiving distance. All 67 features have a missing-observation indicator. Home/away and pitch orientation are handled symmetrically. Two temporal networks with different seeds learn on the same games; their logits are averaged.

## Reproduce training, selection and evaluation

From the repository root, install the pinned training requirements and use the organizer's metric implementation at its pinned commit:

```sh
git clone https://github.com/metrica-sports/more-than-a-hack-2027.git official
git -C official checkout 3de6b60aeabd2475d95879a651d38b72bc4fba00
python -m pip install -r possession/requirements-training.txt
python possession/shape_trial.py --dfl /tmp/shape-dfl --broadcast /tmp/shape-broadcast \
  --cache /tmp/shape-features --metrics-dir official/evaluation --out possession/shape_model
```

Whole games are assigned to a single role in this experiment. Four DFL games (J03WMX, J03WN1, J03WPY, J03WQQ) and ten A-League games (1874553, 1886347, 1899585, 1925299, 1986691, 1996435, 1996436, 2006229, 2006363, 2007448) train the networks. DFL includes clean and synthetically occluded observations. Broadcast inputs retain only detected positions. Two broadcasts that previously served as validation games move into training for this round.

J03WOH, 2007721 and 2010085 select the mixture and transition penalty. Validation assigns half its weight to the German game and half to the two broadcasts. The incumbent is included with its frozen decoder. For the alternatives, the new pair of networks contribute 50% or 100% of the logits. Penalties tested are 0.5, 1, 2 and 4. Highest validation spellF1 fixes the choice before the test games are evaluated.

Five additional broadcasts (2011166, 2013725, 2015213, 2016236, 2017461) compare the frozen choice and incumbent. Promotion requires a higher validation score, higher mean test spellF1, and wins on at least four of five games. [Machine-readable results](shape_model/report.json) report spellF1 and macroF1, in that order. Each half and each match receive equal weight, with evaluation at 5 Hz.

Reference labels and rights follow the [data credits and possession definitions](README.md). Different clubs can recur across games in the same league. Camera coverage can distort measured team shape; sparse tracking and referee decisions remain sources of error.
