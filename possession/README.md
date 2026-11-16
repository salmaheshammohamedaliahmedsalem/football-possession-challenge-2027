# Reproduce Spain Lesgo's possession prediction

The selected model averages two dilated temporal networks trained on ball interactions and team shape. The included weights reproduce the competition CSV from local tactical tracking.

## Inference

Use Python 3.14.3 and run from the repository root. Set TACTICAL to the directory containing the two licensed ATD files, or pass their paths separately.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r possession/requirements.txt
python possession/predict.py \
  --meta "$TACTICAL/BAR-ATH_tactical_atd.xml" \
  --tracking "$TACTICAL/BAR-ATH_tactical_atd.txt" \
  --out Spain_Lesgo.csv
shasum -a 256 Spain_Lesgo.csv
```

Expected SHA-256: `ff8d7087f7eb2cc63853da2b001d42f093c6596c0f892670252a2ff929f3f613`. The organizer's format validator is `python official/evaluation/validate_submission.py Spain_Lesgo.csv` with the evaluation dependencies installed.

## Model and results

At 5 Hz we compute 67 features and their validity indicators. Team shape, speed and player-ball closing motion supplement short-range contact evidence. Two networks with independent initializations estimate home, away and dead-ball scores. Their averaged logits feed a Viterbi decoder with a one-unit switch cost. Each video frame inherits the closest decoded state within the official half block. Frames elsewhere receive X.

On five previously unused A-League broadcasts, the selected model achieved 0.629 mean spellF1 versus 0.541 for the incumbent. It won on each game. Mean macroF1 increased from 0.864 to 0.893. [External splits, training commands and evaluation](team_shape.md) · [Per-game scores and validation sweep](shape_model/report.json).

SkillCorner reference labels use phases of play with the tracking possession group as fallback. We assign D when both are absent. Gaps in provider coverage can therefore look like dead balls. The Barcelona run uses the licensed automatic tactical tracking and organizer frame contract. All training and model selection use external examples.

## Credits

Bassek, Rein, Weber and Memmert (2025), *An integrated dataset of spatiotemporal and event data in elite soccer*. DFL / Sportec Solutions. [Dataset](https://doi.org/10.6084/m9.figshare.28196177) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We downsampled tracking, synthesized missing observations and trained on derived features.

SkillCorner Open Data, Australian A-League. We used detected positions, possession groups and phases as described above. [Data and documentation](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656) · [Repository license](SkillCorner-LICENSE.txt).
