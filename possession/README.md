# Reproduce Spain Lesgo's possession prediction

The selected model is a dilated temporal convolutional network. It reads automatic tactical tracking on the local machine. The included weights and configuration reproduce the submitted CSV. The repository contains no challenge match assets or frame-level predictions.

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

Expected SHA-256: `dce62b97435cec7e5a007d4b2f8c99bc15b3091fff73bc518df539ea320524c3`. The organizer's format validator is `python official/evaluation/validate_submission.py Spain_Lesgo.csv` with the evaluation dependencies installed.

## Model

We compute 33 tracking features at 5 Hz, including team distances to the ball, changes in contact evidence, ball speed, distance to pitch edges, and collective player motion. One binary validity channel accompanies each feature. Observations before and after a tracking gap help recover the last or next plausible owner. Five residual convolution blocks, with dilations of 1, 2, 4, 8 and 16, cover 12.6 seconds at the feature level. Averaging logits from both team orderings makes the home/away inference symmetric. A three-state Viterbi decoder penalizes each change by one logit unit. Each 25 Hz frame takes the nearest decoded state within its half; outside the published blocks the model writes X.

The model learns when to retain control through a pass or deflection and when motion indicates a stoppage. A whistle, an off-camera turnover, and long gaps can give ambiguous evidence. No video or Smart Tagging is required. Organizer possession labels were excluded from training, tuning and model selection.

## External training and selection

Four DFL matches (J03WMX, J03WN1, J03WPY, J03WQQ) and two SkillCorner matches (1874553, 1886347) train the network. DFL includes clean and synthetically occluded views. SkillCorner uses detected ball and player positions only. The reference uses team possession from phases of play, fills gaps with the tracking provider's possession group, and assigns D when both are absent. Provider coverage and possession conventions introduce label uncertainty.

Selection uses J03WOH and SkillCorner matches 1899585 and 1925299. The selection score gives the DFL match and the pair of A-League matches equal weight. We considered the existing trees, the temporal network and an equal-logit ensemble, with decoder settings fixed by external validation. Three separate SkillCorner matches form the final holdout. The promotion rule requires higher validation spellF1, higher mean holdout spellF1, and improvements on at least two of the three holdouts. The network alone with a switch penalty of 1 won. On the holdout its mean spellF1 / macroF1 were 0.636 / 0.911 versus 0.473 / 0.817 for the previous entry. Results are measured at 5 Hz and averaged equally by half and match. [Selection grid and per-match scores](temporal_model/comparison.json).

## Repeat the experiment

The scripts download pinned external datasets and cache features locally. Use a new cache directory for a clean run. The previous model weights in `possession/model/` are required only to repeat the comparison.

```sh
git clone https://github.com/metrica-sports/more-than-a-hack-2027.git official
git -C official checkout 3de6b60aeabd2475d95879a651d38b72bc4fba00
python -m pip install -r possession/requirements-training.txt
python possession/challenger.py \
  --dfl /tmp/spain-dfl --broadcast /tmp/spain-aleague \
  --cache /tmp/spain-features --metrics-dir official/evaluation \
  --out possession/temporal_model
```

## Credits

Bassek, Rein, Weber and Memmert (2025), *An integrated dataset of spatiotemporal and event data in elite soccer*. DFL / Sportec Solutions. [Dataset](https://doi.org/10.6084/m9.figshare.28196177) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We downsampled tracking, synthesized missing observations and trained on derived features.

SkillCorner Open Data, Australian A-League. We used detected positions, possession groups and phases as described above. [Data and documentation](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656) · [Repository license](SkillCorner-LICENSE.txt).
