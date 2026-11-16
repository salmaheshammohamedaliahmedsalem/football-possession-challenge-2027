# Team possession from tactical tracking

## Generate the competition CSV

Use Python 3.14 and run from the repository root. The numeric tree parameters and decoder setting in `possession/model/` are sufficient for inference. The tactical XML maps track slots to sides and the TXT supplies positions. The paths can point to separate directories.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r possession/requirements.txt
python possession/predict.py \
  --meta "$TACTICAL/BAR-ATH_tactical_atd.xml" \
  --tracking "$TACTICAL/BAR-ATH_tactical_atd.txt" \
  --out Spain_Lesgo.csv
```

Set `TACTICAL` to the tactical data directory before running. The expected SHA-256 is `ed4e6e50e2822591e91205c0f6ea699004a2924f7fa85d4fede5dc2e1b8de605`. Check with `shasum -a 256 Spain_Lesgo.csv`. The organizer's format check runs with `python "$OFFICIAL/evaluation/validate_submission.py" Spain_Lesgo.csv`, where `OFFICIAL` is the local challenge repository and its evaluation dependencies are installed.

## Reproduce the external experiment

The first two matches (J03WMX, J03WN1) train the trees. J03WOH selects the transition cost and smoothing window for the nearest-player comparator. J03WOY, J03WPY, J03WQQ and J03WR9 form the external test set. Splits keep whole games together. A second view of each half adds synthetic ball and player dropouts and position noise. Training additionally swaps team identities. Test corruption is deterministic and shared by both methods.

```sh
git clone https://github.com/metrica-sports/more-than-a-hack-2027.git official
git -C official checkout 3de6b60aeabd2475d95879a651d38b72bc4fba00
python -m pip install -r possession/requirements-training.txt
python possession/train_external.py --data /tmp/dfl-possession \
  --metrics-dir official/evaluation --out possession/model
python possession/benchmark.py --data /tmp/dfl-possession \
  --metrics-dir official/evaluation --out possession/model/benchmark.json
```

The scripts fetch a pinned revision of the [IDSSE mirror](https://huggingface.co/datasets/pysport/idsse-data/tree/a715a38dfbaf5f58e431727c2b78d174101a703c). Allow approximately 3 GB for the seven matches. They use the organizer's metric implementation with external labels at 5 Hz. Each match contributes equally. Within a match each half contributes equally. The [held-out benchmark](model/benchmark.json) contains the per-match values for both methods and both tracking conditions. The [validation sweep](model/external_results.json) records the original parameter selection.

## Model and limitations

At 5 Hz, the classifier combines closest and second-closest teammate and opponent distances, contact evidence in the preceding and following second, ball speed, distance to pitch edges and collective player motion. Longer gaps retain information from the last and next observed ball. A three-state Viterbi decoder imposes a cost for changing state. Each tactical frame inherits the nearest 5 Hz decision in its half. Frames outside the organizer's two tracking blocks receive X. The model infers stoppages from motion and geometry. Short deflections, off-camera changes and stationary open play can be ambiguous. External and competition annotators can define control differently.

## Data credit

Manuel Bassek, Robert Rein, Hendrik Weber and Daniel Memmert (2025), *An integrated dataset of spatiotemporal and event data in elite soccer*. DFL / Sportec Solutions. [Dataset](https://doi.org/10.6084/m9.figshare.28196177) · [Data descriptor](https://doi.org/10.1038/s41597-025-04505-y) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations include downsampling, conversion into features, synthetic noise, and fitted tree parameters.

Competition inputs are the organizer's licensed tactical tracking and published frame contract. This model's training and selection use external labels exclusively. The challenge video, public possession labels, prior competition scores, Smart Tagging, and manually created match annotations are unused by this pipeline.
