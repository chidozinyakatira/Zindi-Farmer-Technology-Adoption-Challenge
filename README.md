# Farmer Technology Adoption (DigiCow)

Predicting the probability that a smallholder farmer adopts a practice within
7, 90 and 120 days of their first training.

Score: 75% log loss and 25% ROC-AUC. **Best leaderboard score: 0.943 (v11).**

## The idea that worked
Prior records from May 2025 onwards cover the same period as the test set, so v11
adds them to the training data. Farmer and location statistics come from earlier
Prior records.

## What I tried

| Step | Leaderboard score |
|---|---|
| Train only, no Prior | 0.811 |
| Prior features (v3) | 0.887 |
| Train on Train plus all Prior | 0.921 |
| Prior for features only, calibrated | 0.927 |
| Handled unfinished observation windows, added topic and month rates | 0.935 |
| Heavier smoothing of noisy group features | 0.938 |
| Train on Train plus late Prior (v11) | 0.943 |
| Added late-Prior farmer history (v13) | 0.938 |
| Year x trainer x month rates (v14) | Lower |

I also tried upweighting late Prior rows (v15) and a different farmer-history
feature (v16).

## What I learned
- **Cross-validation was often too optimistic.** Early versions showed about 0.97
  while the leaderboard was far lower, because of leakage and a change over time.
- **Base rates matter for log loss.** Older data had different adoption rates.
- **Simpler was safer.** A 12-feature model scored about the same in
  cross-validation and on the leaderboard.

## Files
- `solution_v11.py`: a reconstruction of my best version, not the original file
- `experiments/v16_farmer_history.py`: the later version it was rebuilt from

## Limitations
- Month and trainer-month rates use Prior rows that are also training rows, so some
  rows see their own outcome.
- Printed cross-validation scores use Train only and an uncalibrated model, so
  they do not measure the submitted model.
- Using outcomes from the test period may not be possible in real deployment,
  where only information available at training time exists.

## Run
Put `Train.csv`, `Test.csv` and `Prior.csv` from the competition page in `data/`.
The data is not included.

    pip install -r requirements.txt
    python solution_v11.py
