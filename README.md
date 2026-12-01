# F1 Podium Classifier

Predicts whether a driver finishes on the podium (top 3) using synthetic race data.

## Structure
```
f1_podium_classifier/
├── data/            # f1_races.csv (generated)
├── models/          # podium_model.joblib (saved model)
├── reports/         # metrics.txt
├── src/
│   ├── config.py        # paths, feature lists
│   ├── generate_data.py # builds the synthetic CSV
│   ├── train.py         # trains + evaluates + saves model
│   └── predict.py       # example inference
└── requirements.txt
```

## Run
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
python src/predict.py
```
