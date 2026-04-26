# Model-Food-Order-Delivery-Times

Build a predictive solution to estimate time taken for a delivery and write a
Python application that can make these predictions.

## Reproducible course experiment

Environment used in this workspace:

- Python 3.9.12
- pandas 1.4.2
- scikit-learn 1.0.2
- matplotlib 3.5.1
- joblib

Run the full baseline/model comparison experiment from this directory:

```bash
python3 run_model_food_experiments.py
```

The script trains the mean baseline and multiple classic regression models on a
fixed 80/20 split, writes metrics and figures to `artifacts/`, saves the best
model as `artifacts/best_model.joblib`, and scores `data_to_predict.zip` to:

```text
artifacts/Scored_Output_best_model.tsv
```
