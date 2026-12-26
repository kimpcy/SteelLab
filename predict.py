"""Interactive terminal predictor (run advanced.py first)."""
from pathlib import Path
import pandas as pd
import joblib
from steel import FEATURES
from dashboard_core import screen

if __name__=="__main__":
    data=pd.read_csv("data/steel_strength.csv")
    models=joblib.load("advanced_results/models.joblib")
    values={}
    for feature in FEATURES:
        minval,maxval=data[feature].min(),data[feature].max()
        values[feature]=float(input(f"{feature.upper()} wt% [{minval:.4f} to {maxval:.4f}]: "))
    predictions,distance=screen(values,data,models)
    print("Predicted properties (screening only, not validated for design):")
    for key,value in predictions.items():
        print(f"{key}: {value:.2f} {'%' if key=='elongation' else 'MPa'}")
    print(f"Nearest observed composition distance (normalized): {distance:.4f}")
