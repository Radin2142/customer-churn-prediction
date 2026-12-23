import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "Data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

def load_data():
    
    data = pd.read_csv(DATA_PATH)
    
    return data