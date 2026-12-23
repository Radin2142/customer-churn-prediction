import pandas as pd

def preprocess_data(data: pd.DataFrame):

    data = data.drop("customerID", axis=1)

    data['TotalCharges'] = data['TotalCharges'].str.strip()

    data['TotalCharges'] = pd.to_numeric(
        data['TotalCharges'],
        errors='coerce'
    )

    data['TotalCharges'] = data['TotalCharges'].fillna(0) 

    return data

