import joblib
import pandas as pd



def preprocess_input(user_input):

    data = user_input.model_dump(exclude={"age"})

    df = pd.DataFrame([data])

    df = df.reindex(columns=['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
       'PhoneService', 'MultipleLines', 'InternetService',
       'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
       'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
       'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges',
       'TotalCharges'])

    

    return df