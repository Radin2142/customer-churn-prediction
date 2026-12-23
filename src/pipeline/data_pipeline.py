from data.load import load_data
from data.data_processing import preprocess_data
from data.split import splitter
from data.encoding import encode_target


def data_prepare():

    # Loading the data
    data = load_data()

    # Preprocess the data
    data = preprocess_data(data)

    # Split data into train/validation/test
    X_train, X_val, X_test, y_train, y_val, y_test = splitter(
        data,
        target_col="Churn",
        testSize=0.15,
        valSize=0.15
    )

   
    y_train, y_val, y_test = encode_target(y_train=y_train, y_val=y_val, y_test=y_test)
    
    return X_train, X_val, X_test, y_train, y_val, y_test
