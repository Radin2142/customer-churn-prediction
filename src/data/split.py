from sklearn.model_selection import train_test_split

def splitter(data, target_col:str, testSize=0.15, valSize=0.15):

    X = data.drop(target_col, axis=1)
    y = data[target_col]

    # First split: Train and Temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, 
        test_size=testSize + valSize, 
        random_state=42, 
        stratify=y
    )

    # Second split: Validation and Test
    relative_test_size = testSize / (testSize + valSize)

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
    
    