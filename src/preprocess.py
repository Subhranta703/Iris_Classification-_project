from sklearn.model_selection import train_test_split

def preprocess(df):
    """Split features and labels, train-test split"""
    X = df.drop(columns=['species'])
    y = df['species']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test
