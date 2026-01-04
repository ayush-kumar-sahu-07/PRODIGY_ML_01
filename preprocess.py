import pandas as pd

def load_and_preprocess_data(path):
    df = pd.read_csv(path)

    # Select required columns
    df = df[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath', 'SalePrice']]

    # Create total bathrooms feature
    df['TotalBathrooms'] = df['FullBath'] + 0.5 * df['HalfBath']

    # Drop unused columns
    df = df.drop(['FullBath', 'HalfBath'], axis=1)

    # Handle missing values
    df = df.dropna()

    X = df[['GrLivArea', 'BedroomAbvGr', 'TotalBathrooms']]
    y = df['SalePrice']

    return X, y
