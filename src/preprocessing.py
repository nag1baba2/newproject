import pandas as pd

def preprocess(df):
    df = df.copy()

    # Drop useless columns
    df.drop(['Name', 'Ticket', 'Cabin'], axis=1, inplace=True)

    # Fill missing values
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

    # Convert categorical to numeric
    df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

    return df