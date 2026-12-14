import pandas as  pd 
import re
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
from pathlib import Path

from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
path =  PROJECT_ROOT / 'data' / 'enron_spam_data.csv'
def data_loader(path=path):
    df = pd.read_csv(path , parse_dates=['Date'])
    return df

def text_cleaning(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

def preprocess_data(df):
    df = df.drop(columns='Unnamed: 0', axis=1)
    df["year"] = df["Date"].dt.year

    df["month"] = df["Date"].dt.month

    df["day_of_week"] = df["Date"].dt.dayofweek

    df["hour"] = df["Date"].dt.hour
    df['text'] = df['Subject'].fillna('') + ' ' + df['Message'].fillna('')
    df['text'] = df['text'].apply(text_cleaning)
    X_text = df['text']
    df['Spam/Ham'] = df['Spam/Ham'].map({'ham': 0, 'spam': 1})
    y = df['Spam/Ham']

    # Split the data into training and testing sets
    X_text_train, X_text_test, y_train, y_test = train_test_split(X_text, y, test_size=0.2, random_state=42)
    
    # Extract numerical features
    X_num = df[['year', 'month', 'day_of_week', 'hour']]
    X_num_train, X_num_test = train_test_split(X_num, test_size=0.2, random_state=42)
    
    return X_text_train, X_text_test, X_num_train, X_num_test, y_train, y_test

def vectorize_text(X_text_train, X_text_test):
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_text = vectorizer.fit_transform(X_text_train)
    X_test_text = vectorizer.transform(X_text_test)
    return X_train_text, X_test_text

def combine_features(X_train_text, X_test_text, X_num_train, X_num_test):
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_num_train)
    X_test_num = scaler.transform(X_num_test)
    X_train = hstack([
        X_train_text,
        csr_matrix(X_num_train)
    ], format='csr')

    X_test = hstack([
        X_test_text,
        csr_matrix(X_num_test)
    ], format='csr')
    
    return X_train, X_test

def main():
    df = data_loader()
    X_text_train, X_text_test, X_num_train, X_num_test, y_train, y_test = preprocess_data(df)
    X_train_text, X_test_text = vectorize_text(X_text_train, X_text_test)
    X_train, X_test = combine_features(X_train_text, X_test_text, X_num_train, X_num_test)
    
    print(f'shape of X_train: {X_train.shape}')
    print(f'shape of X_test: {X_test.shape}')
    print(f'shape of y_train: {y_train.shape}')
    print(f'shape of y_test: {y_test.shape}')

if __name__ == "__main__":
    main()