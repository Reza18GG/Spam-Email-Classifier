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

def data_cleaner(df):
    df = df.drop(columns='Unnamed: 0', axis=1)
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["hour"] = df["Date"].dt.hour
    df['text'] = df['Subject'].fillna(' ') + ' ' + df['Message'].fillna(' ')
    df['text'] = df['text'].apply(text_cleaning)

    df['Spam/Ham'] = df['Spam/Ham'].map({'spam': 1, 'ham': 0})
    
    return df
def main():
    df = data_loader()
    df = data_cleaner(df)
    print(df.sample(10))

if __name__ == "__main__":
    main()