from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
import joblib
from preprocessing import data_loader, data_cleaner

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.model_selection import train_test_split


def model_pip():

    text_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            stop_words='english'
        ))
    ])

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median'))
    ])

    preprocessor = ColumnTransformer([
        ('text', text_pipeline, 'text'),
        ('numeric', numeric_pipeline,
         ['year', 'month', 'day_of_week', 'hour'])
    ])

    pip = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    return pip

def train_model(df):

    df = data_cleaner(df.copy())

    y = df['Spam/Ham']

    X = df[
        ['text', 'year', 'month', 'day_of_week', 'hour']
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipeline = model_pip()
    pipeline.fit(X_train, y_train)

    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    return (pipeline,
        y_pred_train,
        y_pred_test,
        y_train,
        y_test
    )


def cal_model(y_pred_train, y_pred_test, y_train, y_test):

    datasets = {
        'Train': (y_train, y_pred_train),
        'Test': (y_test, y_pred_test)
    }
    results = []
    for name, (y_true, y_pred) in datasets.items():

        acc = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)

        confusion = confusion_matrix(y_true, y_pred)
        CR = classification_report(y_true, y_pred)
        results.append({
            'name': name,
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': confusion,
            'classification_report': CR
        })

        print(f'\n\n ==> {name} Metrics <==')

        print(f'Accuracy -> {acc * 100:.3f}%')
        print(f'Precision -> {precision * 100:.3f}%')
        print(f'Recall -> {recall * 100:.3f}%')
        print(f'F1 -> {f1 * 100:.3f}%')

        print(f'\nConfusion Matrix:\n{confusion}')
        print(f'\nClassification Report:\n{CR}')

def save_model(pipeline, path):
    joblib.dump(pipeline, path)
    print(f'Model saved at {path}')

def main():
    df = data_loader()
    pipeline, y_pred_train, y_pred_test, y_train, y_test = train_model(df)

    cal_model(
        y_pred_train,
        y_pred_test,
        y_train,
        y_test
    )

    # save_model(pipeline, './models/spam_ham_model.pkl')
if __name__ == '__main__':
    main()
