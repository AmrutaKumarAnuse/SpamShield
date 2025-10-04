"""SpamShield - Email Spam Detection using Naive Bayes and NLP"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import argparse, os

DATASET_PATH = os.path.join('dataset', 'spam_sample.csv')

def load_data():
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        print(f"Loaded dataset with {len(df)} rows")
    else:
        # Fallback small dataset
        data = {
            'label': ['ham','spam','ham','spam'],
            'message': [
                'Hi there, how are you?',
                'Congratulations! You won a lottery.',
                'Are we still meeting tomorrow?',
                'Free entry in 2 tickets to Bahamas!!!'
            ]
        }
        df = pd.DataFrame(data)
        print("Loaded fallback dataset")
    return df

def train_and_evaluate():
    df = load_data()
    X = df['message']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    text_clf = Pipeline([
        ('vect', CountVectorizer()),
        ('tfidf', TfidfTransformer()),
        ('clf', MultinomialNB())
    ])

    text_clf.fit(X_train, y_train)
    preds = text_clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true', help='Train and evaluate the model')
    args = parser.parse_args()
    if args.train:
        train_and_evaluate()
    else:
        print("Run with --train to train and evaluate model")
