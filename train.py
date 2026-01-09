import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib
import os

def train_and_save_models(X_train, y_train, model_dir):
    """
    Train and save Naive Bayes and Logistic Regression models.
    """
    # Train Naive Bayes
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)

    # Train Logistic Regression
    lr_model = LogisticRegression(solver='lbfgs', max_iter=2000)
    lr_model.fit(X_train, y_train)

    # Ensure model directory exists
    os.makedirs(model_dir, exist_ok=True)

    # Save models
    joblib.dump(nb_model, os.path.join(model_dir, 'naive_bayes_model.pkl'))
    joblib.dump(lr_model, os.path.join(model_dir, 'logistic_regression_model.pkl'))

    return nb_model, lr_model

if __name__ == "__main__":
    # Load preprocessed data
    data_path = r"C:\Users\User\Downloads\NLP project\nlp_preprocessed_data.csv"
    try:
        data = pd.read_csv(data_path)
    except FileNotFoundError:
        print("Error: Preprocessed data file not found.")
        raise

    # Features and labels
    X = data['Text']
    y = data['language']

    # Split data: 90% train, 10% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )

    # Vectorize text
    tfidf_vectorizer = TfidfVectorizer()
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)

    # Save TF-IDF vectorizer
    model_dir = r"C:\Users\User\Downloads\NLP project\model"
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(tfidf_vectorizer, os.path.join(model_dir, 'tfidf_vectorizer.pkl'))

    # Train and save models
    nb_model, lr_model = train_and_save_models(X_train_tfidf, y_train, model_dir)

    # Save test set for evaluation
    test_dir = os.path.join(model_dir, 'test_data')
    os.makedirs(test_dir, exist_ok=True)
    pd.DataFrame({'Text': X_test, 'language': y_test}).to_csv(
        os.path.join(test_dir, 'test_data.csv'), index=False
    )

    print(f"✅ Training complete. Models, TF-IDF vectorizer, and test data saved in '{model_dir}'.")