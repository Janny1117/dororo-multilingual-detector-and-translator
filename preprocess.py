import pandas as pd
import os
import re

def preprocess_data(input_file):
    """
    Load, validate, and preprocess the dataset.
    """
    # Load data
    try:
        data = pd.read_csv(input_file, encoding='utf-8')  # Ensure UTF-8
    except FileNotFoundError:
        print(f"Error: The file '{input_file}' was not found.")
        print("Current Working Directory:", os.getcwd())
        print("Files in Directory:", os.listdir())
        raise

    # Validate data
    required_columns = ['Text', 'language']  # Correct headers
    if not all(col in data.columns for col in required_columns):
        raise ValueError(f"Dataset must contain the following columns: {required_columns}")

    # Check for missing values in 'Text' and 'language'
    if data['Text'].isnull().any() or data['language'].isnull().any():
        print("Warning: Dataset contains missing values in 'Text' or 'language' columns.")
        print("Rows with missing values will be dropped.")

    # Drop rows with missing values in 'Text' or 'language'
    processed_data = data.dropna(subset=['Text', 'language'])

    # Clean text in the 'Text' column
    processed_data['Text'] = processed_data['Text'].apply(clean_text)

    # Save the preprocessed data to a new CSV file
    processed_data.to_csv("C:\\Users\\User\\Downloads\\NLP project\\nlp_preprocessed_data.csv", index=False, encoding='utf-8')

    return processed_data

def clean_text(text, remove_punct=True):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    if remove_punct:
        # Keep hyphens and apostrophes
        text = re.sub(r"[^\w\s'-]", '', text)
    return text

if __name__ == "__main__":
    # Define the file path
    file_path = r"C:\Users\User\Downloads\NLP project\dataset.csv"

    # Run preprocessing
    data = preprocess_data(file_path)
    print(data.head())
