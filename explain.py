import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os

def explain_model():
    """
    Generate SHAP explainability plots for Logistic Regression with TF-IDF.
    """
    # Define absolute paths
    project_dir = r"C:\Users\User\Downloads\NLP project"
    model_dir = os.path.join(project_dir, "model")
    evaluation_dir = os.path.join(project_dir, "evaluation")

    # Ensure evaluation folder exists
    os.makedirs(evaluation_dir, exist_ok=True)

    # Load the saved TF-IDF vectorizer and Logistic Regression model
    tfidf_vectorizer = joblib.load(os.path.join(model_dir, 'tfidf_vectorizer.pkl'))
    model = joblib.load(os.path.join(model_dir, 'logistic_regression_model.pkl'))

    # Load preprocessed training data
    data = pd.read_csv(os.path.join(project_dir, "nlp_preprocessed_data.csv"))
    X_train = tfidf_vectorizer.transform(data['Text'])  # 'Text' column

    # Sample background data for SHAP (100 samples)
    background_data = shap.utils.sample(X_train, 100, random_state=42)

    # Create SHAP explainer for linear model
    explainer = shap.LinearExplainer(model, background_data, feature_perturbation="interventional")

    # Example text for explanation
    example_text = ["Family"]  # Replace with any text
    transformed_example = tfidf_vectorizer.transform(example_text)

    # Get SHAP values
    shap_values = explainer.shap_values(transformed_example)

    # Save path for SHAP plot
    shap_path = os.path.join(evaluation_dir, "shap_summary.png")

    # Plot the SHAP summary (bar chart) without showing the figure
    shap.summary_plot(
        shap_values, 
        feature_names=tfidf_vectorizer.get_feature_names_out(), 
        plot_type="bar", 
        show=False
    )
    plt.tight_layout()
    plt.savefig(shap_path)
    plt.close()
    print(f"✅ SHAP summary plot saved at: {shap_path}")

if __name__ == "__main__":
    explain_model()