import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import matplotlib.pyplot as plt
import joblib
import os

def evaluate_model_performance(data_path, tfidf_vectorizer, nb_model, lr_model, output_dir):
    try:
        print("Loading test data...")
        dataset = pd.read_csv(data_path)
        print(f"Loaded {len(dataset)} samples from: {data_path}")

        if 'Text' not in dataset.columns or 'language' not in dataset.columns:
            raise KeyError("Dataset must contain 'Text' and 'language' columns.")

        texts = dataset['Text'].astype(str)
        labels = dataset['language']

        # Transform data using TF-IDF
        print("Transforming text data...")
        tfidf_data = tfidf_vectorizer.transform(texts)

        # Evaluate Naive Bayes
        print("\n" + "="*70)
        print("Naive Bayes Model Evaluation")
        print("="*70)
        nb_predictions = nb_model.predict(tfidf_data)
        nb_accuracy = accuracy_score(labels, nb_predictions)
        print(f"Accuracy: {nb_accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(labels, nb_predictions))

        # Evaluate Logistic Regression
        print("\n" + "="*70)
        print("Logistic Regression Model Evaluation")
        print("="*70)
        lr_predictions = lr_model.predict(tfidf_data)
        lr_accuracy = accuracy_score(labels, lr_predictions)
        print(f"Accuracy: {lr_accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(labels, lr_predictions))

        # Save confusion matrices
        os.makedirs(output_dir, exist_ok=True)
        
        # Confusion matrix for Naive Bayes
        print("\nGenerating confusion matrix for Naive Bayes...")
        cm_nb = confusion_matrix(labels, nb_predictions, labels=nb_model.classes_)
        disp_nb = ConfusionMatrixDisplay(confusion_matrix=cm_nb, display_labels=nb_model.classes_)
        disp_nb.plot(cmap='Blues')
        plt.title('Naive Bayes Confusion Matrix')
        plt.tight_layout()
        nb_path = os.path.join(output_dir, 'confusion_matrix_naive_bayes.png')
        plt.savefig(nb_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved to: {nb_path}")

        # Confusion matrix for Logistic Regression
        print("Generating confusion matrix for Logistic Regression...")
        cm_lr = confusion_matrix(labels, lr_predictions, labels=lr_model.classes_)
        disp_lr = ConfusionMatrixDisplay(confusion_matrix=cm_lr, display_labels=lr_model.classes_)
        disp_lr.plot(cmap='Greens')
        plt.title('Logistic Regression Confusion Matrix')
        plt.tight_layout()
        lr_path = os.path.join(output_dir, 'confusion_matrix_logistic_regression.png')
        plt.savefig(lr_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved to: {lr_path}")

        # Save results summary to text file
        summary_path = os.path.join(output_dir, 'evaluation_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("Model Evaluation Summary\n")
            f.write("="*70 + "\n\n")
            f.write(f"Test Data: {data_path}\n")
            f.write(f"Number of Samples: {len(dataset)}\n\n")
            
            f.write("Naive Bayes Model\n")
            f.write("-"*70 + "\n")
            f.write(f"Accuracy: {nb_accuracy:.4f}\n")
            f.write(classification_report(labels, nb_predictions))
            f.write("\n\n")
            
            f.write("Logistic Regression Model\n")
            f.write("-"*70 + "\n")
            f.write(f"Accuracy: {lr_accuracy:.4f}\n")
            f.write(classification_report(labels, lr_predictions))
        
        print(f"\nEvaluation summary saved to: {summary_path}")
        print("\nEvaluation completed successfully!")

        return {
            'nb_accuracy': nb_accuracy,
            'lr_accuracy': lr_accuracy,
            'nb_predictions': nb_predictions,
            'lr_predictions': lr_predictions
        }

    except FileNotFoundError as e:
        print(f"Error: File not found - {e}")
    except KeyError as e:
        print(f"Error: Missing column - {e}")
    except Exception as e:
        print(f"Error during evaluation: {e}")
        raise

# Main
if __name__ == "__main__":
    print("Model Evaluation")
    print("="*70 + "\n")

    project_dir = r"C:\Users\User\Downloads\NLP project"
    model_dir = os.path.join(project_dir, "model")
    test_data_path = os.path.join(model_dir, "test_data", "test_data.csv")
    output_dir = os.path.join(project_dir, "evaluation")

    try:
        # Load models and vectorizer
        print("Loading models and vectorizer...")
        tfidf_vectorizer = joblib.load(os.path.join(model_dir, 'tfidf_vectorizer.pkl'))
        nb_model = joblib.load(os.path.join(model_dir, 'naive_bayes_model.pkl'))
        lr_model = joblib.load(os.path.join(model_dir, 'logistic_regression_model.pkl'))
        print("Models loaded successfully!\n")

        # Run evaluation
        results = evaluate_model_performance(
            test_data_path, 
            tfidf_vectorizer, 
            nb_model, 
            lr_model,
            output_dir
        )

        # Print comparison summary
        if results:
            print("\n" + "="*70)
            print("Final Comparison")
            print("="*70)
            print(f"Naive Bayes Accuracy:        {results['nb_accuracy']:.4f}")
            print(f"Logistic Regression Accuracy: {results['lr_accuracy']:.4f}")
            print(f"Best Model: {'Logistic Regression' if results['lr_accuracy'] > results['nb_accuracy'] else 'Naive Bayes'}")

    except FileNotFoundError as e:
        print(f"\nError: Could not find required files.")
        print(f"Make sure you have run train.py first to generate the models.")
        print(f"Missing: {e}")
    
    except Exception as e:
        print(f"\nError: {e}")
        exit(1)