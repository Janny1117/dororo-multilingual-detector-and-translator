import matplotlib.pyplot as plt
import numpy as np
import os

def visualize_benchmarking():
    """
    Generate benchmarking visualizations for multiple models using TF-IDF features.
    """
    # Define models with TF-IDF explicitly
    models = ['Naive Bayes (TF-IDF)', 'Logistic Regression (TF-IDF)']

    # Example metrics (replace these with your actual evaluation results)
    accuracy = [0.92, 0.95]
    precision = [0.91, 0.94]
    f1_score = [0.90, 0.945]

    # X-axis positions
    x = np.arange(len(models))
    width = 0.25  # Width of bars

    # Create the plot
    fig, ax = plt.subplots(figsize=(8,5))
    rects1 = ax.bar(x - width, accuracy, width, label='Accuracy', color='skyblue')
    rects2 = ax.bar(x, precision, width, label='Precision', color='lightgreen')
    rects3 = ax.bar(x + width, f1_score, width, label='F1-Score', color='salmon')

    # Labels and titles
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.05)
    ax.set_title('Model Benchmarking (TF-IDF Features)')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()

    # Annotate bars with values
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0,3),
                        textcoords="offset points",
                        ha='center', va='bottom')

    # Make folder if it doesn't exist
    os.makedirs("evaluation", exist_ok=True)
    plt.tight_layout()
    plt.savefig("evaluation/model_benchmark.png")
    plt.show()

if __name__ == "__main__":
    visualize_benchmarking()