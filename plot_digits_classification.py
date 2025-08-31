# plot_digits_classification.py
from utils import (
    load_digits_data,
    flatten_images,
    split_data,
    build_classifier,
    train_classifier,
    predict,
    visualize_training_samples,
    visualize_predictions,
    print_classification_report,
    plot_confusion_matrix,
    rebuild_report_from_cm,
)
import matplotlib.pyplot as plt


def main():
    # Load & visualize a few samples
    digits = load_digits_data()
    visualize_training_samples(digits, n=4)

    # Prepare data
    data = flatten_images(digits.images)
    X_train, X_test, y_train, y_test = split_data(
        data, digits.target, test_size=0.5, shuffle=False
    )

    # Train & predict
    clf = build_classifier(gamma=0.001)
    train_classifier(clf, X_train, y_train)
    predicted = predict(clf, X_test)

    # Visualize predictions & print reports
    visualize_predictions(X_test, predicted, n=4)
    print_classification_report(clf, y_test, predicted)
    disp = plot_confusion_matrix(y_test, predicted, title="Confusion Matrix")
    rebuild_report_from_cm(disp.confusion_matrix)

    # Show all figures at the end
    plt.show()


if __name__ == "__main__":
    main()
