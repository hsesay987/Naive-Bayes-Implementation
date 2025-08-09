import numpy
import random
import time
import math

def main():
    # Load training and testing data also works for "buyTesting".txt and "buyTraining".txt
    trainingFile = "irisTraining.txt"
    testingFile = "irisTesting.txt"

    Xtrain = numpy.loadtxt(trainingFile)
    n = Xtrain.shape[0]  # Number of points in training data
    d = Xtrain.shape[1] - 1  # Number of dimensions (attributes)

    Xtest = numpy.loadtxt(testingFile)
    nn = Xtest.shape[0]  # Number of points in testing data

    # Training - Collect mean and standard deviation for each dimension for each class
    # Also calculate P(C+) and P(C-)

    # Separate classes (assuming -1 and 1 as class labels)
    C_plus = Xtrain[Xtrain[:, d] == 1]
    C_minus = Xtrain[Xtrain[:, d] == -1]

    # Calculate class probabilities
    P_C_plus = len(C_plus) / n
    P_C_minus = len(C_minus) / n

    # Calculate means and stds for each class
    means_plus = numpy.mean(C_plus[:, :d], axis=0)
    stds_plus = numpy.std(C_plus[:, :d], axis=0)

    means_minus = numpy.mean(C_minus[:, :d], axis=0)
    stds_minus = numpy.std(C_minus[:, :d], axis=0)

    # Avoid division by zero for attributes with zero std
    stds_plus = numpy.where(stds_plus == 0, 1e-10, stds_plus)
    stds_minus = numpy.where(stds_minus == 0, 1e-10, stds_minus)

    # Testing
    tp = 0  # True Positive
    fp = 0  # False Positive
    tn = 0  # True Negative
    fn = 0  # False Negative

    for i in range(nn):
        xi = Xtest[i, :d]
        true_label = Xtest[i, d]

        # Calculate P(Xi|C+) and P(Xi|C-)
        # Using log probabilities to avoid underflow
        log_P_Xi_C_plus = 0
        log_P_Xi_C_minus = 0

        for j in range(d):
            # Gaussian probability density function
            exponent_plus = -((xi[j] - means_plus[j]) ** 2) / (2 * stds_plus[j] ** 2)
            gaussian_plus = (1 / (stds_plus[j] * math.sqrt(2 * math.pi))) * math.exp(exponent_plus)
            log_P_Xi_C_plus += math.log(gaussian_plus) if gaussian_plus > 0 else -float('inf')

            exponent_minus = -((xi[j] - means_minus[j]) ** 2) / (2 * stds_minus[j] ** 2)
            gaussian_minus = (1 / (stds_minus[j] * math.sqrt(2 * math.pi))) * math.exp(exponent_minus)
            log_P_Xi_C_minus += math.log(gaussian_minus) if gaussian_minus > 0 else -float('inf')

        # Add class priors
        log_P_C_plus_Xi = log_P_Xi_C_plus + math.log(P_C_plus)
        log_P_C_minus_Xi = log_P_Xi_C_minus + math.log(P_C_minus)

        # Predict class
        if log_P_C_plus_Xi > log_P_C_minus_Xi:
            predicted_label = 1
        else:
            predicted_label = -1

        # Update confusion matrix
        if predicted_label == 1 and true_label == 1:
            tp += 1
        elif predicted_label == 1 and true_label == -1:
            fp += 1
        elif predicted_label == -1 and true_label == -1:
            tn += 1
        elif predicted_label == -1 and true_label == 1:
            fn += 1

    # Calculate metrics
    accuracy = (tp + tn) / nn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    # Print results
    print(f"Classification Accuracy: {accuracy:.4f}")
    print(f"True Positives (TP): {tp}")
    print(f"False Positives (FP): {fp}")
    print(f"True Negatives (TN): {tn}")
    print(f"False Negatives (FN): {fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")


if __name__ == "__main__":
    main()
 
