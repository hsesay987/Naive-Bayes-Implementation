# Gaussian Naive Bayes Classifier

This Python script implements a simple Gaussian Naive Bayes classifier for binary classification. It reads training and testing data from text files, trains the model by estimating Gaussian parameters for each class, and evaluates classification performance on the test set.

---

## Features

- Supports binary classification with class labels `1` and `-1`.
- Calculates mean and standard deviation for each attribute per class.
- Uses Gaussian probability density function to estimate likelihoods.
- Computes classification metrics including accuracy, precision, recall, and confusion matrix (TP, FP, TN, FN).
- Avoids numerical underflow by using log probabilities.
- Handles zero standard deviation cases gracefully.

---

## Data Format

The script expects input data files (training and testing) in plain text format (`.txt`). Each file should follow this format:

- Each row represents one data point.
- All columns except the last one are numerical attributes/features.
- The last column is the class label, which must be either `1` or `-1`.
- Columns should be separated by whitespace (spaces or tabs).

Example (`irisTraining.txt` or `irisTesting.txt`):

```
5.1 3.5 1.4 0.2 1
6.2 3.4 5.4 2.3 -1
...
```

---

## How to Run

1. Place your training data file (e.g., `irisTraining.txt`) and testing data file (e.g., `irisTesting.txt`) in the same directory as the script.

2. Update the filenames in the script if needed:

   ```python
   trainingFile = "irisTraining.txt"
   testingFile = "irisTesting.txt"
   ```

3. Run the script with Python 3:

   ```bash
   python your_script_name.py
   ```

4. The script will output classification accuracy, confusion matrix counts, precision, and recall.

---

## Dependencies

- Python 3.x
- `numpy` (for data loading and numerical operations)

Install numpy if you don't have it:

```bash
pip install numpy
```

---

## Notes

- This implementation assumes binary classification with labels `1` and `-1`.
- The script uses a Gaussian distribution assumption for each attribute within each class.
- The model is trained on the provided training data and then evaluated on the testing data.
- The classifier can be adapted to other datasets if they follow the same format described above.

---

## License

This project is provided as-is for educational and experimental purposes.

---

If you have any questions or need help using this script, feel free to reach out!
