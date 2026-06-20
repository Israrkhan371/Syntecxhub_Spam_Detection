# Spam Detection System

## Overview
Spam Detection System is a Python machine learning project that classifies text messages as spam or ham using a Scikit-Learn pipeline. It uses the public UCI SMS Spam Collection dataset, TF-IDF feature extraction, and a Multinomial Naive Bayes classifier to train on labeled message data and make predictions from the command line.

## Features
- Public dataset download and caching from the UCI SMS Spam Collection archive
- Text message classification into spam or ham
- Automated text preprocessing with lowercase conversion, punctuation removal, and whitespace normalization
- Train/test split for model evaluation
- Performance reporting with accuracy, precision, recall, F1 score, confusion matrix, and classification report
- Saved model pipeline for reuse with Joblib
- Simple command-line prediction flow

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-Learn
- Joblib

## Installation
1. Create and activate a virtual environment if desired.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run
1. Train the model:

```bash
python train.py
```

2. Run the prediction script:

```bash
python predict.py
```

The training script downloads the public dataset automatically, trains the model, and saves the pipeline to `models/spam_pipeline.pkl`.

## Training Instructions
1. Run the training script:

```bash
python train.py
```

The script downloads the public UCI SMS Spam Collection dataset, caches it to `data/spam.csv`, trains the model, prints evaluation metrics, and saves the pipeline to `models/spam_pipeline.pkl`.

## Prediction Instructions
1. Make sure the model has been trained first.
2. Run the prediction script:

```bash
python predict.py
```

3. Enter a message when prompted.

## Sample Output

```text
Enter message:
Congratulations! You won a free laptop.

Prediction: SPAM
```

## Future Improvements
- Add a larger real-world dataset for stronger model performance
- Try additional models such as Logistic Regression or SVM
- Add a web or desktop user interface
- Store training metadata and versioned model artifacts
- Add cross-validation and hyperparameter tuning

## 👨‍💻 Author
**Muhammad Israr Khan**

Machine Learning Intern @Syntecxhub

BS Computer Science – Bahria University Islamabad

LinkedIn: https://www.linkedin.com/in/muhammad-israr-khan-06a06628b/