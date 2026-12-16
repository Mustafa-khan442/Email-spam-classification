# Email Spam Classification

## Project Overview
This project is an Email Spam Classification system developed using Python and Machine Learning. It classifies emails into two categories:

- **Spam:** Unwanted or suspicious emails.
- **Ham:** Genuine emails.

The project uses TF-IDF for text feature extraction and Multinomial Naive Bayes for email classification.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- NumPy
- NLTK / Regular Expressions
- Joblib

## Project Workflow
1. Load the email dataset.
2. Remove duplicate records.
3. Convert text to lowercase.
4. Remove punctuation and special characters.
5. Split the dataset into training and testing sets (80/20).
6. Apply TF-IDF Vectorization.
7. Train the Multinomial Naive Bayes model.
8. Evaluate model performance.
9. Save the trained model and TF-IDF vectorizer.

## Dataset
- Dataset file: `combined_enron.csv`
- Total records after removing duplicates: **30,153**
- Training samples: **24,122**
- Testing samples: **6,031**
- Target labels: `spam` and `ham`

## Model Details
**Algorithm:** Multinomial Naive Bayes

**Feature Extraction:** TF-IDF Vectorizer

**Maximum Features:** 5,000

**Train-Test Split:** 80% Training / 20% Testing

## Model Performance

**Accuracy: 98.29%**

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Ham | 0.99 | 0.98 | 0.98 |
| Spam | 0.98 | 0.99 | 0.98 |

### Confusion Matrix

```text
[[3053   65]
 [  38 2875]]
```

- True Negative: 3053
- False Positive: 65
- False Negative: 38
- True Positive: 2875

## Project Files

```text
Email-spam-classification/
│
├── detector.py
├── combined_enron.csv
├── spam_model.pkl
├── tfidf_vectorizer.pkl
├── README.md
├── LICENSE
└── .gitignore
```

## Installation

Install the required libraries:

```bash
pip install pandas numpy scikit-learn joblib
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/Mustafa-khan442/Email-spam-classification.git
```

2. Open the project directory:

```bash
cd Email-spam-classification
```

3. Place `combined_enron.csv` in the project directory if it is not included in the repository.

4. Run the project:

```bash
python detector.py
```

The script will preprocess the dataset, train the model, evaluate its performance, and save the trained model and vectorizer.

## Future Improvements
- Test additional machine learning algorithms.
- Improve text preprocessing.
- Evaluate performance on unseen email datasets.
- Develop a user-friendly email classification interface.

## Author
**Mustafa Khan**

GitHub: [Mustafa-khan442](https://github.com/Mustafa-khan442)

---

*This project was developed as part of a Machine Learning Internship task.*