import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


df = pd.read_csv("emails.csv")

print(df.head())
print("Dataset shape:", df.shape)



# Check missing values

print("\nMissing values:")
print(df.isnull().sum().sum())



# 3. Check target distribution

print("\nClass distribution:")
print(df["Prediction"].value_counts())



# 4. Separate features and target


X = df.drop(
    columns=[
        "Email No.",
        "Prediction"
    ]
)

y = df["Prediction"]


# 5. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 6. Create models

naive_bayes_model = MultinomialNB()

logistic_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)


# 7. Train Naive Bayes

naive_bayes_model.fit(
    X_train,
    y_train
)

nb_predictions = naive_bayes_model.predict(
    X_test
)


# 8. Train Logistic Regression

logistic_model.fit(
    X_train,
    y_train
)

logistic_predictions = logistic_model.predict(
    X_test
)


# 9. Evaluation function

def evaluate_model(
    model_name,
    y_true,
    y_pred
):
    print(f"\n{'=' * 40}")
    print(model_name)
    print("=" * 40)

    print(
        "Accuracy:",
        accuracy_score(y_true, y_pred)
    )

    print(
        "Spam Precision:",
        precision_score(y_true, y_pred)
    )

    print(
        "Spam Recall:",
        recall_score(y_true, y_pred)
    )

    print(
        "Spam F1-score:",
        f1_score(y_true, y_pred)
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "Normal",
                "Spam"
            ]
        )
    )


# -----------------------------------------
# 10. Evaluate both models
# -----------------------------------------

evaluate_model(
    "Multinomial Naive Bayes",
    y_test,
    nb_predictions
)

evaluate_model(
    "Logistic Regression",
    y_test,
    logistic_predictions
)


# -----------------------------------------
# 11. Compare results
# -----------------------------------------

results = pd.DataFrame({
    "Model": [
        "Naive Bayes",
        "Logistic Regression"
    ],

    "Accuracy": [
        accuracy_score(
            y_test,
            nb_predictions
        ),
        accuracy_score(
            y_test,
            logistic_predictions
        )
    ],

    "Precision": [
        precision_score(
            y_test,
            nb_predictions
        ),
        precision_score(
            y_test,
            logistic_predictions
        )
    ],

    "Recall": [
        recall_score(
            y_test,
            nb_predictions
        ),
        recall_score(
            y_test,
            logistic_predictions
        )
    ],

    "F1 Score": [
        f1_score(
            y_test,
            nb_predictions
        ),
        f1_score(
            y_test,
            logistic_predictions
        )
    ]
})

print("\nModel Comparison:")
print(results)


# -----------------------------------------
# 12. Select best model using F1-score
# -----------------------------------------

nb_f1 = f1_score(
    y_test,
    nb_predictions
)

logistic_f1 = f1_score(
    y_test,
    logistic_predictions
)

if logistic_f1 > nb_f1:
    best_model = logistic_model
    best_predictions = logistic_predictions
    best_model_name = "Logistic Regression"
else:
    best_model = naive_bayes_model
    best_predictions = nb_predictions
    best_model_name = "Naive Bayes"

print(
    "\nBest model:",
    best_model_name
)


# -----------------------------------------
# 13. Confusion matrix of best model
# -----------------------------------------

matrix = confusion_matrix(
    y_test,
    best_predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=[
        "Normal",
        "Spam"
    ]
)

display.plot()
plt.title(
    f"Confusion Matrix - {best_model_name}"
)
plt.show()


# -----------------------------------------
# 14. Important spam words
# Only available for Logistic Regression
# -----------------------------------------

if best_model_name == "Logistic Regression":

    word_importance = pd.DataFrame({
        "Word": X.columns,
        "Score": logistic_model.coef_[0]
    })

    spam_words = word_importance.sort_values(
        by="Score",
        ascending=False
    ).head(20)

    print("\nTop Spam Words:")
    print(spam_words)


# -----------------------------------------
# 15. Save best model and feature columns
# -----------------------------------------

joblib.dump(
    best_model,
    "spam_email_model.pkl"
)

joblib.dump(
    X.columns.tolist(),
    "spam_feature_columns.pkl"
)

print("\nModel saved successfully.")