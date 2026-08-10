# 📧 Email Spam Detection Using Machine Learning

A Machine Learning project that classifies emails as **Spam** or **Normal (Ham)** using word-frequency features and supervised learning algorithms.

The project compares **Multinomial Naive Bayes** and **Logistic Regression**, selects the better-performing model based on evaluation metrics, and provides an interactive **Streamlit web application** for testing new email messages.

---

## 🎯 Project Objective

Spam emails are unwanted messages that may contain advertisements, scams, phishing attempts, malicious links, or misleading offers.

The objective of this project is to build a machine learning system that can automatically classify an email as:

* **0 → Normal / Ham Email**
* **1 → Spam Email**

---

## 📊 Dataset

The dataset contains preprocessed email data where individual words are represented as numerical features.

Example:

| Email No. | free | money | meeting | offer | business | Prediction |
| --------- | ---: | ----: | ------: | ----: | -------: | ---------: |
| Email 1   |    3 |     2 |       0 |     2 |        0 |          1 |
| Email 2   |    0 |     0 |       2 |     0 |        3 |          0 |

### Dataset Columns

**`Email No.`**

Unique identifier for each email. It is removed before model training because it does not provide useful information for spam classification.

**Word columns**

Columns such as:

`free`, `money`, `meeting`, `business`, `offer`, `click`, `prize`, etc.

The numerical value represents the occurrence/frequency of that word in an email.

**`Prediction`**

The target variable:

```text
0 = Normal / Ham Email
1 = Spam Email
```

---

## 🧠 Machine Learning Models

Two classification algorithms are trained and compared:

### Multinomial Naive Bayes

Multinomial Naive Bayes is commonly used for text classification and works particularly well with word-count/frequency features.

### Logistic Regression

Logistic Regression is used as another classification model and provides a strong baseline for binary classification problems.

The models are compared using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

The final model is selected primarily using the **F1-score**, which balances precision and recall.

---

## 🔄 Project Workflow

```text
Email Dataset
      ↓
Data Exploration
      ↓
Remove Email Identifier
      ↓
Separate Features & Target
      ↓
Train-Test Split
      ↓
Train Naive Bayes
      ↓
Train Logistic Regression
      ↓
Evaluate Models
      ↓
Compare Performance
      ↓
Select Best Model
      ↓
Save Trained Model
      ↓
Streamlit Web Application
```

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* Joblib
* Streamlit
* Git
* GitHub

---

## 📁 Project Structure

```text
Email_Spam_Detection/
│
├── emails.csv
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── spam_email_model.pkl
└── spam_feature_columns.pkl
```

### `train_model.py`

Responsible for:

* Loading the dataset
* Data preprocessing
* Train-test splitting
* Training models
* Comparing model performance
* Selecting the best model
* Saving the trained model

### `app.py`

Contains the Streamlit web application used to enter a new email and classify it as **Spam** or **Normal**.

### `spam_email_model.pkl`

Stores the trained machine learning model.

### `spam_feature_columns.pkl`

Stores the exact feature-column order expected by the trained model.

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/JenilMangukiya08/Email_Spam_Detection.git
```

Move into the project:

```bash
cd Email_Spam_Detection
```

---

### 2. Create a Virtual Environment

Windows:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not available, install the main dependencies manually:

```bash
pip install pandas numpy matplotlib scikit-learn joblib streamlit
```

---

## 🚀 Train the Model

Run:

```bash
python train_model.py
```

The script will:

1. Load the email dataset
2. Split the data into training and testing sets
3. Train Multinomial Naive Bayes
4. Train Logistic Regression
5. Evaluate both models
6. Compare their F1-scores
7. Select the best model
8. Save the trained model

After training, the following files are generated:

```text
spam_email_model.pkl
spam_feature_columns.pkl
```

---

## 🌐 Run the Streamlit Application

Start the application using:

```bash
streamlit run app.py
```

Streamlit will open the application in your browser.

Enter an email message and click **Predict**.

The application will return either:

```text
✅ Normal Email
```

or

```text
🚨 Spam Email
```

---

## 📈 Model Evaluation

The project evaluates each model using multiple metrics.

### Accuracy

Percentage of all emails classified correctly.

### Precision

Of all emails predicted as spam, how many were actually spam?

High precision means fewer normal emails are incorrectly marked as spam.

### Recall

Of all actual spam emails, how many did the model successfully detect?

High recall means fewer spam emails are missed.

### F1-Score

Balances precision and recall.

Because both detecting spam and avoiding false spam alerts are important, the **F1-score is used as the main metric for model comparison**.

---

## 🔢 Confusion Matrix

The confusion matrix provides four important results:

|                   | Predicted Normal | Predicted Spam |
| ----------------- | ---------------: | -------------: |
| **Actual Normal** |    True Negative | False Positive |
| **Actual Spam**   |   False Negative |  True Positive |

This helps identify how many spam emails were correctly detected and how many normal emails were incorrectly classified.

---

## 🔍 Testing New Emails

Example spam message:

```text
Congratulations! You have won a free cash prize.
Click now to claim your reward.
```

Expected result:

```text
Spam Email
```

Example normal message:

```text
Hi, please send me the project report before tomorrow's meeting.
```

Expected result:

```text
Normal Email
```

---

## ⚠️ Important Note

The dataset already contains preprocessed **word-frequency features**.

Therefore, this project does not directly train on raw email text using TF-IDF. New email messages must first be converted into the same word-frequency feature representation expected by the trained model.

For a future version, the project can be rebuilt using:

```text
Raw Email
    ↓
Text Cleaning
    ↓
TF-IDF Vectorization
    ↓
Classification Model
```

This would make the preprocessing and model available as a single reusable machine-learning pipeline.

---

## 🔮 Future Improvements

Potential improvements include:

* TF-IDF vectorization
* NLP text preprocessing
* Hyperparameter tuning
* Cross-validation
* Additional classification algorithms
* ROC-AUC and Precision-Recall analysis
* Deep Learning-based spam classification
* PyTorch neural network implementation
* Transformer/BERT-based email classification
* Deployment to Streamlit Community Cloud
* REST API using FastAPI

---

## 📚 What I Learned

This project helped me practice:

* Data preprocessing
* Exploratory data analysis
* Text feature representation
* Train-test splitting
* Multinomial Naive Bayes
* Logistic Regression
* Imbalanced classification evaluation
* Precision, recall and F1-score
* Confusion matrices
* Model comparison
* Model serialization using Joblib
* Building a Streamlit application
* Git and GitHub workflow

---

## 👨‍💻 Author

**Jenil Mangukiya**

GitHub: `JenilMangukiya08`

---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐.

Feedback and suggestions for improving the project are welcome.
