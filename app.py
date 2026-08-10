import re
import joblib
import pandas as pd
import streamlit as st




model = joblib.load(
    "spam_email_model.pkl"
)

feature_columns = joblib.load(
    "spam_feature_columns.pkl"
)


# -----------------------------------------
# 2. Convert raw email into word counts
# -----------------------------------------

def convert_email_to_features(
    email_text,
    columns
):
    words = re.findall(
        r"\b[a-zA-Z]+\b",
        email_text.lower()
    )

    word_counts = {}

    for word in words:
        word_counts[word] = (
            word_counts.get(word, 0) + 1
        )

    feature_values = {
        column: word_counts.get(column, 0)
        for column in columns
    }

    return pd.DataFrame(
        [feature_values],
        columns=columns
    )


# -----------------------------------------
# 3. Streamlit page
# -----------------------------------------

st.title("Spam Email Detection")

st.write(
    "Enter an email message and the model "
    "will predict whether it is spam or normal."
)

email_text = st.text_area(
    "Enter email text",
    height=200
)


# -----------------------------------------
# 4. Prediction button
# -----------------------------------------

if st.button("Predict"):

    if not email_text.strip():
        st.warning(
            "Please enter an email message."
        )

    else:
        email_features = convert_email_to_features(
            email_text,
            feature_columns
        )

        prediction = model.predict(
            email_features
        )[0]

        if prediction == 1:
            st.error("This email is Spam.")
        else:
            st.success("This email is Normal.")