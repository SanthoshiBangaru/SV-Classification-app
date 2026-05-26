# =========================================================
# SUPPORT VECTOR MACHINE (SVM) CLASSIFICATION
# ON IRIS DATASET
# INTERMEDIATE LEVEL STREAMLIT PROJECT
# =========================================================

# =========================================================
# STEP 1 - IMPORT LIBRARIES
# =========================================================

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =========================================================
# STREAMLIT PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SVM Classification Dashboard",
    page_icon="🌺",
    layout="wide"
)

# =========================================================
# LOAD CUSTOM CSS
# =========================================================

def load_css(css_file):
    with open(css_file) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# =========================================================
# APPLICATION TITLE
# =========================================================

st.title("🌺 Support Vector Machine Classification on Iris Dataset")

st.markdown("""
This application demonstrates multiclass flower classification
using Support Vector Machine (SVM).

### Workflow Included
- Dataset Loading
- Data Cleaning
- Preprocessing
- Exploratory Data Analysis
- Feature Scaling
- SVM Model Training
- Prediction
- Model Evaluation
""")

# =========================================================
# STEP 2 - LOAD DATASET
# =========================================================

st.header("📂 Step 1 : Load Dataset")

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["target"] = iris.target

# Rename columns
df.columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "target"
]

# Species labels
species_map = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
}

df["species_name"] = df["target"].map(species_map)

# =========================================================
# DATASET PREVIEW
# =========================================================

st.subheader("Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True
)

# =========================================================
# DATASET METRICS
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Classes", df["target"].nunique())

# =========================================================
# STEP 3 - DATA CLEANING
# =========================================================

st.header("🧹 Step 2 : Data Cleaning")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum())

with col2:

    st.subheader("Duplicate Records")

    duplicates = df.duplicated().sum()

    st.write(f"Duplicate Rows : {duplicates}")

# Remove duplicates
df.drop_duplicates(inplace=True)

st.success("✅ Data Cleaning Completed Successfully")

# =========================================================
# STEP 4 - DATA PREPROCESSING
# =========================================================

st.header("⚙️ Step 3 : Data Preprocessing")

st.markdown("""
### Feature Selection

#### Independent Variables (X)
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

#### Target Variable (Y)
- Iris Flower Species
""")

X = df.drop(
    ["target", "species_name"],
    axis=1
)

y = df["target"]

# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

st.success("Feature Scaling Applied Successfully")

# =========================================================
# STEP 5 - EXPLORATORY DATA ANALYSIS
# =========================================================

st.header("📊 Step 4 : Exploratory Data Analysis")

# =========================================================
# STATISTICAL SUMMARY
# =========================================================

st.subheader("Statistical Summary")

st.dataframe(
    df.describe(),
    use_container_width=True
)

# =========================================================
# CLASS DISTRIBUTION
# =========================================================

col1, col2 = st.columns(2)

with col1:

    st.subheader("Species Distribution")

    fig1, ax1 = plt.subplots(figsize=(7, 4))

    sns.countplot(
        x="species_name",
        data=df,
        palette="viridis",
        ax=ax1
    )

    ax1.set_xlabel("Species")
    ax1.set_ylabel("Count")

    st.pyplot(fig1)

with col2:

    st.subheader("Correlation Heatmap")

    fig2, ax2 = plt.subplots(figsize=(7, 4))

    sns.heatmap(
        df.drop("species_name", axis=1).corr(),
        annot=True,
        cmap="coolwarm",
        linewidths=0.5,
        ax=ax2
    )

    st.pyplot(fig2)

# =========================================================
# PAIRPLOT VISUALIZATION
# =========================================================

st.subheader("Pairplot Visualization")

pairplot_fig = sns.pairplot(
    df,
    hue="species_name",
    palette="Set2"
)

st.pyplot(pairplot_fig)

# =========================================================
# STEP 6 - SAVE PROCESSED DATASET
# =========================================================

st.header("💾 Step 5 : Save Processed Dataset")

df.to_csv(
    "processed_iris.csv",
    index=False
)

st.success("Processed dataset saved successfully as 'processed_iris.csv'")

# =========================================================
# STEP 7 - TRAIN TEST SPLIT
# =========================================================

st.header("✂️ Step 6 : Train Test Split")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Training Samples",
        X_train.shape[0]
    )

with col2:
    st.metric(
        "Testing Samples",
        X_test.shape[0]
    )

# =========================================================
# STEP 8 - MODEL TRAINING
# =========================================================

st.header("🤖 Step 7 : Model Training")

model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)

model.fit(
    X_train,
    y_train
)

st.success("SVM Classification Model Trained Successfully")

# =========================================================
# MODEL HYPERPARAMETERS
# =========================================================

st.subheader("Model Hyperparameters")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Kernel", "RBF")

with col2:
    st.metric("C Value", "1.0")

with col3:
    st.metric("Gamma", "Scale")

# =========================================================
# STEP 9 - MODEL PREDICTIONS
# =========================================================

st.header("📌 Step 8 : Predictions")

y_pred = model.predict(X_test)

prediction_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

prediction_df["Actual"] = prediction_df["Actual"].map(species_map)

prediction_df["Predicted"] = prediction_df["Predicted"].map(species_map)

st.dataframe(
    prediction_df.head(10),
    use_container_width=True
)

# =========================================================
# STEP 10 - MODEL EVALUATION
# =========================================================

st.header("📉 Step 9 : Model Evaluation")

accuracy = accuracy_score(
    y_test,
    y_pred
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Accuracy Score",
        f"{accuracy:.2f}"
    )

with col2:
    st.metric(
        "Error Rate",
        f"{1 - accuracy:.2f}"
    )

# =========================================================
# CONFUSION MATRIX
# =========================================================

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred
)

fig3, ax3 = plt.subplots(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=species_map.values(),
    yticklabels=species_map.values(),
    ax=ax3
)

ax3.set_xlabel("Predicted Label")
ax3.set_ylabel("Actual Label")

st.pyplot(fig3)

# =========================================================
# CLASSIFICATION REPORT
# =========================================================

st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    target_names=species_map.values(),
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(
    report_df,
    use_container_width=True
)

# =========================================================
# STEP 11 - USER PREDICTION
# =========================================================

st.header("🎯 Step 10 : Predict Flower Species")

col1, col2 = st.columns(2)

with col1:

    sepal_length = st.slider(
        "Sepal Length",
        4.0,
        8.0,
        5.5
    )

    sepal_width = st.slider(
        "Sepal Width",
        2.0,
        5.0,
        3.2
    )

with col2:

    petal_length = st.slider(
        "Petal Length",
        1.0,
        7.0,
        4.0
    )

    petal_width = st.slider(
        "Petal Width",
        0.1,
        3.0,
        1.2
    )

# =========================================================
# PREPARE USER INPUT
# =========================================================

user_input = np.array([
    [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]
])

# Scale input
scaled_input = scaler.transform(user_input)

# Predict class
prediction = model.predict(scaled_input)[0]

predicted_species = species_map[prediction]

# Prediction probability
decision_scores = model.decision_function(scaled_input)

# =========================================================
# DISPLAY PREDICTION
# =========================================================

st.markdown(
    f"""
    <div class="prediction-box">
        Predicted Flower Species : {predicted_species}
    </div>
    """,
    unsafe_allow_html=True
)

# =========================================================
# DECISION FUNCTION SCORES
# =========================================================

st.subheader("Decision Function Scores")

score_df = pd.DataFrame(
    decision_scores,
    columns=species_map.values()
)

st.dataframe(
    score_df,
    use_container_width=True
)

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "Machine Learning Classification Dashboard using Streamlit + Scikit-learn"
)