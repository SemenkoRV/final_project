#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 18:32:26 2025

@author: romansemenko
"""

import pandas as pd
import numpy as np

#cleaning function and ICD codes (International Classification of Diseases, 9th Revision)
from cleaning_function import judgment_calls
from cleaning_function import map_icd9_to_group

# corr and alternatives
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import chi2_contingency

# logistic regression 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


# Neural network
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam





## read the file 
df_original = pd.read_csv("/Users/romansemenko/Downloads/bmri781670-sup-0001-f1/diabetic_data_initial.csv")
df_id_mapping = pd.read_csv("/Users/romansemenko/Downloads/bmri781670-sup-0001-f1/id_mapping.csv")





## apply judgment call function 
df = judgment_calls(df_original)




## Plotting correlation function 

# Select numeric columns
num_df = df.select_dtypes(include=["number"])

# Drop unwanted columns
cols_to_drop = ["encounter_id", "patient_nbr"]
num_df = num_df.drop(columns=cols_to_drop, errors="ignore")

# Compute correlation matrix
corr = num_df.corr()

# Plot heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", linewidths=0.5, vmin=-1, vmax=1)
plt.title("Correlation Heatmap (without encounter_id and patient_nbr)")
plt.show()




## Mutual Information: Numeric Variables vs Categorical Response

# preparing 
y = df["readmitted"].astype(str)
X_num = df.select_dtypes(include="number")

# remove response and id columns
cols_to_drop = ["encounter_id", "patient_nbr", "readmitted"]
X_num = X_num.drop(columns=cols_to_drop, errors="ignore")

# Compute MI
mi = mutual_info_classif(X_num, y, discrete_features=False, random_state=42)

# Put results into a dataframe
mi_df = pd.DataFrame({"variable": X_num.columns, "MI": mi})
mi_df = mi_df.sort_values("MI", ascending=False)

# Plot MI scores
plt.figure(figsize=(10, 6))
plt.barh(mi_df["variable"], mi_df["MI"], color="skyblue")
plt.gca().invert_yaxis()
plt.title("Mutual Information: Numeric Variables vs Categorical Response")
plt.xlabel("MI Score")
plt.show()




## Cramér's V: Association of Categorical Predictors vs Categorical Response

y = df["readmitted"].astype(str)

# Select categorical predictors (exclude the response itself)
cat_cols = df.select_dtypes(include=["object", "category"]).columns
cat_cols = [c for c in cat_cols if c != "readmitted"]

# Function to compute Cramér's V
def cramers_v(x, y):
    confusion_matrix = pd.crosstab(x, y)
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    r, k = confusion_matrix.shape
    return np.sqrt(chi2 / (n * (min(r-1, k-1))))

# Compute Cramér's V for each categorical predictor
cramers_scores = {}
for col in cat_cols:
    cramers_scores[col] = cramers_v(df[col], y)

# Convert to DataFrame for plotting
cramers_df = pd.DataFrame.from_dict(cramers_scores, orient='index', columns=['CramersV'])
cramers_df = cramers_df.sort_values('CramersV', ascending=False)

# Plot
plt.figure(figsize=(10, 6))
plt.barh(cramers_df.index, cramers_df['CramersV'], color='lightgreen')
plt.gca().invert_yaxis()
plt.xlabel("Cramér's V")
plt.title("Association of Categorical Predictors vs Categorical Response")
plt.show()




## Logistic regression

# Drop ID columns
df_for_logistic = df.drop(columns=["encounter_id", "patient_nbr"], errors="ignore")

# Split predictors and response
X = df_for_logistic.drop(columns=["readmitted"])
y = df_for_logistic["readmitted"]
y_numeric = y.astype(int)

# Identify categorical + numeric columns
cat_cols = X.select_dtypes(include=["object", "category"]).columns
num_cols = X.select_dtypes(include=["number"]).columns

# Preprocessing: One-hot encode categoricals
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ]
)

# Build logistic regression model pipeline
model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

# Train/test split **with stratify**
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=1, stratify=y
)

# Fit the model
model.fit(X_train, y_train)

# Predict
probs = model.predict_proba(X_test)[:, 1]
pred = (probs > 0.5).astype(int)

print("=== Scikit-learn Logistic Regression Report ===")
print(classification_report(y_test, pred))




# Neural Network
# Fit + transform X
X_transformed = preprocess.fit_transform(X)

# Convert sparse matrix to dense for Keras
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

# Encode y 
class_names_sorted = sorted(y.unique())  # all strings now
class_to_int = {c: i for i, c in enumerate(class_names_sorted)}

y_int = y.map(class_to_int)  # map each class to int
y_onehot = to_categorical(y_int)  # one-hot encode for NN

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_transformed, y_onehot, test_size=0.4, random_state=1, stratify=y_int
)


# Neural Network Model

model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(y_onehot.shape[1], activation='softmax')  # 3-class output
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


# Train the model

history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)


# Predict and Evaluate

pred_probs = model.predict(X_test)
pred_classes = np.argmax(pred_probs, axis=1)
true_classes = np.argmax(y_test, axis=1)

print("\nClassification Report:")
print(classification_report(
    true_classes.astype(str),
    pred_classes.astype(str),
    target_names=[str(c) for c in class_names_sorted]
))




## Logistic & NN

# Remove ID columns that should not be used as predictors
df_clean = df.drop(columns=["encounter_id", "patient_nbr"], errors="ignore")

# Split predictors and binary response
X = df_clean.drop(columns=["readmitted"])
y = df_clean["readmitted"].astype(int)   # ensure 0 and 1

#Preprocessing
# Identify categorical and numeric columns
cat_cols = X.select_dtypes(include=["object", "category"]).columns
num_cols = X.select_dtypes(include="number").columns

# One-hot encode categorical variables
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ]
)

# Train/Test split 
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=1, stratify=y
)

## Logistic 

logistic_model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

# Fit model
logistic_model.fit(X_train_raw, y_train)

# Predictions
logistic_pred_probs = logistic_model.predict_proba(X_test_raw)[:, 1]
logistic_pred = (logistic_pred_probs > 0.5).astype(int)

print("=== Logistic Regression Report ===")
print(classification_report(y_test, logistic_pred))

# Neural Network
# Fit + transform training data
X_train = preprocess.fit_transform(X_train_raw)
X_test = preprocess.transform(X_test_raw)

# Convert sparse matrix to dense if needed
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()
    X_test = X_test.toarray()

# Build the NN (binary output)
nn_model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')   # <-- binary output
])

nn_model.compile(
    optimizer=Adam(),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Class imbalance 
# Compute weights automatically
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(enumerate(class_weights))
print(class_weights)

# Train NN
history = nn_model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.2,
    class_weight=class_weights,
    verbose=1
)

# Predict and evaluate
nn_pred_probs = nn_model.predict(X_test)
nn_pred = (nn_pred_probs > 0.5).astype(int)

print("\n=== Neural Network Report ===")
print(classification_report(y_test, nn_pred))





# Feature engeneering: 

# Function to map a single ICD-9 code to a group
diag_cols = ['diag_1', 'diag_2', 'diag_3']

for col in diag_cols:
    df[f'{col}_group'] = df[col].apply(map_icd9_to_group)




## Logistic & NN on classes 

# Prepare predictors & response
df_clean = df.drop(columns=["encounter_id", "patient_nbr", "diag_1", "diag_2", "diag_3"], errors="ignore")
X = df_clean.drop(columns=['readmitted'])
y = df_clean['readmitted'].astype(int)

# Identify categorical and numeric
cat_cols = X.select_dtypes(include=["object", "category"]).columns
num_cols = X.select_dtypes(include=["number"]).columns

# Preprocessing
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ]
)

# Train/Test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=1, stratify=y
)

#Logistic Regression
logistic_model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
logistic_model.fit(X_train_raw, y_train)
logistic_pred_probs = logistic_model.predict_proba(X_test_raw)[:, 1]
logistic_pred = (logistic_pred_probs > 0.5).astype(int)

print("=== Logistic Regression Report ===")
print(classification_report(y_test, logistic_pred))

#Neural Network
X_train = preprocess.fit_transform(X_train_raw)
X_test = preprocess.transform(X_test_raw)
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()
    X_test = X_test.toarray()

nn_model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])
nn_model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Class weights
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights = dict(enumerate(class_weights))
print("Class weights:", class_weights)

# Train NN
history = nn_model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.2,
    class_weight=class_weights,
    verbose=1
)

# Predict and evaluate
nn_pred_probs = nn_model.predict(X_test)
nn_pred = (nn_pred_probs > 0.5).astype(int)

print("\n=== Neural Network Report ===")
print(classification_report(y_test, nn_pred))





## Now regression only on specfifc columns of iterest:
# 1️⃣ Select features
df_clean = df.drop(columns=["encounter_id", "patient_nbr", "diag_1", "diag_2", "diag_3"], errors="ignore")

# Categorical features to include
cat_cols = ['diag_1_group', 'diag_2_group', 'diag_3_group', 'diabetesMed', 'insulin', 'age', 'race', 'gender']

# Numeric features (exclude ID columns)
num_cols = df_clean.select_dtypes(include=["number"]).columns.tolist()
num_cols = [col for col in num_cols if col != 'readmitted']  # remove response

# Final predictors
feature_cols = cat_cols + num_cols
X = df_clean[feature_cols]
y = df_clean['readmitted'].astype(int)

# 2️⃣ Preprocessing
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ]
)

# Train/Test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=1, stratify=y
)

# 3️⃣ Logistic Regression
logistic_model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

# Fit model
logistic_model.fit(X_train_raw, y_train)

# Predict
logistic_pred_probs = logistic_model.predict_proba(X_test_raw)[:, 1]
logistic_pred = (logistic_pred_probs > 0.5).astype(int)

print("=== Logistic Regression Report ===")
print(classification_report(y_test, logistic_pred))




## Sifnificant variables 

# Get the trained logistic regression from the pipeline
logreg = logistic_model.named_steps['logreg']

# Get feature names after preprocessing (one-hot + numeric)
# For categorical, extract one-hot feature names
ohe = logistic_model.named_steps['preprocess'].named_transformers_['cat']
cat_feature_names = ohe.get_feature_names_out(cat_cols)
feature_names = np.concatenate([cat_feature_names, num_cols])

# Coefficients (for binary logistic regression, log-odds)
coefs = logreg.coef_[0]

# Combine into a DataFrame
coef_df = pd.DataFrame({
    'feature': feature_names,
    'coefficient': coefs,
    'abs_coef': np.abs(coefs)
}).sort_values(by='abs_coef', ascending=False)

print("=== Top Significant Variables ===")
print(coef_df.head(20))  # show top 20 most influential variables

# Optional: separate positive and negative effects
print("\nPositive impact on readmission (higher odds):")
print(coef_df[coef_df['coefficient']>0].head(10))

print("\nNegative impact on readmission (lower odds):")
print(coef_df[coef_df['coefficient']<0].head(10))