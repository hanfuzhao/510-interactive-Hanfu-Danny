import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
df = pd.read_csv('/Users/leo/Downloads/Titanic-Dataset 1.csv')

print("=" * 60)
print("TITANIC SURVIVAL PREDICTION MODEL")
print("=" * 60)
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())

print(f"\n\nColumn info:")
print(df.info())

print(f"\n\nMissing values:")
print(df.isnull().sum())

print(f"\n\nBasic statistics:")
print(df.describe())

# Create a copy for processing
data = df.copy()

# ============================================
# FEATURE ENGINEERING
# ============================================

print("\n" + "=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

# 1. Extract family name from Name column
data['FamilyName'] = data['Name'].apply(lambda x: x.split(',')[0])
print(f"\nExtracted {data['FamilyName'].nunique()} unique family names")

# 2. Create family size feature
data['FamilySize'] = data['SibSp'] + data['Parch'] + 1
print(f"Created FamilySize feature (SibSp + Parch + 1)")

# 3. Extract title from name
data['Title'] = data['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
print(f"\nExtracted titles: {data['Title'].value_counts()}")

# Group rare titles
title_mapping = {
    'Mr': 'Mr',
    'Miss': 'Miss',
    'Mrs': 'Mrs',
    'Master': 'Master',
    'Dr': 'Rare',
    'Rev': 'Rare',
    'Col': 'Rare',
    'Major': 'Rare',
    'Mlle': 'Miss',
    'Mme': 'Mrs',
    'Don': 'Rare',
    'Dona': 'Rare',
    'Lady': 'Rare',
    'the Countess': 'Rare',
    'Jonkheer': 'Rare',
    'Sir': 'Rare',
    'Capt': 'Rare',
    'Ms': 'Miss'
}
data['Title'] = data['Title'].map(title_mapping)

# 4. Handle Cabin - create binary feature (has cabin or not)
data['HasCabin'] = data['Cabin'].notna().astype(int)
print(f"\nCreated HasCabin feature: {data['HasCabin'].value_counts()}")

# 5. Handle missing values in Age - fill with median by title and class
print(f"\nHandling missing Age values...")
for title in data['Title'].unique():
    for pclass in data['Pclass'].unique():
        mask = (data['Title'] == title) & (data['Pclass'] == pclass) & (data['Age'].isna())
        median_age = data[(data['Title'] == title) & (data['Pclass'] == pclass)]['Age'].median()
        if pd.notna(median_age):
            data.loc[mask, 'Age'] = median_age

# Fill remaining missing ages with overall median
data['Age'].fillna(data['Age'].median(), inplace=True)

# 6. Handle missing Fare values
data['Fare'].fillna(data['Fare'].median(), inplace=True)

# 7. Handle missing Embarked values
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

# 8. Create age groups
data['AgeGroup'] = pd.cut(data['Age'], bins=[0, 12, 18, 35, 60, 100], 
                          labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])

# 9. Create fare groups
data['FareGroup'] = pd.qcut(data['Fare'], q=4, labels=['Low', 'Medium', 'High', 'VeryHigh'], duplicates='drop')

print(f"\nMissing values after preprocessing:")
print(data[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'HasCabin']].isnull().sum())

# ============================================
# PREPARE FEATURES FOR MODELING
# ============================================

print("\n" + "=" * 60)
print("PREPARING FEATURES FOR MODELING")
print("=" * 60)

# Select features
feature_columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
                   'Embarked', 'HasCabin', 'FamilySize', 'Title']

# Create feature matrix
X = data[feature_columns].copy()
y = data['Survived']

# Encode categorical variables
X_encoded = pd.get_dummies(X, columns=['Sex', 'Embarked', 'Title'], drop_first=False)

print(f"\nFeatures used: {list(X_encoded.columns)}")
print(f"Feature matrix shape: {X_encoded.shape}")
print(f"Target distribution:\n{y.value_counts()}")
print(f"Survival rate: {y.mean():.2%}")

# ============================================
# SPLIT DATA
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# ============================================
# TRAIN MODELS
# ============================================

print("\n" + "=" * 60)
print("TRAINING MODELS")
print("=" * 60)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model 1: Logistic Regression
print("\n1. Logistic Regression")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_accuracy = accuracy_score(y_test, lr_pred)
print(f"   Accuracy: {lr_accuracy:.4f}")

# Model 2: Random Forest
print("\n2. Random Forest Classifier")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"   Accuracy: {rf_accuracy:.4f}")

# ============================================
# MODEL EVALUATION
# ============================================

print("\n" + "=" * 60)
print("MODEL EVALUATION - RANDOM FOREST (Best Model)")
print("=" * 60)

print("\nClassification Report:")
print(classification_report(y_test, rf_pred, target_names=['Not Survived', 'Survived']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, rf_pred)
print(cm)

# ============================================
# FEATURE IMPORTANCE
# ============================================

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)

feature_importance = pd.DataFrame({
    'Feature': X_encoded.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# ============================================
# VISUALIZATION
# ============================================

print("\n" + "=" * 60)
print("CREATING VISUALIZATIONS")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Feature Importance
axes[0, 0].barh(feature_importance.head(10)['Feature'], feature_importance.head(10)['Importance'])
axes[0, 0].set_xlabel('Importance')
axes[0, 0].set_title('Top 10 Feature Importance (Random Forest)')
axes[0, 0].invert_yaxis()

# 2. Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1])
axes[0, 1].set_title('Confusion Matrix')
axes[0, 1].set_ylabel('Actual')
axes[0, 1].set_xlabel('Predicted')
axes[0, 1].set_xticklabels(['Not Survived', 'Survived'])
axes[0, 1].set_yticklabels(['Not Survived', 'Survived'])

# 3. Survival by Class
survival_by_class = df.groupby('Pclass')['Survived'].mean()
axes[1, 0].bar(survival_by_class.index, survival_by_class.values, color=['gold', 'silver', 'brown'])
axes[1, 0].set_xlabel('Passenger Class')
axes[1, 0].set_ylabel('Survival Rate')
axes[1, 0].set_title('Survival Rate by Passenger Class')
axes[1, 0].set_xticks([1, 2, 3])
axes[1, 0].set_xticklabels(['1st Class', '2nd Class', '3rd Class'])

# 4. Survival by Sex
survival_by_sex = df.groupby('Sex')['Survived'].mean()
axes[1, 1].bar(survival_by_sex.index, survival_by_sex.values, color=['lightblue', 'pink'])
axes[1, 1].set_xlabel('Sex')
axes[1, 1].set_ylabel('Survival Rate')
axes[1, 1].set_title('Survival Rate by Sex')

plt.tight_layout()
plt.savefig('/Users/leo/Desktop/510 interactive/model_evaluation.png', dpi=300, bbox_inches='tight')
print("\nSaved visualization to: model_evaluation.png")

# ============================================
# EXAMPLE PREDICTIONS
# ============================================

print("\n" + "=" * 60)
print("EXAMPLE PREDICTIONS")
print("=" * 60)

# Show some example predictions
example_indices = np.random.choice(X_test.index, 5, replace=False)
for idx in example_indices:
    actual = y_test.loc[idx]
    pred_prob = rf_model.predict_proba(X_test.loc[[idx]])[0]
    pred = rf_pred[y_test.index.get_loc(idx)]
    
    print(f"\nPassenger ID: {df.loc[idx, 'PassengerId']}")
    print(f"  Name: {df.loc[idx, 'Name']}")
    print(f"  Class: {df.loc[idx, 'Pclass']}, Sex: {df.loc[idx, 'Sex']}, Age: {df.loc[idx, 'Age']:.0f}")
    print(f"  Actual: {'Survived' if actual == 1 else 'Not Survived'}")
    print(f"  Predicted: {'Survived' if pred == 1 else 'Not Survived'}")
    print(f"  Probability: Not Survived={pred_prob[0]:.2%}, Survived={pred_prob[1]:.2%}")
    print(f"  {'✓ CORRECT' if actual == pred else '✗ INCORRECT'}")

print("\n" + "=" * 60)
print("MODEL SUMMARY")
print("=" * 60)
print(f"Best Model: Random Forest Classifier")
print(f"Test Accuracy: {rf_accuracy:.4f}")
print(f"Total Passengers: {len(df)}")
print(f"Overall Survival Rate: {df['Survived'].mean():.2%}")
print("=" * 60)

