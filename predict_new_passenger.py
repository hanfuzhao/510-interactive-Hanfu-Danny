import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Simple prediction function for new passengers
def predict_survival(pclass, sex, age, sibsp, parch, fare, embarked, has_cabin=0, title=None):
    """
    Predict survival for a new passenger
    
    Parameters:
    -----------
    pclass : int (1, 2, or 3)
        Passenger class (1 = 1st, 2 = 2nd, 3 = 3rd)
    sex : str ('male' or 'female')
        Gender
    age : float
        Age in years
    sibsp : int
        Number of siblings/spouses aboard
    parch : int
        Number of parents/children aboard
    fare : float
        Ticket fare
    embarked : str ('C', 'Q', or 'S')
        Port of embarkation
    has_cabin : int (0 or 1)
        Whether passenger has a cabin (1) or not (0)
    title : str (optional)
        Passenger title (Mr, Mrs, Miss, Master, Rare)
    
    Returns:
    --------
    prediction : int (0 or 1)
        0 = Not Survived, 1 = Survived
    probability : float
        Probability of survival
    """
    
    # Calculate family size
    family_size = sibsp + parch + 1
    
    # Determine title if not provided
    if title is None:
        if sex == 'male':
            if age < 16:
                title = 'Master'
            else:
                title = 'Mr'
        else:
            if age < 18:
                title = 'Miss'
            else:
                title = 'Mrs'
    
    # Create feature dictionary
    features = {
        'Pclass': pclass,
        'Age': age,
        'SibSp': sibsp,
        'Parch': parch,
        'Fare': fare,
        'HasCabin': has_cabin,
        'FamilySize': family_size,
        'Sex_female': 1 if sex == 'female' else 0,
        'Sex_male': 1 if sex == 'male' else 0,
        'Embarked_C': 1 if embarked == 'C' else 0,
        'Embarked_Q': 1 if embarked == 'Q' else 0,
        'Embarked_S': 1 if embarked == 'S' else 0,
        'Title_Master': 1 if title == 'Master' else 0,
        'Title_Miss': 1 if title == 'Miss' else 0,
        'Title_Mr': 1 if title == 'Mr' else 0,
        'Title_Mrs': 1 if title == 'Mrs' else 0,
        'Title_Rare': 1 if title == 'Rare' else 0
    }
    
    return features


# Load training data and train a simple model
print("=" * 60)
print("TITANIC SURVIVAL PREDICTION - NEW PASSENGER")
print("=" * 60)

# Quick training (using simplified approach)
df = pd.read_csv('/Users/leo/Downloads/Titanic-Dataset 1.csv')

# Feature engineering
data = df.copy()
data['FamilyName'] = data['Name'].apply(lambda x: x.split(',')[0])
data['FamilySize'] = data['SibSp'] + data['Parch'] + 1
data['Title'] = data['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())

title_mapping = {
    'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
    'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
    'Mlle': 'Miss', 'Mme': 'Mrs', 'Don': 'Rare', 'Dona': 'Rare',
    'Lady': 'Rare', 'the Countess': 'Rare', 'Jonkheer': 'Rare',
    'Sir': 'Rare', 'Capt': 'Rare', 'Ms': 'Miss'
}
data['Title'] = data['Title'].map(title_mapping)
data['HasCabin'] = data['Cabin'].notna().astype(int)

# Fill missing values
data['Age'] = data.groupby(['Title', 'Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))
data['Age'].fillna(data['Age'].median(), inplace=True)
data['Fare'].fillna(data['Fare'].median(), inplace=True)
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

# Prepare features
feature_columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
                   'Embarked', 'HasCabin', 'FamilySize', 'Title']
X = data[feature_columns].copy()
y = data['Survived']
X_encoded = pd.get_dummies(X, columns=['Sex', 'Embarked', 'Title'], drop_first=False)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
model.fit(X_encoded, y)

print("\n✓ Model trained successfully!\n")


# Example predictions
print("=" * 60)
print("EXAMPLE PREDICTIONS")
print("=" * 60)

examples = [
    {
        'name': 'Jack (3rd class male, age 20)',
        'pclass': 3,
        'sex': 'male',
        'age': 20,
        'sibsp': 0,
        'parch': 0,
        'fare': 7.25,
        'embarked': 'S',
        'has_cabin': 0
    },
    {
        'name': 'Rose (1st class female, age 17)',
        'pclass': 1,
        'sex': 'female',
        'age': 17,
        'sibsp': 0,
        'parch': 1,
        'fare': 100.0,
        'embarked': 'S',
        'has_cabin': 1
    },
    {
        'name': 'Middle class family man (2nd class, age 35)',
        'pclass': 2,
        'sex': 'male',
        'age': 35,
        'sibsp': 1,
        'parch': 2,
        'fare': 26.0,
        'embarked': 'S',
        'has_cabin': 0
    },
    {
        'name': 'Wealthy elderly woman (1st class, age 60)',
        'pclass': 1,
        'sex': 'female',
        'age': 60,
        'sibsp': 0,
        'parch': 0,
        'fare': 80.0,
        'embarked': 'C',
        'has_cabin': 1
    }
]

for example in examples:
    name = example.pop('name')
    features = predict_survival(**example)
    
    # Create DataFrame with correct column order
    feature_df = pd.DataFrame([features], columns=X_encoded.columns)
    
    # Make prediction
    prediction = model.predict(feature_df)[0]
    probability = model.predict_proba(feature_df)[0]
    
    print(f"\n{name}")
    print(f"  Class: {example['pclass']}, Sex: {example['sex']}, Age: {example['age']}")
    print(f"  Family: {example['sibsp']} siblings/spouses, {example['parch']} parents/children")
    print(f"  Fare: ${example['fare']:.2f}, Embarked: {example['embarked']}, Cabin: {'Yes' if example['has_cabin'] else 'No'}")
    print(f"  → Prediction: {'SURVIVED ✓' if prediction == 1 else 'NOT SURVIVED ✗'}")
    print(f"  → Survival Probability: {probability[1]:.1%}")


# Interactive prediction
print("\n" + "=" * 60)
print("MAKE YOUR OWN PREDICTION")
print("=" * 60)
print("\nYou can modify the code to predict for any passenger!")
print("\nExample usage:")
print("""
# Predict for a new passenger
features = predict_survival(
    pclass=2,           # 1, 2, or 3
    sex='female',       # 'male' or 'female'
    age=25,            # age in years
    sibsp=1,           # siblings/spouses aboard
    parch=0,           # parents/children aboard
    fare=30.0,         # ticket fare
    embarked='S',      # 'C', 'Q', or 'S'
    has_cabin=0        # 0 or 1
)
feature_df = pd.DataFrame([features], columns=X_encoded.columns)
prediction = model.predict(feature_df)[0]
probability = model.predict_proba(feature_df)[0][1]
print(f"Survived: {prediction}, Probability: {probability:.1%}")
""")

print("\n" + "=" * 60)

