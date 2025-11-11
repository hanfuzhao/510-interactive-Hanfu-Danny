# Titanic Survival Prediction Model

This project builds a machine learning model to predict passenger survival on the Titanic using various passenger features.

## Features Used

The model uses the following features from the Titanic dataset:

1. **Pclass** - Passenger class (1st, 2nd, or 3rd class)
2. **Name** - Passenger name (used to extract family names and titles)
3. **Sex** - Gender of the passenger
4. **Age** - Age of the passenger
5. **SibSp** - Number of siblings/spouses aboard
6. **Parch** - Number of parents/children aboard
7. **Fare** - Ticket fare
8. **Cabin** - Cabin number (converted to binary: has cabin or not)
9. **Embarked** - Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)

## Feature Engineering

The following engineered features were created:

- **FamilyName**: Extracted from the Name column
- **FamilySize**: SibSp + Parch + 1 (total family members)
- **Title**: Extracted titles (Mr, Mrs, Miss, Master, Rare) from passenger names
- **HasCabin**: Binary indicator of whether the passenger had a cabin
- **AgeGroup**: Categorized ages into groups (Child, Teen, Adult, Middle, Senior)
- **FareGroup**: Fare grouped into quartiles (Low, Medium, High, VeryHigh)

## Missing Data Handling

- **Age**: Filled using median age by Title and Pclass
- **Fare**: Filled with median fare
- **Embarked**: Filled with mode (most common port)
- **Cabin**: Converted to binary feature (has cabin or not)

## Models Trained

Two machine learning models were trained and compared:

1. **Logistic Regression**: Accuracy = 84.36%
2. **Random Forest Classifier**: Accuracy = 78.77%

## Model Performance

**Best Model: Logistic Regression (84.36% accuracy)**

Random Forest Classification Report:
- Not Survived: Precision=0.82, Recall=0.84, F1=0.83
- Survived: Precision=0.73, Recall=0.71, F1=0.72

## Feature Importance (Random Forest)

Top 10 most important features:
1. Fare (17.57%)
2. Age (15.87%)
3. Sex_male (12.28%)
4. Sex_female (9.09%)
5. Title_Mr (8.81%)
6. Pclass (7.53%)
7. HasCabin (5.33%)
8. FamilySize (5.00%)
9. SibSp (3.69%)
10. Title_Miss (3.60%)

## Key Insights

- **Fare** and **Age** are the most important predictors
- **Sex** plays a significant role (women had higher survival rates)
- **Passenger class** matters - higher class passengers had better survival rates
- **Having a cabin** (HasCabin) is a positive indicator of survival
- **Family size** and relationships aboard also influence survival

## Files

- `titanic_prediction.py` - Main prediction script
- `model_evaluation.png` - Visualization of model performance
- `requirements.txt` - Required Python packages

## How to Run

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Run the prediction model:
```bash
python titanic_prediction.py
```

## Results

The model achieves:
- **Overall survival rate in dataset**: 38.38%
- **Test accuracy**: 78.77% (Random Forest) or 84.36% (Logistic Regression)
- Successfully predicts passenger survival with reasonable accuracy

## Visualizations

The script generates a visualization (`model_evaluation.png`) containing:
1. Feature importance chart
2. Confusion matrix
3. Survival rate by passenger class
4. Survival rate by sex

