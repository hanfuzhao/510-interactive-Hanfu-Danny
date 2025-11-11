# Titanic Survival Prediction - Project Summary

## 🎯 Project Overview

Successfully built a machine learning model to predict passenger survival on the Titanic using Random Forest and Logistic Regression algorithms.

## 📊 Model Performance

| Model | Accuracy |
|-------|----------|
| **Logistic Regression** | **84.36%** ⭐ |
| Random Forest | 78.77% |

The Logistic Regression model achieved the best performance with 84.36% accuracy on the test set.

## 🔍 Key Findings

### Most Important Features (by Random Forest):
1. **Fare** (17.57%) - Ticket price strongly correlates with survival
2. **Age** (15.87%) - Younger passengers had better survival rates
3. **Sex** (21.17% combined) - Women had significantly higher survival rates (~74% vs ~19% for men)
4. **Title_Mr** (8.81%) - Male passengers had lower survival rates
5. **Pclass** (7.53%) - Higher class passengers survived more often

### Survival Rates by Category:

#### By Passenger Class:
- 1st Class: **~63%** survival rate
- 2nd Class: **~47%** survival rate  
- 3rd Class: **~24%** survival rate

#### By Gender:
- Female: **~74%** survival rate
- Male: **~19%** survival rate

## 📁 Project Files

1. **titanic_prediction.py** - Main model training and evaluation script
2. **predict_new_passenger.py** - Script to predict survival for new passengers
3. **model_evaluation.png** - Visualizations of model performance
4. **requirements.txt** - Required Python packages
5. **README.md** - Detailed project documentation

## 🚀 How to Use

### Train the Model:
```bash
python titanic_prediction.py
```

### Make Predictions for New Passengers:
```bash
python predict_new_passenger.py
```

## 💡 Example Predictions

The model correctly predicts survival patterns:

| Passenger Profile | Prediction | Probability |
|-------------------|------------|-------------|
| Jack (3rd class male, age 20) | ❌ Not Survived | 7.5% |
| Rose (1st class female, age 17) | ✅ Survived | 99.5% |
| Middle class family man (2nd class, age 35) | ❌ Not Survived | 1.9% |
| Wealthy elderly woman (1st class, age 60) | ✅ Survived | 96.0% |

## 🔧 Feature Engineering

The model uses several engineered features:

- **FamilySize**: SibSp + Parch + 1 (total family members aboard)
- **FamilyName**: Extracted from passenger name to identify families
- **Title**: Extracted titles (Mr, Mrs, Miss, Master, Rare) for social status
- **HasCabin**: Binary indicator of cabin assignment
- **AgeGroup**: Categorized ages (Child, Teen, Adult, Middle, Senior)
- **FareGroup**: Fare categories (Low, Medium, High, VeryHigh)

## 📈 Model Statistics

- **Total Passengers**: 891
- **Overall Survival Rate**: 38.38%
- **Training Set**: 712 passengers (80%)
- **Test Set**: 179 passengers (20%)
- **Features Used**: 17 (after encoding)

## 🎓 Insights & Conclusions

1. **"Women and children first"** policy is evident in the data - women had 3.9x higher survival rate than men
2. **Socioeconomic status matters** - 1st class passengers were 2.6x more likely to survive than 3rd class
3. **Age plays a role** - Children (especially with title "Master") had better survival odds
4. **Fare is predictive** - Higher fares correlate with survival, likely due to better cabin locations
5. **Having a cabin** increases survival chances - cabin location closer to lifeboats

## 🔮 Model Limitations

- Dataset is relatively small (891 passengers)
- Missing data in Age (177 missing) and Cabin (687 missing) required imputation
- Historical data from 1912 - patterns may not generalize to modern scenarios
- Some features (like cabin location details) could improve predictions but weren't fully available

## ✅ Next Steps (Optional Improvements)

- Try ensemble methods (XGBoost, Gradient Boosting)
- Perform hyperparameter tuning
- Add interaction features (e.g., Sex × Class)
- Use cross-validation for more robust evaluation
- Deploy model as a web application

---

**Created**: November 11, 2025  
**Model Type**: Binary Classification (Survived: Yes/No)  
**Best Accuracy**: 84.36% (Logistic Regression)

