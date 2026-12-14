# Life Expectancy Classification

## Project Overview

This individual project focused on comparing three classification algorithms to predict whether a country's life expectancy falls above or below a defined threshold. The objective was to evaluate Logistic Regression, Naive Bayes, and Decision Tree models, examine how different hyperparameters affect performance, and recommend a final model based on classification results.

**Course:** Data Mining and Predictive Analytics. 

## Tools and Skills

**Platform:** Google Colab, Python, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn

**Skills:**
- Exploratory data analysis
- Data preprocessing and feature selection
- Feature scaling and categorical encoding
- Supervised machine learning
- Hyperparameter tuning
- Model comparison and selection
- Confusion matrix interpretation
- ROC-AUC interpretation

## Dataset Overview

The dataset contains country-level health, demographic, and economic indicators from 2000 to 2015, originally collected from the World Health Organization (WHO) and United Nations.

Following the removal of observations with missing life expectancy values, the dataset contained 2,928 observations.

**Original Dataset Source:** [Life Expectancy (WHO) - Kaggle](https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who)

### Predictor Features

| Feature | Description |
|---|---|
| Year | Year of observation |
| Status | Developed or developing country |
| Adult_Mortality | Adult mortality rate |
| Alcohol | Alcohol consumption |
| Percentage_Expenditure | Health expenditure indicator |
| Measles | Reported measles cases |
| BMI | Body mass index indicator |
| Under_Five_Deaths | Deaths among children under five |
| Polio | Polio vaccination coverage |
| HIV/AIDS | HIV/AIDS mortality indicator |
| Population | Country population |
| Thinness_1-19_Years | Prevalence of thinness among children and adolescents |

### Target Variable

The original life expectancy variable was converted into a binary classification target, `High_Life_Expectancy`.

| Class | Definition | Observations | Percentage |
|---|---|---:|---:|
| High (1) | 70 years or above | 1,628 | 55.6% |
| Low (0) | Below 70 years | 1,300 | 44.4% |
| Total | | 2,928 | 100% |

The target variable was relatively balanced, with a slightly higher proportion of observations classified as high life expectancy.

## Methodology

### 1. Exploratory Data Analysis

Examined descriptive statistics, feature distributions, missing values, class distribution, and correlations between variables.

The correlation analysis helped identify features containing similar information and supported decisions regarding feature removal.

### 2. Data Preprocessing

- Removed observations with missing life expectancy values.
- Created a binary target variable using a threshold of 70 years.
- Removed the original Life_Expectancy variable to prevent target leakage.
- Removed Thinness_5-9_Years due to its high correlation with Thinness_1-19_Years.
- Removed the Country identifier.
- Applied categorical encoding and MinMaxScaler.
- Divided the data into 75% training and 25% testing sets using a stratified split.

### 3. Logistic Regression

**Objective:** Evaluate how different levels of regularization affect classification performance.

**Approach:** Compared different values of C, which controls the strength of regularization in Logistic Regression.

**Selected Configuration:**
- C = 100
- Penalty = L2

| Metric | Result |
|---|---:|
| Training Accuracy | 89.57% |
| Testing Accuracy | 90.30% |
| ROC-AUC | 0.954 |

![Logistic Regression Confusion Matrix](results/logistic_regression_confusion_matrix.png)

### 4. Naive Bayes

**Objective:** Determine which Naive Bayes model variation performs best on the dataset.

**Approach:** Compared Gaussian, Multinomial, and Bernoulli Naive Bayes classifiers.

| Model Variation | Testing Accuracy |
|---|---:|
| Gaussian Naive Bayes | 83.74% |
| Multinomial Naive Bayes | 83.20% |
| Bernoulli Naive Bayes | 82.38% |

Gaussian Naive Bayes was selected because it achieved the highest testing accuracy among the three variations.

| Metric | Result |
|---|---:|
| Training Accuracy | 85.47% |
| Testing Accuracy | 83.74% |
| ROC-AUC | 0.916 |

![Naive Bayes Confusion Matrix](results/naive_bayes_confusion_matrix.png)

### 5. Decision Tree

**Objective:** Examine how tree complexity affects classification performance.

**Approach:** Evaluated different tree depths and minimum leaf sizes to understand their impact on training and testing accuracy.

**Selected Configuration:**
- max_depth = 6
- min_samples_leaf = 1

| Metric | Result |
|---|---:|
| Training Accuracy | 96.31% |
| Testing Accuracy | 93.58% |
| ROC-AUC | 0.970 |

![Decision Tree Confusion Matrix](results/decision_tree_confusion_matrix.png)

## Model Comparison

### Training and Testing Accuracy

| Model | Training Accuracy | Testing Accuracy | Train-Test Gap |
|---|---:|---:|---:|
| Logistic Regression | 89.57% | 90.30% | -0.73 pp |
| Gaussian Naive Bayes | 85.47% | 83.74% | 1.73 pp |
| Decision Tree | 96.31% | 93.58% | 2.73 pp |

*pp = percentage points*

![Model Comparison](results/life_model_comparison.png)

### ROC-AUC Comparison

ROC-AUC was used to evaluate each model's ability to distinguish between high and low life expectancy observations across different classification thresholds.

| Model | ROC-AUC |
|---|---:|
| Logistic Regression | 0.954 |
| Gaussian Naive Bayes | 0.916 |
| Decision Tree | 0.970 |

![ROC Curve Comparison](results/life_roc_curves.png)

### Classification Errors

| Model | False Positives | False Negatives | Total Errors |
|---|---:|---:|---:|
| Logistic Regression | 42 | 29 | 71 |
| Gaussian Naive Bayes | 64 | 55 | 119 |
| Decision Tree | 22 | 25 | 47 |

## Key Findings

- Decision Tree achieved the highest testing accuracy and ROC-AUC among the three selected models.
- Logistic Regression demonstrated relatively consistent training and testing performance, with testing accuracy exceeding training accuracy by 0.73 percentage points.
- Gaussian Naive Bayes performed better than the other Naive Bayes variations but produced the most classification errors among the three final models.
- Decision Tree produced the fewest classification errors, with 47 incorrect predictions out of 732 test observations.
- BMI, population, and year had the highest feature importance values in the selected Decision Tree model. These values indicate predictive importance within the model rather than causal relationships.

## Final Model Recommendation

Among the three selected models, Decision Tree was recommended based on its testing accuracy of 93.58%, ROC-AUC of 0.970, and lower number of classification errors.

Although it had the largest training-testing accuracy gap, it demonstrated stronger classification performance than the selected Logistic Regression and Naive Bayes models.

## Practical Implications

Life expectancy classification could support public health research by helping identify country-level observations associated with lower life expectancy.

False positives could result in observations with lower life expectancy being incorrectly classified as high, potentially overlooking populations that require additional attention.

False negatives could result in observations with higher life expectancy being incorrectly classified as low.

These findings demonstrate the importance of evaluating classification errors alongside overall model accuracy.

## Limitations and Future Improvements

- The dataset covers historical observations from 2000 to 2015 and may not reflect current health conditions.
- The notebook fits the feature scaler separately on training and testing data. Future analysis should fit the scaler on training data only and apply the same transformation to testing data.
- The test data was used during model selection. Cross-validation and an independent test set could provide a more reliable performance estimate.
- Alternative Decision Tree configurations could be evaluated further.
- A country-based or time-based validation approach could help assess performance on previously unseen countries or future observations.
- Predictive feature importance does not establish causation.

## Project Files

| File | Description |
|---|---|
| [Python Notebook](life_expectancy_classification.ipynb) | Executed notebook containing data exploration, preprocessing, model training, and evaluation |
| [Results](results/) | Model comparison, confusion matrices, and ROC curve visualizations |
