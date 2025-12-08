# Ghouls, Goblins, and Ghosts (Boo!) — Kaggle Competition

This repository contains my work for the Kaggle **Ghouls, Goblins, and Ghosts (Boo!)** classification competition.  
The goal is to predict whether a creature is a **ghost**, **goblin**, or **ghoul** based on a small set of numeric features.

In this repository, we perform light feature engineering, build interaction terms, and train a **multinomial elastic net model** using tidymodels to generate predictions for submission.

Competition link:  
https://www.kaggle.com/competitions/ghouls-goblins-and-ghosts-boo/overview

---

## Project Structure

```
/
├── data/               # train.csv, test.csv
├── submissions/        # glmnet.csv final output
├── src/                # analysis / modeling scripts or .qmd file
└── README.md
```

---

## Workflow

### 1. Data Loading
We load `train.csv` and `test.csv` using `vroom` and inspect the structure of the data.  
Outcome variable: `type` (ghoul, goblin, ghost).

### 2. Feature Engineering
To capture nonlinear interactions between features, we create several product terms:

- `hair_soul = hair_length * has_soul`  
- `bone_flesh = bone_length * rotting_flesh`  
- `bone_hair = bone_length * hair_length`  
- `bone_soul = bone_length * has_soul`  
- `flesh_hair = rotting_flesh * hair_length`  
- `flesh_soul = rotting_flesh * has_soul`

We also:

- Convert `type` and `color` to factors  
- Apply consistent transformations to both training and test sets  

---

## Modeling

### Multinomial Elastic Net (glmnet)

We use tidymodels to define a workflow with:

**Recipe**
- Predictors: original numeric features + engineered interaction terms  
- `step_normalize(all_numeric_predictors())`

**Model**
- `multinom_reg(penalty = tune(), mixture = tune())`  
- Elastic net penalization (α and λ tuned)

**Resampling**
- 10-fold CV  
- 20 repeats  
- Stratified by `type`  
- Metrics: `accuracy`, `mn_log_loss`

We tune over a regular grid of penalty × mixture and select the best hyperparameters by accuracy.

After tuning, we finalize the workflow and fit the model on the full training dataset.

---

## Prediction & Submission

- Predict class labels (`.pred_class`) on the `test` dataset  
- Output Kaggle submission file with:

```
id, Type
```

- Saved as:

```
glmnet.csv
```

This file is ready for upload to Kaggle.

---

## Getting Started

1. Download competition data into `/data`.  
2. Install required packages:

```r
install.packages(c("tidyverse", "vroom", "tidymodels"))
```

3. Run the main script or `.qmd` file to:
   - Engineer features  
   - Tune elastic net hyperparameters  
   - Fit the final model  
   - Produce `glmnet.csv`

---

## Acknowledgments

- Competition hosted by Kaggle: **Ghouls, Goblins, and Ghosts (Boo!)**  
