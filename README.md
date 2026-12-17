# 📧 Email Spam Detection with Logistic Regression

## 👋 Introduction

This is a practice Machine Learning project where I built an email spam detection model using **Logistic Regression** and achieved an accuracy of **0.99**.

During this project, I explored the dataset, performed data preprocessing, trained a Machine Learning model, and evaluated its performance.

One important thing I noticed is that the dataset does not have the best quality. Therefore, the high accuracy might partly be related to the dataset itself rather than the model's actual ability to generalize. I used a publicly available dataset from Kaggle.

## 🔍 1. Exploratory Data Analysis (EDA)

I started by exploring the dataset in `EDA.ipynb` to understand its structure and quality.

During this stage, I:

- Extracted time-related features from the email dates.
- Checked for missing values and found that only a small amount of data was missing.
- Identified a relatively large number of duplicate records.
- Decided to keep the existing records instead of deleting them, since I did not want to risk losing potentially useful emails.

I also created several visualizations to better understand the data, including:

- 📊 Comparing the time distribution of Spam and Ham emails.
- 🔤 Exploring the most frequently used words in the emails.

These steps helped me gain a better understanding of the dataset before building the model.

## 🧹 2. Data Preprocessing

Next, I moved to `preprocessing.py`.

I created three main functions:

**1. `data_loader()`**

I used Pandas and `pathlib` to load the dataset from its file path.

**2. `text_cleaning()`**

In this function, I converted all text to lowercase and removed characters other than English letters, numbers, and whitespace.

**3. `data_cleaner()`**

Here, I created a new feature called `text` by combining the cleaned `Subject` and `Message` columns.

Finally, I converted the target labels:

- Spam → 1
- Ham → 0

At this point, the dataset was ready for the next stage.

## ⚙️ 3. Model Training

After preprocessing, I moved to the `train.py` file.

I used Scikit-learn tools such as:

- `Pipeline`
- `ColumnTransformer`
- `TfidfVectorizer`

I built a preprocessing pipeline to transform the text feature into numerical values using TF-IDF.

I also used a pipeline-based approach to help prevent data leakage by fitting the preprocessing steps on the training data and applying the learned transformations to the test data.

The `train_model()` function is responsible for:

- Splitting the data into training and testing sets.
- Applying the preprocessing pipeline.
- Training the Logistic Regression model.
- Making predictions on the training and testing data.
- Returning the model and the prediction results.

## 📈 4. Model Evaluation

For model evaluation, I created an `eval_metric()` function.

I used the following evaluation metrics:

- Accuracy
- Precision
- Recall

I also used a loop to evaluate the model on both training and testing data.

The model achieved an accuracy of **0.99 on both sets**.

Although this is a very good result, it should be interpreted carefully because the dataset contains quality issues that may affect the evaluation results.

## 💾 5. Model Saving

Finally, I used `joblib` to save the trained Logistic Regression model and its preprocessing pipeline.

This allows me to load and reuse them later without having to train the model again.

The saved model can also be used in a future application or deployment.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## 🎯 Project Goal

The main goal of this project was to practice the Machine Learning workflow, from exploring and preprocessing data to training, evaluating, and saving a model.

It was also a good opportunity to understand how text data can be transformed into numerical features and used for classification with Logistic Regression.

Thanks for checking out my project! ⭐