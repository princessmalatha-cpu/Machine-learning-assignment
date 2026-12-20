# Databricks notebook source
# MAGIC %md
# MAGIC What should you check first when you open a new dataset? How do you find missing values, duplicate rows and columns with the wrong data type (for example numbers stored as text)?

# COMMAND ----------

# MAGIC %md
# MAGIC When you open a new dataset, the first thing you should do is understand its structure, check data quality, and identify problems before starting your analysis.

# COMMAND ----------

import pandas as pd
import numpy as np
df=spark.table("research_catalog.default.dim_customer")
customer=df
display(customer)

# COMMAND ----------

df = customer.toPandas()
df.info()


# COMMAND ----------

# MAGIC %md
# MAGIC df.info is used to check the number of rows and columns, datatype(object, interger), number of non-values

# COMMAND ----------



# COMMAND ----------

 df.describe()

# COMMAND ----------

# MAGIC %md
# MAGIC df.describe() is a Pandas function used to generate a statistical summary of your dataset.
# MAGIC
# MAGIC It helps you understand the numerical data before you start analysing it.

# COMMAND ----------

 df.duplicated().sum()
 #to check number of duplicate

# COMMAND ----------

# MAGIC %md
# MAGIC C2 Handle missing values:What are the options: drop the rows or columns, or fill them with the mean, median,
# MAGIC mode or a constant? When is each appropriate? Why might dropping rows be a bad idea on a small dataset, and why use the median rather than the mean when a column has outliers?

# COMMAND ----------

df.isnull().sum()

# COMMAND ----------

# MAGIC %md
# MAGIC When handling missing values in a dataset, you have two main options: remove the missing data or replace it with another value.
# MAGIC
# MAGIC This process is called missing value treatment (imputation).

# COMMAND ----------

# MAGIC %md
# MAGIC - df.dropna() – Removes missing data.
# MAGIC - df.fillna() – Replaces missing data with a value you specify.
# MAGIC - SimpleImputer() – Automatically learns a replacement strategy and applies it, especially useful in machine learning.

# COMMAND ----------

# MAGIC %md
# MAGIC When numerical data contains extreme values, the median is often a better choice for filling missing values because it is less influenced by those extremes.The mean is affected by extremely high or low values, while the median is more resistant to them. Therefore, the median often represents a typical value more accurately when data is skewed. 

# COMMAND ----------

# MAGIC %md
# MAGIC sklearn.impute.SimpleImputer is a Scikit-learn tool used to find and replace missing values in a dataset before training a machine learning model.

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC Dropping rows on a small dataset:
# MAGIC - Less information for analysis.
# MAGIC - Reduced sample size.
# MAGIC - Potentially biased results if the missing records share certain characteristics.
# MAGIC - Less data available for machine learning.

# COMMAND ----------

# MAGIC %md
# MAGIC Method	Appropriate situation
# MAGIC - Drop rows:Few missing records
# MAGIC - Drop column:Column has too many missing values and is not essential
# MAGIC - Mean:Numerical data without significant outliers
# MAGIC - Median:Numerical data with outliers or skewness
# MAGIC - Mode:Categorical data
# MAGIC - Constant:When a meaningful replacement value exists

# COMMAND ----------

# MAGIC %md
# MAGIC C3 Encode categorical data

# COMMAND ----------

# MAGIC %md
# MAGIC Why can a model not work with text like "Gauteng" or "Prepaid"? Explain label
# MAGIC encoding, ordinal encoding and one-hot encoding, and when to use each. What is
# MAGIC the difference between nominal and ordinal categories, and why does it matter
# MAGIC which encoder you pick? What problem does one-hot encoding cause on a column
# MAGIC with hundreds of unique values?

# COMMAND ----------

# MAGIC %md
# MAGIC Because most machine learning algorithms perform mathematical calculations using numbers, the machine does not understand text
# MAGIC
# MAGIC To solve this problem, we use a process called categorical encoding.
# MAGIC
# MAGIC Categorical encoding converts text categories into numerical representations that a machine learning model can process.
# MAGIC
# MAGIC There are three important encoding techniques :
# MAGIC 1. Label Encoding
# MAGIC 2. Ordinal Encoding
# MAGIC 3. One-Hot Encoding

# COMMAND ----------

# MAGIC %md
# MAGIC Nominal vs ordinal categories
# MAGIC
# MAGIC A. Nominal categories
# MAGIC Nominal categories are groups or labels that have no natural order or ranking.
# MAGIC
# MAGIC Examples:
# MAGIC Province	   Payment method	          Product category
# MAGIC Gauteng	       Prepaid	                  Clothing
# MAGIC Limpopo	        Cash	                  Electronics
# MAGIC Northern Cape   Card	                  Groceries
# MAGIC Free State      EFT	                      Furniture
# MAGIC It does not  say Gauteng is greater than Limpopo or that Cash is higher than Card.These categories are simply different labels.
# MAGIC
# MAGIC B. Ordinal categories
# MAGIC Ordinal categories have a meaningful order or ranking.
# MAGIC
# MAGIC Examples:
# MAGIC Education level	Customer satisfaction	Size
# MAGIC Primary	        Poor	                Small
# MAGIC Secondary	    Average	                Medium
# MAGIC Tertiary	    Good	                Large
# MAGIC Postgraduate	Excellent	            Extra Large
# MAGIC Here, the categories have a natural order.
# MAGIC
# MAGIC For example:
# MAGIC
# MAGIC Primary < Secondary < Tertiary < Postgraduate.
# MAGIC
# MAGIC Why does this distinction matter?
# MAGIC
# MAGIC If you assign numbers to nominal categories incorrectly, the model might interpret them as having a mathematical relationship or ranking that does not actually exist.

# COMMAND ----------

# MAGIC %md
# MAGIC 2. Label Encoding
# MAGIC Label encoding converts each category into a unique number.
# MAGIC
# MAGIC For example:
# MAGIC Province	  Encoded value
# MAGIC Gauteng	       0
# MAGIC Limpopo	       1
# MAGIC Northern Cape  2
# MAGIC Free State     3

# COMMAND ----------

# MAGIC %md
# MAGIC When is it appropriate?
# MAGIC - When categories have no natural order.
# MAGIC - When working with provinces, cities, payment methods or product types.
# MAGIC - When the number of unique categories is relatively small.
# MAGIC One-hot encoding is useful because it does not create an artificial ranking between categories.
# MAGIC 5. What problem does One-Hot Encoding cause with hundreds of unique values?
# MAGIC This problem is called high cardinality.
# MAGIC
# MAGIC Cardinality refers to the number of unique categories in a column.
# MAGIC
# MAGIC Imagine you have a customer dataset with a City column containing 500 different cities.
# MAGIC
# MAGIC One-hot encoding would create 500 additional columns.

# COMMAND ----------

# MAGIC %md
# MAGIC One-Hot Encoding
# MAGIC One-hot encoding creates a separate column for each category.
# MAGIC
# MAGIC Let's use payment methods as an example.
# MAGIC
# MAGIC Original data:
# MAGIC Customer	Payment
# MAGIC A	        Prepaid
# MAGIC B	        Postpaid
# MAGIC C	        Prepaid
# MAGIC D	        Cash
# MAGIC After one-hot encoding:
# MAGIC Customer	Prepaid	Postpaid	Cash
# MAGIC A	        1	    0	        0
# MAGIC B	        0	    1	        0
# MAGIC C	        1	    0	        0
# MAGIC D	        0	    0	        1
# MAGIC Here:
# MAGIC - 1 means the category applies.
# MAGIC - 0 means it does not apply.

# COMMAND ----------

# MAGIC %md
# MAGIC Ordinal Encoding
# MAGIC Ordinal encoding converts categories into numbers while preserving their natural order.
# MAGIC
# MAGIC Example:
# MAGIC Education level	  Encoded value
# MAGIC Primary	          1
# MAGIC Secondary	      2
# MAGIC Tertiary	      3
# MAGIC Postgraduate	  4

# COMMAND ----------

 One-Hot Encoding
One-hot encoding creates a separate column for each category.

Let's use payment methods as an example.

Original data:
Customer	Payment
A	        Prepaid
B	        Postpaid
C	        Prepaid
D	        Cash
After one-hot encoding:
Customer	Prepaid	Postpaid	Cash
A	        1	    0	        0
B	        0	    1	        0
C	        1	    0	        0
D	        0	    0	        1

# COMMAND ----------

# MAGIC %md
# MAGIC C4 Scale numeric features

# COMMAND ----------

# MAGIC %md
# MAGIC Feature scaling.
# MAGIC
# MAGIC When you have columns with very different numerical ranges e.g salary(in thousands) and age(in tens), some machine learning models can give too much importance to the features with larger numerical values. So in this case ,we need to scale before selection so that none is treated more importantly than the other. We do this by Standardization and Normalization. In standardization we make the values average ,while in normalization we squeeze them into 0 to 1.
# MAGIC
# MAGIC Standardisation (Z-score)
# MAGIC Standardisation transforms numerical data so that it has:
# MAGIC - A mean of approximately 0.
# MAGIC - A standard deviation of approximately 1.
# MAGIC It does not force values into a fixed range.
# MAGIC
# MAGIC When should you use StandardScaler?
# MAGIC - When numerical features have different units or scales.
# MAGIC - When data is roughly normal, or has outliers you want to keep
# MAGIC - When using algorithms such as Logistic Regression, SVM and KNN.
# MAGIC - When using regularisation techniques.
# MAGIC For example, age might range from 20–60 while salary ranges from R5,000–R100,000. Standardisation makes their scales more comparable.

# COMMAND ----------

# MAGIC %md
# MAGIC Normalisation (Min-Max Scaling)
# MAGIC - Normalisation using Min-Max scaling transforms values into a specific range, usually between 0 and 1.
# MAGIC
# MAGIC When should you use MinMaxScaler?
# MAGIC - When you want all features within a fixed range.
# MAGIC - When working with neural networks.
# MAGIC - When using algorithms that benefit from bounded input values.
# MAGIC - When your data does not contain extreme outliers that would distort the scaling.
# MAGIC
# MAGIC Important: Min-Max scaling is sensitive to outliers. If one employee earns R1 million while everyone else earns below R50,000, most salary values may be compressed close to zero.

# COMMAND ----------

# MAGIC %md
# MAGIC RobustScaler – Scaling data with outliers
# MAGIC - RobustScaler is particularly useful when your dataset contains extreme values (outliers).
# MAGIC - Unlike StandardScaler, which uses the mean and standard deviation, RobustScaler uses:
# MAGIC - Median: The middle value.
# MAGIC - Interquartile Range (IQR): The difference between the 75th percentile and 25th percentile.

# COMMAND ----------

# MAGIC %md
# MAGIC Decision trees, random forests are algorithm that do not require scaling because they do not do math with numbers, they only ask  questions about  them like Yes/No .

# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC  C5 Split into training and test sets

# COMMAND ----------

# MAGIC %md
# MAGIC We hold back part of the data(20%) so that we can use to test the model after training it on 80%. The 20% is being hold back so that the model cannot copy, it needs to be trained on data it has not seen. A typical split is 80/20: 80 % training and 20% for testing.

# COMMAND ----------

# MAGIC %md
# MAGIC - When you have data and you want to do the 80/20 Train Test split, it need to be shuffled randomly the same way everytime, so random_sate=42 is doing that. I t is making sure that the results are not different every run.Stratify means Keep the mix the same in both Train and Test(train and test have the same proportion of each class)

# COMMAND ----------

# MAGIC %md
# MAGIC Data Leakage is when the model secrectly sees the Test answers while it is still studying

# COMMAND ----------

# MAGIC %md
# MAGIC Fit the Scaler on Train data only so that the model does not see the test data, you lovk away the test data. We want the model to learn the patterns and be able to perform on its ownn without giving it the test data.
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC - fit() is when the model study and remember what it has studied, it does not change anything.It is used when Training
# MAGIC - transform() the model applies what it has already learnt. It changes the data. It is used when Testing
# MAGIC - fit_transform -the model do both Learn and Apply in one go, it learns and applies immediately

# COMMAND ----------

# MAGIC %md
# MAGIC C6 Deal with outliers

# COMMAND ----------

# MAGIC %md
# MAGIC Outliers are values that are very far awayy from all the others. They can be spotted by looking( Boxplt);this is when you draw a boxplot, and anything that is a dot far outside the will be an outlier.
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC Outliers are values that are very far awayy from all the others. 
# MAGIC - They can be spotted by looking( Boxplt);this is when you draw a boxplot, and anything that is a dot far outside the will be an outlier.
# MAGIC - By use of numbers( IQR Rule):is about taking all the numberd, sort them from smallest to biggest,then cut them into 4 equal quarters.
# MAGIC e.g Q1 is the 25%, Q2;50%(median), Q3;75%
# MAGIC -     Q3-Q1where it says normal data lives around the middle, if you are too far past Q1 or Q3 ,you are suspicious. IQR is the middle 50% of the data, where normal people live.

# COMMAND ----------

# MAGIC %md
# MAGIC We do not have to always delete outliers. Fisrt determine if it is possible in real life, if it is a data entry mistake,delete it. 
# MAGIC
# MAGIC - If it is possible in real life, Fix or Remove it.An example of data entry mistake would be age, if one row says age is 250, it is not possible, it might be a typing error of adding an 0 on 25. So you can either take it as 25 or delete it. 
# MAGIC -  Outlier that is real and important would be fraud. If by your previous bank transaction you make a transaction that is out of the ordinary, it is an indication of fraud due to unfamiliar behaviour and should not be deleted but kept and train the model on it to prevent fraud.

# COMMAND ----------

# MAGIC %md
# MAGIC ##C7 Engineer features

# COMMAND ----------

# MAGIC %md
# MAGIC Feature Engeneering is creating new columns from old columns to make sense of the results or better them. 
# MAGIC - Taking Month out of the date to learn monthly trends, a model does not understand dates.
# MAGIC - Calculating age from year of birth so that the model can learn which age group e.g buys alot, without feature engineering, the insights will not be clear.
# MAGIC
# MAGIC - A correlation matrix checks how much two columns move together. Keep features that correlate with the Target(what we want to achieve). It helps us to check for useful columns. If the correlation is close to +1 or-1 with target-strong predictor-keep it. 
# MAGIC - If it is close to 0 with target-there is not relationship-drop it.
