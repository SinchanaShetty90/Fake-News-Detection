#!/usr/bin/env python
# coding: utf-8

# import kagglehub
# 
# # Download latest version
# path = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")
# 
# print("Path to dataset files:", path)

# In[25]:


get_ipython().system('pip install catboost')


# In[26]:


get_ipython().system('pip install wordcloud')


# In[27]:


get_ipython().system('pip install xgboost')


# In[ ]:





# In[28]:


get_ipython().system('pip install lightgbm')


# In[ ]:





# In[29]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from wordcloud import WordCloud
from collections import Counter
from sklearn.model_selection import cross_val_score
import re
from functools import lru_cache

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier
)
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import joblib
from tqdm import tqdm


# In[30]:


fake = pd.read_csv(path + "/Fake.csv")
true = pd.read_csv(path + "/True.csv")


# In[31]:


fake.head()


# In[32]:


fake.info()


# In[33]:


true.info()


# In[34]:


fake.describe()


# In[35]:


true.describe()


# In[36]:


fake.duplicated().sum()


# In[37]:


fake.drop_duplicates(inplace=True)
fake['subject'].unique()


# df['text_length'] = df['text'].astype(str).apply(len)
# plt.figure(figsize=(10, 5))
# sns.histplot(data=df, x='text_length', hue='label', bins=50, kde=True)
# plt.title('News Text Length Distribution (original text)')
# plt.xlabel('Text Length (characters)')
# plt.ylabel('Frequency')
# plt.show()

# In[42]:


fake['text_length'] = fake['text'].astype(str).apply(len)
plt.figure(figsize=(10, 5))
sns.histplot(data=fake, x='text_length', hue='subject', bins=50, kde=True)
plt.title('News Text Length Distribution (original text)')
plt.xlabel('Text Length (characters)')
plt.ylabel('Frequency')
plt.show()


# In[45]:


fake['word_count'] = fake['text'].str.split().str.len()

plt.figure(figsize=(10,5))

sns.boxplot(data=fake, x='subject', y='word_count')

plt.title('Word Count Distribution')
plt.xlabel('News Type')
plt.ylabel('Number of Words')
plt.xticks([0, 1], ['Fake', 'Real'])

plt.show()


# 
