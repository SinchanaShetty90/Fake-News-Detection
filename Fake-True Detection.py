#!/usr/bin/env python
# coding: utf-8

# ## Step-1 Understand the problem
# |Question|Answer|
# |---|---|
# |Target(what we predict)| To predict whether a news article is Fake or Real|
# |Task| **Binary Classification** – classifying news into Fake or Real|
# |Features(clues)|: News headline, text content, source, author and keywords|
# |Measure| Accuracy, Precision, Recall and F1-score to check how well the model works|
# |Users| Readers, journalists and social media platforms use the results to identify fake news|

# In[36]:


import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
import re
sns.set_style("whitegrid")


# ## Step2-Load the Dataset

# In[37]:


fake=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive\\True.csv")
true=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive\\Fake.csv")
fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true], ignore_index=True)

print("Dataset Shape:", df.shape)
df.head()


# ## Step 3 Explore the Data

# In[38]:


df.info()
print("\nMissing Values:\n", df.isnull().sum())

print("\nDuplicate Rows:\n", df.duplicated().sum())


# In[39]:


print(df["label"].value_counts())
df["label"].value_counts().plot(kind="bar",title="real and fake news distribution")
plt.show()


# In[40]:


news_names = {0: "Fake", 1: "Real"}

df["label"] = df["label"].map(news_names)

print(df["label"].value_counts())


# In[49]:


print(df["label"].value_counts())
df["text"].str.len().plot(kind="hist",bins=30,title="real and fake news distribution")
plt.xlabel("news article lenght")
plt.ylabel("Frequency")
plt.show()
            


# In[42]:


from sklearn.feature_extraction.text import CountVectorizer
for news in df["label"].unique():
    cv=CountVectorizer(stop_words="english",max_features=8)
    cv.fit(df.loc[df["label"]==news,"text"])
    print(f"{news:9s}:{' , '.join(cv.get_feature_names_out())}")


# ## Step4-Clean the data

# In[44]:


df=df.drop_duplicates(subset="text")
def clean_text(text):
    text=str(text).lower()
    text=re.sub(r"http\S+","",text)
    text=re.sub(r"[^a-z\s]","",text)
    text=re.sub(r"\s+","",text).strip()
    return text
df["clean_text"]=df["text"].apply(clean_text)
df[["text","clean_text","label"]].head()


# In[ ]:





# In[ ]:




