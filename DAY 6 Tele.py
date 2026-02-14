#!/usr/bin/env python
# coding: utf-8

# In[1]:


pip install shap lime mlxtend


# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold, validation_curve
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score


import shap
import lime
import lime.lime_tabular

warnings.filterwarnings('ignore')
np.random.seed(42)
print("Libraries Loaded.")


# In[3]:


df=pd.read_csv('telco_churn.csv')

le=LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col]=le.fit_transform(df[col])

X=df.drop('Churn', axis=1)
y=df['Churn']

scaler=StandardScaler()
X_scaled=pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

print("2. Data Loaded & Scaled.")
print("  Class Distribution:")
print(y.value_counts(normalize=True))


# In[4]:


models={
    "Logistic Regression": LogisticRegression(),
    "Support Vector Machine": SVC(),
    "Random Forest": RandomForestClassifier(random_state=42)
}

print("Running Model Contest (5-Fold CV)...")
for name, model in models.items():
    scores=cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
    print(f"{name}: Mean Accuracy={scores.mean():.4f} (+/- {scores.std():.4f})")
    

best_model=RandomForestClassifier(random_state=42)


# In[5]:


param_range=np.arange(1,21,2)

train_scores, test_scores=validation_curve(
    RandomForestClassifier(random_state=42),X,y,param_name="max_depth",param_range=param_range,cv=5,scoring="accuracy",n_jobs=-1)\


train_mean=np.mean(train_scores, axis=1)
test_mean=np.mean(test_scores, axis=1)

plt.figure(figsize=(10,6))
plt.plot(param_range, train_mean, label="Training_Score",color="blue", marker="o")

plt.plot(param_range, test_mean, label="Cross-Validation Score", color="green", marker="s")

plt.title("Validation Curve: The Bias-Variance Tradeoff")
plt.xlabel("Complexity (max Depth of Tree)")
plt.ylabel("Accuracy Score")
plt.legend(loc="best")
plt.grid()
plt.show()


# In[6]:


kf=KFold(n_splits=5, shuffle=True, random_state=42)
skf=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

score_kf=cross_val_score(best_model, X,y,cv=kf, scoring='accuracy')
score_skf=cross_val_score(best_model, X,y,cv=skf, scoring='accuracy')

print(f"standard k-fold Variance: {score_kf.std():.5f}")
print(f"Stratified K-Fold Variance: {score_skf.std():.5f}")


# In[7]:


param_grid={
    'n_estimators':[50,100,200],'max_depth':[5,10,15,20, None],'min_samples_split':[2,5,10]
}

print("Running RandomizedSearchCV...")
random_search=RandomizedSearchCV(best_model, param_distributions=param_grid,n_iter=10, cv=3, random_state=42, n_jobs=-1)

random_search.fit(X,y)
print(f"Best Random Params: {random_search.best_params_}")
print(f"Best Random Score: {random_search.best_score_:.4f}")

print("\n Running gridSearchCV (This Takes Longer)...")
grid_search=GridSearchCV(best_model, param_grid=param_grid, cv=3, n_jobs=-1)

grid_search.fit(X,y)

print(f"Best Grid params: {grid_search.best_params_}")
print(f"Best Grid score: {grid_search.best_score_:.4f}")

final_model=grid_search.best_estimator_


# In[8]:


importances=final_model.feature_importances_
features=X.columns

df_importance=pd.DataFrame({'Feature':features, 'Importance':importances})

df_importance=df_importance.sort_values(by='Importance', ascending=False)


plt.figure(figsize=(10,6))

sns.barplot(x='Importance',y='Feature', data=df_importance, palette='viridis')

plt.title("Global Feature Importance (What Drives churn Overall??)")

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()


# In[9]:


explainer=shap.TreeExplainer(final_model)
shap_explanation=explainer(X)

num_customers_to_explain=3

for i in range(num_customers_to_explain):
    print(f"\n Waterfall Explanation for customer #{i}")
    
    shap.plots.waterfall(shap_explanation[i, :, 1])


# In[10]:


import shap 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test=train_test_split( X,y, test_size=0.2, random_state=42)

explainer=shap.Explainer(final_model)
shap_explanation=explainer(X_test)


if len(shap_explanation.shape)==3:
    shap_explanation=shap_explanation[:,:,1]
    

plt.figure(figsize=(12,8))
plt.title("SHAP Summary Plot- What Drives Churn??", fontsize=16)
shap.summary_plot(shap_explanation, X_test, show=False)

plt.tight_layout()

plt.show()


# In[11]:


import lime
import lime.lime_tabular

lime_explainer=lime.lime_tabular.LimeTabularExplainer( training_data=np.array(X_train), feature_names=list(X_train.columns), class_names=['Stay','Churn'], mode='classification')

customer_index=0
print(f"Explaining Customer #{customer_index} with LIME...")

exp=lime_explainer.explain_instance(data_row=X_test.iloc[customer_index].values, predict_fn=final_model.predict_proba)


from IPython.display import HTML
html_data=exp.as_html()
display(HTML(html_data))


# In[12]:


import lime
import lime.lime_tabular

lime_explainer=lime.lime_tabular.LimeTabularExplainer( training_data=np.array(X_train), feature_names=list(X_train.columns), class_names=['Stay','Churn'], mode='classification')

customer_index=1
print(f"Explaining Customer #{customer_index} with LIME...")

exp=lime_explainer.explain_instance(data_row=X_test.iloc[customer_index].values, predict_fn=final_model.predict_proba)


from IPython.display import HTML
html_data=exp.as_html()
display(HTML(html_data))


# In[13]:


import lime
import lime.lime_tabular

lime_explainer=lime.lime_tabular.LimeTabularExplainer( training_data=np.array(X_train), feature_names=list(X_train.columns), class_names=['Stay','Churn'], mode='classification')

customer_index=2
print(f"Explaining Customer #{customer_index} with LIME...")

exp=lime_explainer.explain_instance(data_row=X_test.iloc[customer_index].values, predict_fn=final_model.predict_proba)


from IPython.display import HTML
html_data=exp.as_html()
display(HTML(html_data))


# In[14]:


import lime
import lime.lime_tabular

lime_explainer=lime.lime_tabular.LimeTabularExplainer( training_data=np.array(X_train), feature_names=list(X_train.columns), class_names=['Stay','Churn'], mode='classification')

customer_index=3
print(f"Explaining Customer #{customer_index} with LIME...")

exp=lime_explainer.explain_instance(data_row=X_test.iloc[customer_index].values, predict_fn=final_model.predict_proba)


from IPython.display import HTML
html_data=exp.as_html()
display(HTML(html_data))


# In[15]:


df.head()

