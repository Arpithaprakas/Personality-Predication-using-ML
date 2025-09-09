#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().run_line_magic('matplotlib', 'inline')
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.offline as py
import plotly.graph_objs as go
import plotly.tools as tls
from bs4 import BeautifulSoup
from sklearn.model_selection import cross_validate
from sklearn.model_selection import StratifiedkFold
from sklearn.linear_model import LogisticRegrssion
from sklearn.model_selection import learning_curve
from sklearn.ensemble import ExtraTreesClassfier
from sklearn.decomposition import TruncateSVD
from sklearn.feature_extracion.text import TfiVedctorizer, CountVectorizer
from sklearn.pipeline import Pipeline 
from sklearn.naive_bayes import MultinomialNB


# In[ ]:


get_ipython().system('pip uninstall numpy -y')


# In[ ]:


get_ipython().system('pip install --upgrade --force-reinstall numpy')


# In[ ]:


get_ipython().run_line_magic('matplotlib', 'inline')
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.offline as py
import plotly.graph_objs as go
import plotly.tools as tls
from bs4 import BeautifulSoup
from sklearn.model_selection import cross_validate
from sklearn.model_selection import StratifiedkFold
from sklearn.linear_model import LogisticRegrssion
from sklearn.model_selection import learning_curve
from sklearn.ensemble import ExtraTreesClassfier
from sklearn.decomposition import TruncateSVD
from sklearn.feature_extracion.text import TfiVedctorizer, CountVectorizer
from sklearn.pipeline import Pipeline 
from sklearn.naive_bayes import MultinomialNB


# In[ ]:


pip install --upgrade --force-reinstall pandas matplotlib seaborn scikit-learn


# In[2]:


get_ipython().run_line_magic('matplotlib', 'inline')
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.offline as py
import plotly.graph_objs as go
import plotly.tools as tls
from bs4 import BeautifulSoup
from sklearn.model_selection import cross_validate
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import learning_curve
from sklearn.ensemble import ExtraTreesClassifier


# In[3]:


from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline 
from sklearn.naive_bayes import MultinomialNB
py.init_notebook_mode(connected = True)


# In[4]:


train = pd.read_csv(r'C:\Users\user\Downloads\archive (6)\mbti_1.csv')
us = pd.read_csv(r"C:\Users\user\Downloads\archive (8)\users.csv")
ps = pd.read_csv(r"C:\Users\user\Downloads\archive (7)\ForumMessages.csv")
mbti = {'I': 'Introversion', 'E':'Extroversion', 'N':'Intutions','S':'Sensing','T':'Thinking','F':'Feeling','J':'judging','P':'Perceiving'}


# In[5]:


train.shape


# In[6]:


us.shape


# In[7]:


ps.shape


# In[8]:


cnt_srs = train['type'].value_counts()
plt.figure(figsize = (12,4))
sns.barplot(x=cnt_srs.index, y=cnt_srs.values, alpha = 0.8)
plt.ylabel('number of occurences', fontsize = 13)
plt.xlabel('types',fontsize = 13)
plt.show()


# In[9]:


ps['Message']=ps['Message'].fillna('')


# In[10]:


ps_join = ps.groupby('PostUserId')['Message'].agg(lambda col: ' '.join(col)).reset_index()


# In[12]:


# ExtraTreeClassifier
etc = ExtraTreesClassifier(n_estimators = 20,max_depth = 4, n_jobs = -1)
ngram_range= (1,1)
tfidf = TfidfVectorizer(ngram_range = ngram_range,stop_words = 'english')
tsvd = TruncatedSVD(n_components = 10)
model = Pipeline([
    ("tfidfi", tfidf),    # tuple: (step name, object)
    ("tsvd1", tsvd),
    ("etc", etc)
])


# In[13]:


kfolds = StratifiedKFold(n_splits= 5, shuffle = True, random_state=1)


# In[14]:


np.random.seed(1)

scoring = {'acc':'accuracy',
            'neg_log_loss':'neg_log_loss',
            'f1_micro':'f1_micro'}
results = cross_validate(model, train['posts'],train['type'],cv = kfolds,scoring = scoring, n_jobs = -1)


# In[15]:


print('CV Accuracy: {:0.4f}(+/- {:0.4f})'.format(np.mean(results['test_acc']),
                                                np.std(results['test_acc'])))
print('CV F1: {:0.4f}(+/- {:0.4f})'.format(np.mean(results['test_f1_micro']),
                                                np.std(results['test_f1_micro'])))
print('CV Logloss: {:0.4f}(+/- {:0.4f})'.format(np.mean(results['test_neg_log_loss']),
                                                np.std(results['test_neg_log_loss'])))


# In[22]:


def cleanText(text):
    text = BeautifulSoup(text, 'lxml').text
    text = re.sub(r'\|\|\|',r'',text)
    text = re.sub(r'http\S+',r'<URL>',text)
    return text


# In[23]:


train['clean_posts']= train['posts'].apply(cleanText)


# In[29]:


#Naive based

np.random.seed(1)

tfidf2 = CountVectorizer(ngram_range=(1,1),
                        stop_words='english',
                        lowercase = True,
                        max_features = 5000)

model_nb = Pipeline([
    ("tfidfi1", tfidf2),    # tuple: (step name, object)
    ("nb", MultinomialNB())
])
results_nb = cross_validate(model_nb, train['clean_posts'],train['type'],cv = kfolds,scoring = scoring, n_jobs = -1)


# In[33]:


print('CV Accuracy: {:0.4f}(+/- {:0.4f})'.format(np.mean(results_nb['test_acc']),
                                                np.std(results_nb['test_acc'])))
print('CV F1: {:0.4f}(+/- {:0.4f})'.format(np.mean(results_nb['test_f1_micro']),
                                                np.std(results_nb['test_f1_micro'])))
print('CV Logloss: {:0.4f}(+/- {:0.4f})'.format(np.mean(-1*results_nb['test_neg_log_loss']),
                                                np.std(-1*results_nb['test_neg_log_loss'])))


# In[32]:


# Logistic Regression

np.random.seed(1)
tfidf2 = CountVectorizer(ngram_range=(1,1),
                        stop_words='english',
                        lowercase = True,
                        max_features = 5000)
model_lr = Pipeline([
    ("tfidf1",tfidf2),
    ("lr",LogisticRegression(class_weight = "balanced", C=0.005))
])

results_lr = cross_validate(model_lr, train['clean_posts'],train['type'],cv = kfolds,scoring = scoring, n_jobs = -1)


# In[34]:


print('CV Accuracy: {:0.4f}(+/- {:0.4f})'.format(np.mean(results_lr['test_acc']),
                                                np.std(results_lr['test_acc'])))

print('CV F1: {:0.4f}(+/- {:0.4f})'.format(np.mean(results_lr['test_f1_micro']),
                                                np.std(results_lr['test_f1_micro'])))

print('CV Logloss: {:0.4f}(+/- {:0.4f})'.format(np.mean(-1*results_lr['test_neg_log_loss']),
                                                np.std(-1*results_lr['test_neg_log_loss'])))


# In[37]:


train_sizes, train_scores, test_scores = \
    learning_curve(model_lr, train ['clean_posts'], train['type'], cv = kfolds, n_jobs=-1, scoring = 'f1_micro', train_sizes = np.linspace(.1,1.0,10),random_state=1)


# In[42]:


def plot_learning_curve(X,y, train_sizes, train_scores, test_scores, title='', ylim=None, figsize=(14,8)):
    
    plt.figure(figsize=figsize)
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    
    train_scores_mean = np.mean(train_scores, axis = 1)
    train_scores_std = np.std(train_scores, axis =1)
    test_scores_mean = np.mean(test_scores, axis = 1)
    test_scores_std = np.std(test_scores, axis =1)
    plt.grid()
    
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std, 
                    train_scores_mean + train_scores_std, alpha = 0.1, color = "r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                    test_scores_mean + test_scores_std, alpha = 0.1, color = "g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color = "r", label = "Training score")
    plt.plot(train_sizes, test_scores_mean , 'o-', color = "g", label = "Cross-validation score")
    
    plt.legend(loc='best')
    return plt


# In[43]:


plot_learning_curve(train['posts'], train['type'], train_sizes,
                    train_scores, test_scores, ylim = (0.1,1.01),figsize=(13,6))
plt.show()


# # Most kaggle user personality

# In[46]:


ps_join['clean_comments'] = ps_join['Message'].apply(cleanText)


# In[47]:


model_lr.fit(train['clean_posts'],train['type'])
pred_all = model_lr.predict(ps_join['clean_comments'])


# In[49]:


cnt_all = np.unique(pred_all, return_counts = True)

pred_df = pd.DataFrame({'personality':cnt_all[0],'count':cnt_all[1]},
                      columns = ['personality','count'],index = None)

pred_df.sort_values('count',ascending = False, inplace = True)

plt.figure(figsize=(12,6))
sns.barplot(x=pred_df['personality'], y=pred_df['count'], alpha = 0.8)
plt.ylabel('Number of occurrences', fontsize=12)
plt.xlabel('Personality', fontsize=12)
plt.show()


# In[50]:


pred_df['percent']=pred_df['count']/pred_df['count'].sum()


# In[53]:


pred_df['description']=pred_df['personality'].apply(lambda x:" ".join([mbti[l] for l in list(x)]))


# In[54]:


pred_df


# In[57]:


labels = pred_df['description']
sizes = pred_df['percent']*100

trace = go.Pie(labels = labels, values = sizes)
layout = go.Layout(
    title = "Kaggle user Personality distribution")
data = [trace]
fig = go.Figure(data = data, layout = layout)
py.iplot(fig)


# In[ ]:




