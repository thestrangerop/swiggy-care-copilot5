import re, math, joblib
from functools import lru_cache
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS,TfidfVectorizer
from nltk.stem import PorterStemmer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix
import pandas as pd

def clean_text(s):
    s=s.lower(); s=re.sub(r'https?://\S+|(?:order\s*)?#?ord\d+|[@#]\w+',' ',s); return ' '.join(re.findall(r'[a-z]+',s))
def preprocess(s): return ' '.join(PorterStemmer().stem(w) for w in clean_text(s).split() if w not in ENGLISH_STOP_WORDS)
def tfidf_manual(corpus,doc_index,term):
    docs=[d.split() if isinstance(d,str) else d for d in corpus]; doc=docs[doc_index]; n=sum(term in d for d in docs); return doc.count(term)/len(doc)*math.log(len(docs)/n) if n and doc else 0.
@lru_cache(None)
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('all-MiniLM-L6-v2',device='cpu')
def embed(texts):
    x=encoder().encode(texts); assert x.shape[-1]==384; return x
@lru_cache(None)
def classifier(): return joblib.load('models/ticket_tfidf_v1.pkl')
def classify_ticket(text):
    m=classifier(); p=m.predict_proba([text])[0]; i=p.argmax(); return str(m.classes_[i]),float(p[i])
def train_text():
    d=pd.read_csv('data/raw/tickets.csv'); a,b,c,e=train_test_split(d.ticket_text,d.category,test_size=.2,stratify=d.category,random_state=42); m=make_pipeline(TfidfVectorizer(preprocessor=preprocess),LogisticRegression(max_iter=2000,random_state=42)); m.fit(a,c); joblib.dump(m,'models/ticket_tfidf_v1.pkl'); z=m.predict(b); open('docs/text_report.md','w').write('# TF-IDF baseline\n```\n'+classification_report(e,z)+str(confusion_matrix(e,z))+'\n```\n');
if __name__=='__main__': train_text()
