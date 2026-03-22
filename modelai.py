import pandas as pd
import numpy as np
import nltk
import re
import pickle
import warnings
warnings.filterwarnings('ignore')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score)

# ── Download NLTK Resources ────────────────────────────────────────────────────
nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)
nltk.download('omw-1.4',   quiet=True)

# ── Load Dataset ───────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_excel(r'C:\ProgramData\MySQL\MySQL Server 8.0\Uploads\Project_AIEcho_5_GUVI\chatgpt_style_reviews_dataset.xlsx')
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}\n")

# ── Sentiment Labeling ─────────────────────────────────────────────────────────
def get_sentiment(rating):
    if rating <= 2:   return 'Negative'
    elif rating == 3: return 'Neutral'
    else:             return 'Positive'

df['sentiment'] = df['rating'].apply(get_sentiment)
print("Sentiment distribution:")
print(df['sentiment'].value_counts())
print()

# ── Text Preprocessing ─────────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens
              if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

print("Cleaning text...")
df['clean_review'] = df['review'].apply(clean_text)
df['clean_title']  = df['title'].apply(clean_text)
df['combined']     = df['clean_title'] + ' ' + df['clean_review']
print("Text cleaning done.\n")

# ── Train / Test Split ─────────────────────────────────────────────────────────
X = df['combined']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}\n")

# ── TF-IDF Vectorization ───────────────────────────────────────────────────────
print("Fitting TF-IDF vectorizer...")
tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                        sublinear_tf=True, min_df=2)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)
print(f"Vocabulary size: {len(tfidf.vocabulary_)}\n")

# ── Model Training & Evaluation ────────────────────────────────────────────────
models = {
    'Naive Bayes':         MultinomialNB(alpha=0.5),
    'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    'SVM':                 LinearSVC(C=1.0, max_iter=2000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
}

results = {}
print("=" * 65)
print("  MODEL EVALUATION RESULTS")
print("=" * 65)

for name, model in models.items():
    model.fit(X_train_vec, y_train)
    preds = model.predict(X_test_vec)

    acc = accuracy_score(y_test, preds)
    pre = precision_score(y_test, preds, average='weighted', zero_division=0)
    rec = recall_score(y_test, preds, average='weighted', zero_division=0)
    f1  = f1_score(y_test, preds, average='weighted', zero_division=0)
    cm  = confusion_matrix(y_test, preds, labels=['Positive', 'Neutral', 'Negative'])

    results[name] = {'accuracy': acc, 'precision': pre,
                     'recall': rec, 'f1': f1, 'model': model}

    print(f"\n── {name} ──")
    print(f"  Accuracy : {acc:.4f}  ({acc:.2%})")
    print(f"  Precision: {pre:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, preds, zero_division=0))
    print(f"  Confusion Matrix (Pos / Neu / Neg):")
    print(f"  {cm}")

print("=" * 65)

# ── Best Model Summary ─────────────────────────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]['f1'])
best_model = results[best_name]['model']
print(f"\n  Best Model : {best_name}")
print(f"  Best F1    : {results[best_name]['f1']:.4f}")
print(f"  Best Acc   : {results[best_name]['accuracy']:.4f}")
print("=" * 65)

# ── Save Model & Artifacts ─────────────────────────────────────────────────────
with open('sentiment_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

with open('label_classes.pkl', 'wb') as f:
    pickle.dump(['Positive', 'Neutral', 'Negative'], f)

print(f"\nSaved: sentiment_model.pkl     ({best_name})")
print("Saved: tfidf_vectorizer.pkl    (TF-IDF, 5000 features)")
print("Saved: label_classes.pkl       (class labels)")

# ── Save Results CSV ───────────────────────────────────────────────────────────
summary = pd.DataFrame([
    {'Model': k,
     'Accuracy':  round(v['accuracy'],  4),
     'Precision': round(v['precision'], 4),
     'Recall':    round(v['recall'],    4),
     'F1-Score':  round(v['f1'],        4)}
    for k, v in results.items()
]).sort_values('F1-Score', ascending=False)

summary.to_csv(r'C:\ProgramData\MySQL\MySQL Server 8.0\Uploads\Project_AIEcho_5_GUVI\model_results.csv', index=False)
print("\nSaved: model_results.csv")
print("\n── Model Comparison ──")
print(summary.to_string(index=False))
print("\nAll done! Next step: streamlit run app.py")
