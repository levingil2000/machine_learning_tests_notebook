"""
POLITICAL SOCIAL MEDIA ANALYSIS - EDUCATIONAL PROTOTYPE
========================================================
PURPOSE: Academic analysis of political discourse patterns
NOT FOR: Political campaigning, voter persuasion, or targeting

ETHICAL FRAMEWORK:
- Descriptive analysis only (what IS being said)
- No prescriptive recommendations (what SHOULD be said)
- No demographic targeting or micro-targeting
- Transparent methodology for academic review
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.decomposition import LatentDirichletAllocation
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re

# Download NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

print("="*70)
print("POLITICAL SOCIAL MEDIA ANALYSIS PIPELINE")
print("="*70)

# ============================================================================
# PART 1: DATA GENERATION
# WHY: Demonstrate pipeline with realistic structure
# REAL USE: Load from CSV, API, or database
# ============================================================================

def generate_sample_dataset(n_samples=500):
    """Generate synthetic political posts for demonstration"""
    np.random.seed(42)
    
    # Neutral, analytical examples (not partisan)
    positive_govt = [
        "The new infrastructure project will create jobs and improve transportation",
        "Government's education reform shows promise for increasing literacy rates",
        "Recent economic data shows GDP growth, unemployment declining",
        "Healthcare expansion bill provides coverage to more citizens",
        "Transparency initiative allows public access to government spending data"
    ]
    
    negative_govt = [
        "Corruption scandal raises questions about accountability mechanisms",
        "Budget cuts to social programs affect vulnerable communities",
        "Policy implementation faces criticism from advocacy groups",
        "Rising inflation concerns citizens despite government reassurances",
        "Environmental regulations weakened, activists express disappointment"
    ]
    
    neutral_posts = [
        "Congress debates new legislation, vote expected next week",
        "Political analysts discuss upcoming election dynamics",
        "Town hall meeting scheduled to discuss local governance issues",
        "Survey shows mixed public opinion on recent policy changes",
        "Academic study examines historical voting patterns in the region"
    ]
    
    posts = []
    for i in range(n_samples):
        sentiment = np.random.choice(['positive', 'negative', 'neutral'], p=[0.3, 0.4, 0.3])
        
        if sentiment == 'positive':
            text = np.random.choice(positive_govt)
            stance = 'pro-government'
        elif sentiment == 'negative':
            text = np.random.choice(negative_govt)
            stance = 'anti-government'
        else:
            text = np.random.choice(neutral_posts)
            stance = 'neutral'
        
        posts.append({
            'post_id': f'POST_{i:04d}',
            'post_text': text,
            'date': datetime.now() - timedelta(days=np.random.randint(0, 365)),
            'platform': np.random.choice(['Twitter', 'Facebook', 'Reddit']),
            'actual_sentiment': sentiment,
            'actual_stance': stance
        })
    
    return pd.DataFrame(posts)

df = generate_sample_dataset(n_samples=500)
print(f"\n✓ Generated {len(df)} sample posts")
print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"\n  Sentiment: {dict(df['actual_sentiment'].value_counts())}")
print(f"  Stance: {dict(df['actual_stance'].value_counts())}")

# ============================================================================
# PART 2: TEXT PREPROCESSING
# WHY: Raw text has noise (URLs, punctuation) that reduces model performance
# GOAL: Normalize text to capture semantic content
# ============================================================================

class TextPreprocessor:
    """
    Text preprocessing pipeline for political discourse
    
    WHY THIS CLASS: Ensures consistent preprocessing across train/test
    """
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        # Add domain-specific stopwords
        self.stop_words.update(['government', 'political', 'policy', 'said', 'according'])
    
    def clean_text(self, text):
        """
        Basic cleaning
        WHY EACH STEP:
        - Lowercase: "Government" = "government"
        - Remove URLs: Don't contribute to semantics
        - Remove special chars: Focus on words
        """
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+', '', text)  # URLs
        text = re.sub(r'@\w+', '', text)  # Mentions
        text = re.sub(r'#', '', text)  # Hashtags (keep word)
        text = re.sub(r'[^a-zA-Z\s]', '', text)  # Special chars
        text = re.sub(r'\s+', ' ', text).strip()  # Extra spaces
        return text
    
    def tokenize_and_lemmatize(self, text):
        """
        WHY LEMMATIZATION: "running" -> "run", groups related forms
        ALTERNATIVE: Stemming (faster, less accurate)
        """
        tokens = word_tokenize(text)
        lemmatized = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]
        return lemmatized
    
    def preprocess(self, text):
        cleaned = self.clean_text(text)
        tokens = self.tokenize_and_lemmatize(cleaned)
        return ' '.join(tokens)

preprocessor = TextPreprocessor()
print("\n" + "="*70)
print("TEXT PREPROCESSING")
print("="*70)

df['processed_text'] = df['post_text'].apply(preprocessor.preprocess)
df = df[df['processed_text'].str.len() > 0].reset_index(drop=True)

print(f"\n✓ Preprocessed {len(df)} posts")
print("\nExample:")
print(f"  Original:  {df.iloc[0]['post_text']}")
print(f"  Processed: {df.iloc[0]['processed_text']}")

# ============================================================================
# PART 3: FEATURE EXTRACTION (TF-IDF)
# WHY: ML models need numerical representations
# TF-IDF: Words frequent in doc but rare overall are discriminative
# ============================================================================

print("\n" + "="*70)
print("FEATURE EXTRACTION: TF-IDF")
print("="*70)

print("""
TF-IDF (Term Frequency - Inverse Document Frequency):
- TF: How often word appears in document
- IDF: How rare word is across all documents
- Result: Important words score high

Parameters:
- max_features=1000: Top 1000 words only (reduces dimensionality)
- min_df=2: Word must appear in ≥2 docs (removes typos)
- max_df=0.8: Ignore words in >80% docs (too common)
- ngram_range=(1,2): Single words + two-word phrases
""")

tfidf = TfidfVectorizer(
    max_features=1000,
    min_df=2,
    max_df=0.8,
    ngram_range=(1, 2)
)

X_tfidf = tfidf.fit_transform(df['processed_text'])
print(f"\n✓ Feature matrix: {X_tfidf.shape[0]} docs × {X_tfidf.shape[1]} features")

feature_names = tfidf.get_feature_names_out()
feature_sums = np.array(X_tfidf.sum(axis=0)).flatten()
top_idx = feature_sums.argsort()[-15:][::-1]
print(f"\nTop 15 features: {list(feature_names[top_idx])}")

# ============================================================================
# PART 4: SUPERVISED MODEL - SENTIMENT CLASSIFICATION
# WHY: Understand emotional tone of discourse
# MODEL: Logistic Regression (simple, interpretable)
# ============================================================================

print("\n" + "="*70)
print("SENTIMENT CLASSIFICATION (Supervised)")
print("="*70)

y_sentiment = df['actual_sentiment']
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y_sentiment, test_size=0.2, random_state=42, stratify=y_sentiment
)

print(f"\nTraining set: {X_train.shape[0]} | Test set: {X_test.shape[0]}")

sentiment_model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
sentiment_model.fit(X_train, y_train)

y_pred = sentiment_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n✓ Sentiment Model Accuracy: {acc:.1%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualize confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=sentiment_model.classes_,
            yticklabels=sentiment_model.classes_)
plt.title(f'Sentiment Classification (Accuracy: {acc:.1%})')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.show()

# Model interpretation: Which words predict sentiment?
print("\n### MODEL INTERPRETATION: TOP PREDICTIVE WORDS ###")
for i, cls in enumerate(sentiment_model.classes_):
    coef = sentiment_model.coef_[i]
    top_idx = coef.argsort()[-8:][::-1]
    words = [f"{feature_names[idx]}({coef[idx]:.2f})" for idx in top_idx]
    print(f"\n{cls.upper()}: {', '.join(words)}")

# ============================================================================
# PART 5: SUPERVISED MODEL - STANCE CLASSIFICATION
# WHY: Determine pro/anti government orientation
# ETHICAL NOTE: For analysis, not manipulation
# ============================================================================

print("\n" + "="*70)
print("STANCE CLASSIFICATION (Pro/Anti/Neutral Government)")
print("="*70)
print("⚠️  ETHICAL NOTE: Analysis only, not for targeting or persuasion")

y_stance = df['actual_stance']
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_tfidf, y_stance, test_size=0.2, random_state=42, stratify=y_stance
)

stance_model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
stance_model.fit(X_train_s, y_train_s)

y_pred_s = stance_model.predict(X_test_s)
acc_s = accuracy_score(y_test_s, y_pred_s)

print(f"\n✓ Stance Model Accuracy: {acc_s:.1%}")
print("\nClassification Report:")
print(classification_report(y_test_s, y_pred_s))

cm_s = confusion_matrix(y_test_s, y_pred_s)
plt.figure(figsize=(7, 5))
sns.heatmap(cm_s, annot=True, fmt='d', cmap='RdBu_r',
            xticklabels=stance_model.classes_,
            yticklabels=stance_model.classes_)
plt.title(f'Stance Classification (Accuracy: {acc_s:.1%})')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.show()

# ============================================================================
# PART 6: UNSUPERVISED MODEL - TOPIC MODELING (LDA)
# WHY: Discover themes without predefined categories
# METHOD: Latent Dirichlet Allocation
# ============================================================================

print("\n" + "="*70)
print("TOPIC MODELING (Unsupervised - LDA)")
print("="*70)

print("""
LDA (Latent Dirichlet Allocation):
- Discovers hidden thematic structure
- No labeled data needed
- Each topic = distribution over words
- Each document = distribution over topics

USE CASE: Identify discussion themes (economy, healthcare, etc.)
""")

# LDA uses count data, not TF-IDF
count_vec = CountVectorizer(max_features=1000, min_df=2, max_df=0.8)
X_counts = count_vec.fit_transform(df['processed_text'])

n_topics = 5
lda_model = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=42,
    max_iter=50
)
lda_model.fit(X_counts)

print(f"\n✓ Trained LDA with {n_topics} topics")
print("\n### DISCOVERED TOPICS ###")

feature_names_lda = count_vec.get_feature_names_out()
for topic_idx, topic in enumerate(lda_model.components_):
    top_idx = topic.argsort()[-10:][::-1]
    top_words = [feature_names_lda[i] for i in top_idx]
    print(f"\nTopic {topic_idx + 1}: {', '.join(top_words)}")

# Assign dominant topic to each document
doc_topics = lda_model.transform(X_counts)
df['dominant_topic'] = doc_topics.argmax(axis=1)

print(f"\n### TOPIC DISTRIBUTION ###")
print(df['dominant_topic'].value_counts().sort_index())

plt.figure(figsize=(10, 5))
df['dominant_topic'].value_counts().sort_index().plot(kind='bar', color='teal', alpha=0.7)
plt.title('Distribution of Topics Across Posts')
plt.xlabel('Topic Number')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================================
# PART 7: SUMMARY AND ADAPTATION GUIDELINES
# ============================================================================

print("\n" + "="*70)
print("ANALYSIS COMPLETE - SUMMARY")
print("="*70)

summary = f"""
✓ Dataset: {len(df)} posts analyzed
✓ Sentiment model: {acc:.1%} accuracy
✓ Stance model: {acc_s:.1%} accuracy  
✓ Topic modeling: {n_topics} themes discovered

METHODOLOGICAL STRENGTHS:
+ Simple, interpretable models
+ Train-test split prevents overfitting
+ Feature importance analysis
+ Documented limitations

LIMITATIONS:
- Synthetic data (real discourse more complex)
- Binary classification oversimplifies nuance
- English-only (needs multilingual for Philippines)
- Static snapshot (discourse evolves)

PHILIPPINE CONTEXT ADAPTATION:
1. Multilingual: Handle English + Filipino/Taglish
   - Use language detection
   - Filipino stopwords: ['ang', 'ng', 'sa', 'na', 'mga', 'ay']
   - Consider mBERT for code-mixed text

2. Platform focus: Facebook dominates in PH
   
3. Local terminology: "senado", "malacanang", "barangay"

RESPONSIBLE SCALING:
1. Retrain models monthly
2. Human validation by political scientists
3. Monitor bias and fairness
4. Compliance: Data Privacy Act of 2012
5. Dashboard: Plotly Dash or Streamlit
6. Storage: PostgreSQL + MongoDB

ETHICAL CHECKLIST:
✓ Purpose: Analysis, not manipulation
✓ No individual targeting
✓ Regular bias audits
✓ Transparent limitations
✓ Compliance with platform ToS

USE FOR:
✓ Understanding aggregate discourse patterns
✓ Academic research
✓ Informing policy makers

NOT FOR:
✗ Micro-targeting voters
✗ Opinion manipulation
✗ Individual profiling
✗ Campaign optimization
"""

print(summary)
print("\n" + "="*70)
print("PROTOTYPE COMPLETE")
print("="*70)