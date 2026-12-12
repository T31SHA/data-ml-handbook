"""Compare a majority baseline with a TF-IDF logistic text classifier on seeded synthetic reviews."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(7)
topics = ["delivery", "support", "the product", "the app", "packaging", "billing"]
pos = ["was quick", "was helpful", "works well", "felt reliable", "was excellent", "was easy"]
neg = ["was late", "was unhelpful", "failed", "felt unreliable", "was terrible", "was confusing"]
fillers = ["overall", "this time", "as usual", "honestly", "again", ""]

def review(label):
    words = pos if label else neg
    other = neg if label else pos
    parts = [rng.choice(topics), rng.choice(words)]
    if rng.random() < 0.35:  # mixed review: a contrary clause adds noise
        parts += ["but", rng.choice(topics), rng.choice(other)]
    parts.append(rng.choice(fillers))
    return " ".join(p for p in parts if p)

labels = rng.integers(0, 2, 600)
flip = rng.random(600) < 0.08  # 8% label noise
texts = [review(int(y)) for y in labels]
labels = np.where(flip, 1 - labels, labels)

train_text, test_text, train_y, test_y = train_test_split(
    texts, labels, test_size=0.25, random_state=7, stratify=labels
)
majority = np.bincount(train_y).argmax()
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2),
    LogisticRegression(C=2.0, max_iter=1000),
).fit(train_text, train_y)
pred = model.predict(test_text)
print(f"train/test documents: {len(train_text)}/{len(test_text)}")
print(f"majority accuracy: {accuracy_score(test_y, np.full(len(test_y), majority)):.3f}")
print(f"TF-IDF logistic accuracy: {accuracy_score(test_y, pred):.3f}")
print(f"TF-IDF logistic macro F1: {f1_score(test_y, pred, average='macro'):.3f}")
vec, clf = model.named_steps["tfidfvectorizer"], model.named_steps["logisticregression"]
names = vec.get_feature_names_out(); order = np.argsort(clf.coef_[0])
print("most negative features:", ", ".join(names[order[:4]]))
print("most positive features:", ", ".join(names[order[-4:][::-1]]))
