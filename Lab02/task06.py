import os
import sklearn.datasets._twenty_newsgroups as ngrp
from sklearn.datasets import fetch_20newsgroups, load_files, get_data_home
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfTransformer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data_home = get_data_home()
cache_path = os.path.join(data_home, "20news-bydate.pkz")
if os.path.exists(cache_path):
    try: os.remove(cache_path)
    except: pass

def patched_download(target_dir, cache_path, n_retries, delay, *args, **kwargs):
    import urllib.request
    import tarfile
    url = "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz"
    train_path = os.path.join(target_dir, "20news-bydate-train")
    archive_path = os.path.join(target_dir, "20news-bydate.tar.gz")
    os.makedirs(target_dir, exist_ok=True)
    if not os.path.exists(archive_path) and not os.path.exists(train_path):
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(archive_path, 'wb') as out_file:
            out_file.write(response.read())
    if os.path.exists(archive_path) and not os.path.exists(train_path):
        with tarfile.open(archive_path, "r:gz") as fp:
            fp.extractall(path=target_dir)
        try: os.remove(archive_path)
        except: pass
    return dict(
        train=load_files(train_path, encoding="latin1"),
        test=load_files(os.path.join(target_dir, "20news-bydate-test"), encoding="latin1")
    )
ngrp._download_20newsgroups = patched_download

newsgroups_train = fetch_20newsgroups(subset='train', categories=[
    'talk.politics.mideast', 'rec.motorcycles', 'sci.space', 'rec.sport.baseball', 'comp.graphics'
], random_state=42)

docs = newsgroups_train.data
tgt = [newsgroups_train.target_names[t] for t in newsgroups_train.target]
N = len(docs)

category_map = {'talk.politics.mideast': 'Politics', 'rec.motorcycles': 'Motorcycles',
                'sci.space': 'Space', 'rec.sport.baseball': 'Baseball', 'comp.graphics': 'Graphics'}
print("Категории:", category_map)

idx = [i for i in range(N) if tgt[i] in category_map]
train_docs = [docs[i] for i in idx]
train_y = [tgt[i] for i in idx]

print("Размер обучающей выборки:", len(train_docs))

cv = CountVectorizer()
train_counts = cv.fit_transform(train_docs)
print("Размер матрицы счётчиков:", train_counts.shape)

tfidf = TfidfTransformer()
train_tfidf = tfidf.fit_transform(train_counts)

clf = MultinomialNB().fit(train_tfidf, train_y)

tests = [
    "The pitcher threw a fastball and the batter hit a home run in the ninth inning",
    "The Hubble telescope sent new images of a distant galaxy from orbit around the Earth",
    "The government of Israel and Palestine signed a new peace agreement in the Middle East",
    "I rendered the 3D model with ray tracing and saved the image in JPEG format",
    "My Harley has a new engine and I changed the oil before riding on the highway",
    "NASA plans to launch a rocket to the Moon next year",
]

pred = clf.predict(tfidf.transform(cv.transform(tests)))
print("\nРезультаты:")
for s, p in zip(tests, pred):
    print(f"Input: {s}\n -> {category_map[p]} ({p})")

Xtr, Xte, ytr, yte = train_test_split(train_docs, train_y, test_size=0.2, random_state=42, stratify=train_y)
cv_h = CountVectorizer(); tf_h = TfidfTransformer()
Xtr_t = tf_h.fit_transform(cv_h.fit_transform(Xtr))
clf_h = MultinomialNB().fit(Xtr_t, ytr)
acc = accuracy_score(yte, clf_h.predict(tf_h.transform(cv_h.transform(Xte))))

print("\nТочность на отложенной выборке (20%%, %d документов): %.2f%%" % (len(yte), 100 * acc))