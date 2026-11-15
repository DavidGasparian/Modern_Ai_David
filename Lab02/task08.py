from nltk.corpus import movie_reviews
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy as nltk_accuracy
from nltk.tokenize import word_tokenize

def extract_features(words):
    return dict([(word, True) for word in words])

fileids_pos = movie_reviews.fileids('pos')
fileids_neg = movie_reviews.fileids('neg')
features_pos = [(extract_features(movie_reviews.words(fileids=[f])), 'Positive') for f in fileids_pos]
features_neg = [(extract_features(movie_reviews.words(fileids=[f])), 'Negative') for f in fileids_neg]
num_pos = int(0.8 * len(features_pos)); num_neg = int(0.8 * len(features_neg))
features_train = features_pos[:num_pos] + features_neg[:num_neg]
features_test = features_pos[num_pos:] + features_neg[num_neg:]
print("Размер обучающей выборки:", len(features_train), " тестовой:", len(features_test))
clf = NaiveBayesClassifier.train(features_train)
print("Точность классификатора: %.2f%%" % (100 * nltk_accuracy(clf, features_test)))
print("\n20 наиболее информативных слов:")
for i, (w, _) in enumerate(clf.most_informative_features(20), 1):
    print(f"  {i:>2}. {w}")
print()
clf.show_most_informative_features(20)

reviews = [
    "The movie was a brilliant masterpiece with wonderful acting and a touching story",
    "This is the worst film I have ever seen, boring, stupid and a complete waste of time",
    "The director created an amazing, entertaining and beautiful picture",
    "Terrible plot, awful dialogue and bad acting ruined the whole movie",
    "A fascinating and powerful drama, I enjoyed every minute of it",
    "The film was dull, predictable and ridiculous",
]
print("\nТональность тестовых отзывов:")
for r in reviews:
    probs = clf.prob_classify(extract_features(word_tokenize(r.lower())))
    pred = probs.max()
    print(f"\nReview: {r}")
    print("  Probabilities:", {l: round(probs.prob(l), 4) for l in probs.samples()})
    print("  Predicted:", pred)
