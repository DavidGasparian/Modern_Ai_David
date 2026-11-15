import random
from nltk import NaiveBayesClassifier
from nltk.classify import accuracy as nltk_accuracy
from nltk.corpus import names

def gender_features(word, num_letters=2):
    return {'feature': word[-num_letters:].lower()}

male_list = [(n, 'male') for n in names.words('male.txt')]
female_list = [(n, 'female') for n in names.words('female.txt')]
data = male_list + female_list
random.seed(7)
random.shuffle(data)
print("Всего имён:", len(data), "(male: %d, female: %d)" % (len(male_list), len(female_list)))

input_names = ['Alexander', 'Daniel', 'Maria', 'Olga', 'Michael', 'Anna', 'Mark', 'Amelia', 'Clark', 'Genelia', 'Victoria', 'Nikita']
print("Тестовые имена:", input_names)
num_train = int(0.8 * len(data))
print("train: %d, test: %d\n" % (num_train, len(data) - num_train))
results = {}
for n in range(1, 6):
    train = [(gender_features(nm, n), g) for nm, g in data[:num_train]]
    test = [(gender_features(nm, n), g) for nm, g in data[num_train:]]
    clf = NaiveBayesClassifier.train(train)
    acc = nltk_accuracy(clf, test)
    results[n] = acc
    print(f"=== N = {n}: точность = {100 * acc:.2f}% ===")
    for nm in input_names:
        print(f"   {nm:<10} -> {clf.classify(gender_features(nm, n))}")
print("\nСводка точности:")
for n, a in results.items(): print(f"  N={n}: {100 * a:.2f}%")
print("Оптимальное N =", max(results, key=results.get))
