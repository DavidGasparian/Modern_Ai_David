from nltk.stem import WordNetLemmatizer

words = ['writing', 'calves', 'be', 'branded', 'horse', 'randomize', 'possibly',
         'provision', 'hospital', 'kept', 'scratchy', 'code', 'singing', 'sang', 'singer']
lem = WordNetLemmatizer()
print(f"{'INPUT':<12}{'NOUN':<12}{'VERB':<12}")
print('-' * 36)
for w in words:
    print(f"{w:<12}{lem.lemmatize(w, pos='n'):<12}{lem.lemmatize(w, pos='v'):<12}")
