from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from gensim import models, corpora

def load_data(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [l.strip() for l in f if l.strip()]

def process(texts):
    tokenizer = RegexpTokenizer(r'\w+')
    stop = set(stopwords.words('english'))
    stemmer = SnowballStemmer('english')
    out = []
    for t in texts:
        toks = tokenizer.tokenize(t.lower())
        toks = [x for x in toks if x not in stop]
        out.append([stemmer.stem(x) for x in toks])
    return out

texts = load_data('lab02_data.txt')
tokens = process(texts)
for i, t in enumerate(tokens, 1): print(i, t)
dict_tokens = corpora.Dictionary(tokens)
doc_term_mat = [dict_tokens.doc2bow(t) for t in tokens]
num_topics = 2
ldamodel = models.ldamodel.LdaModel(doc_term_mat, num_topics=num_topics, id2word=dict_tokens, passes=25, random_state=12)
print("\nТоп-5 слов каждой темы:")
for item in ldamodel.print_topics(num_topics=num_topics, num_words=5):
    print(f"Topic {item[0]}: {item[1]}")
print("\nРаспределение тем по документам:")
for i, d in enumerate(doc_term_mat, 1):
    print(i, [(t, round(float(p), 3)) for t, p in ldamodel.get_document_topics(d, minimum_probability=0)])
