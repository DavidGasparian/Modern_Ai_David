import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import brown
from text_chunker import chunker

N, M = 2000, 400
chunks = chunker(' '.join(brown.words()[:N]), M)
items = [{'index': i, 'text': c} for i, c in enumerate(chunks)]
cv = CountVectorizer(min_df=4)
mat = cv.fit_transform([it['text'] for it in items])
vocab = np.array(cv.get_feature_names_out())
print(f"N={N}, M={M}, чанков: {len(chunks)}")
print("Размер терм-документной матрицы:", mat.shape)
print("\nСловарь (min_df=4):\n", list(vocab))
print("\nТерм-документная матрица:")
print(f"{'':<8}" + "".join(f"{v:<13}" for v in vocab))
print("\nТерм-документная матрица:")
header = f"{'Слово':<15} | " + " | ".join(f"Doc {i:<3}" for i in range(mat.shape[0]))
print(header)
print("-" * len(header))
for word_idx, word in enumerate(vocab):
    word_counts = mat[:, word_idx].toarray().flatten()
    row_str = f"{word:<15} | " + " | ".join(f"{int(count):<5}" for count in word_counts)
    print(row_str)
cv2 = CountVectorizer()
m2 = cv2.fit_transform([it['text'] for it in items])
print("\nБез ограничений по частоте: матрица", m2.shape, ", доля нулей: %.1f%%" % (100 * (1 - m2.nnz / (m2.shape[0] * m2.shape[1]))))
tot = np.asarray(m2.sum(axis=0)).ravel(); names = cv2.get_feature_names_out()
print("Топ-10 слов по частоте:", [(names[i], int(tot[i])) for i in tot.argsort()[::-1][:10]])
