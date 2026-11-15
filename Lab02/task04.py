from nltk.corpus import brown
from text_chunker import chunker

N, M = 12000, 700
text = ' '.join(brown.words()[:N])
chunks = chunker(text, M)
print(f"N = {N} слов, M = {M} слов в чанке, получено чанков: {len(chunks)}\n")
for i, c in enumerate(chunks[:20], 1):
    print(f"Chunk {i} ({len(c.split(' '))} слов) ==> {c[:50]}")
