from nltk.tokenize import sent_tokenize, word_tokenize, WordPunctTokenizer

text = ("Dr. Smith doesn't like hot weather, but he moved to Miami in 2020. "
        "\"It's cheaper than New York!\" he said. Isn't that surprising? "
        "His e-mail is smith@example.com, and he pays $1,200 a month.")
print("Исходный текст:\n", text, "\n")
print("sent_tokenize:")
for i, s in enumerate(sent_tokenize(text), 1): print(f"  {i}: {s}")
w = word_tokenize(text)
print("\nword_tokenize (%d токенов):\n" % len(w), w)
p = WordPunctTokenizer().tokenize(text)
print("\nWordPunctTokenizer (%d токенов):\n" % len(p), p)
print("\nТокены, различающиеся между word_tokenize и WordPunctTokenizer:")
print("  только в word_tokenize:", sorted(set(w) - set(p)))
print("  только в WordPunct:   ", sorted(set(p) - set(w)))
