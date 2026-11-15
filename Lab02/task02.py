from nltk.stem.porter import PorterStemmer
from nltk.stem.lancaster import LancasterStemmer
from nltk.stem.snowball import SnowballStemmer

words = ['writing', 'calves', 'be', 'branded', 'horse', 'randomize', 'possibly',
         'provision', 'hospital', 'kept', 'scratchy', 'code', 'singing', 'sang', 'singer']
st = [PorterStemmer(), LancasterStemmer(), SnowballStemmer('english')]
print(f"{'INPUT':<12}{'PORTER':<12}{'LANCASTER':<12}{'SNOWBALL':<12}")
print('-' * 48)
for w in words:
    print(f"{w:<12}" + "".join(f"{s.stem(w):<12}" for s in st))
