import nltk
from nltk import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem.porter import *
nltk.download('gutenberg')
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
import gensim
from gensim.models.phrases import Phraser, Phrases
from gensim.models.word2vec import Word2Vec

from sklearn.manifold import TSNE

import pandas as pd
from nltk.corpus import gutenberg
print(gutenberg.fileids())
print(len(gutenberg.words()))
#Tokenization
gberg_sent_tokens = sent_tokenize(gutenberg.raw())
print(gberg_sent_tokens[0])
print(gberg_sent_tokens[1])
tokens = word_tokenize(gberg_sent_tokens[1])
print(tokens)
print(tokens[14])
#In one sentence word and sentence tokenize
gberg_sents = gutenberg.sents()
print(gberg_sents[1])
#convert all words to lower case
gberg_words = [word.lower() for word in gutenberg.words()]
print(gberg_words[14])
low =[w.lower() for w in gberg_sents[4]]
print(low)
#removing Stop words
import string
stpwrds = stopwords.words('english') + list(string.punctuation)
print(stpwrds)
gberg_clean_words = [word for word in gberg_words if word not in stpwrds]
print(gberg_clean_words[14])
gberg_clean_sents = [[word for word in sent if word not in stpwrds] for sent in gberg_sents]
print(gberg_clean_sents[4])
#Stemming
stemmer = PorterStemmer()
gberg_stemmed_words = [stemmer.stem(word.lower()) for word in gberg_clean_words]
print(gberg_stemmed_words[14])
gberg_stemmed_sents = [[stemmer.stem(word.lower()) for word in sent] for sent in gberg_clean_sents]
print("Stemmed sentences:", gberg_stemmed_sents[4])
#lemmatization
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
gberg_lemmatized_words = [lemmatizer.lemmatize(word.lower()) for word in gberg_clean_words]     
print("Lemmatized words:", gberg_lemmatized_words[14])
gberg_lemmatized_sents = [[lemmatizer.lemmatize(word.lower()) for word in sent] for sent in gberg_clean_sents]  
print("Lemmatized sentences:", gberg_lemmatized_sents[4])
from nltk.corpus import gutenberg
#Handling n-grams
phrases = Phrases(gberg_sents)
bigram = Phraser(phrases)
print("Bigram:", bigram[gberg_sents[4]])
tokenized_sentence = "Jon lives in New York City".split()
print("Tokenized sentence:", tokenized_sentence)
bigrams = bigram[tokenized_sentence]  
#Removing capitalization and punctuation from Project Gutenberg corpus
lower_sents = []
for s in gberg_sents:
    lower_sents.append([w.lower() for w in s if w.lower()
                        not in list(string.punctuation)])
lower_bigram = Phraser(Phrases(lower_sents))
lower_bigram = Phraser(Phrases(lower_sents,
                               min_count=32, threshold=64))
clean_sents = []
import pandas as pd
for s in lower_sents:
    clean_sents.append(lower_bigram[s])  
model = Word2Vec(sentences=clean_sents, vector_size=32,
                 sg=1, window=10, epochs=5,
                 min_count=10, workers=4)
model.save('clean_gutenberg_model.w2v')
model = gensim.models.Word2Vec.load('clean_gutenberg_model.w2v')
model.wv.most_similar('father', topn=3)
model.wv.similarity('father','dog')
model.wv.most_similar(positive=['father','woman'], negative=['man'])
model.wv.most_similar(positive=['husband','woman'], negative=['man'])
tsne = TSNE(n_components=2, max_iter=1000)
tokens = model.wv.index_to_key
X_2d = tsne.fit_transform(model.wv[tokens])
coords_df = pd.DataFrame(X_2d, columns=['x','y'])
coords_df['token'] = tokens