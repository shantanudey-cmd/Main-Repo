from sklearn.feature_extraction.text import TfidfVectorizer

# A small corpus: each string is one document.
corpus = [
	"The cat sat on the mat",
	"The dog sat on the log",
	"Cats and dogs are great pets",
]

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(corpus)

terms = vectorizer.get_feature_names_out()
print("Vocabulary:", terms.tolist())
for document_number, row in enumerate(tfidf_matrix.toarray(), start=1):
	scores = {term: round(score, 3) for term, score in zip(terms, row) if score > 0}
	print(f"Document {document_number}: {scores}")
