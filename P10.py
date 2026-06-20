from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

reader = PdfReader("IPC-50-section.pdf")
text = " ".join(p.extract_text() for p in reader.pages)

docs = ["Section " + d.strip() for d in text.split("Section") if len(d.strip()) > 30]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(docs)

while True:
    q = input("You: ")
    if q == "exit":
        break
    print(docs[cosine_similarity(model.encode([q]), embeddings)[0].argmax()])
