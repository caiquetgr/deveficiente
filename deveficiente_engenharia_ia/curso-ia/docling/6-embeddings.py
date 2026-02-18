import json

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from qdrant_client import QdrantClient, models
from transformers import AutoTokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 300  # o máximo do all-MiniLM é 512, mas vamos deixar uma janela de distancia para garantir

converter = DocumentConverter()

result = converter.convert("./2408.09869.pdf")
document = result.document

# Descobrindo o tamanho máximo de tokens que o tokenizer aceita
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print(tokenizer.model_max_length)

tokenizer = HuggingFaceTokenizer(
    tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME),
    max_tokens=MAX_TOKENS,
)

chunker = HybridChunker(
    tokenizer=tokenizer,
    max_tokens=MAX_TOKENS,
    merge_peers=True,  # Faz com que os elementos adjacentes do mesmo nível hierarquico do documento sejam mesclados, sempre que possível
)

chunks = list(chunker.chunk(document))

paper_title = ""
paper_url = ""

with open("./test_output/docling_paper_metadata.jsonl", "r") as f:
    for line in f:
        doc = json.loads(line)
        for extraction in doc.get("extractions", []):
            extraction_class = extraction.get("extraction_class")
            extraction_text = extraction.get("extraction_text")

            if extraction_class == "title" and paper_title == "":
                paper_title = extraction_text

            if extraction_class == "url" and paper_url == "":
                paper_url = extraction_text

metadata_document_info = {
    "title": paper_title,
    "url": paper_url,
}

# É de suma importância que os modelos utilizados para tokenização
# e embedding sejam iguais, para que estejam alinhados com relação
# a tamanho de vetor, máximo de tokens, etc

qdrant = QdrantClient(path="db/data")
qdrant.create_collection(
    collection_name="docling_paper",
    vectors_config=models.VectorParams(
        size=qdrant.get_embedding_size(MODEL_NAME),
        distance=models.Distance.COSINE,
    ),
)

payload = []
embed = []
ids = []

for idx, chunk in enumerate(chunks):
    payload.append({"text": chunk.text, "metadata": metadata_document_info})
    embed.append(models.Document(text=chunk.text, model=MODEL_NAME))
    ids.append(idx)

qdrant.upload_collection(
    collection_name="docling_paper",
    vectors=embed,
    ids=ids,
    payload=payload,
)

result = qdrant.query_points(
    collection_name="docling_paper",
    query=models.Document(
        text="what is docling?",
        model=MODEL_NAME,
    ),
)

result.points
result.points[0].payload["text"]
result.points[0].payload["metadata"]
