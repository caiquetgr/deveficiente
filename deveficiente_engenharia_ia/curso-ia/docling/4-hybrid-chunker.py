from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 300  # o máximo do all-MiniLM é 512, mas vamos deixar uma janela de distancia para garantir

converter = DocumentConverter()

result = converter.convert("https://arxiv.org/pdf/2408.09869")
document = result.document

# Descobrindo o tamanho máximo de tokens que o tokenizer aceita
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
print(tokenizer.model_max_length)

tokenizer = HuggingFaceTokenizer(
    tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL),
    max_tokens=MAX_TOKENS,
)

chunker = HybridChunker(
    tokenizer=tokenizer,
    max_tokens=MAX_TOKENS,
    merge_peers=True,  # Faz com que os elementos adjacentes do mesmo nível hierarquico do documento sejam mesclados, sempre que possível
)

chunks = list(chunker.chunk(document))

for i, chunk in enumerate(chunks):
    print(f"==={i}===\n")
    txt_tokens = tokenizer.count_tokens(chunk.text)
    print(f"chunk.text ({txt_tokens} tokens): \n{chunk.text!r}")

print(chunks[4].meta.doc_items[0].prov[0].page_no)
print(chunks[4].meta.headings)
