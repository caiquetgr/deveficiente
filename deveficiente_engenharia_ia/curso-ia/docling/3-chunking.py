from docling.document_converter import DocumentConverter
from docling.chunking import HierarchicalChunker

converter = DocumentConverter()

# result = converter.convert("./2408.09869.pdf")
result = converter.convert("https://arxiv.org/pdf/2408.09869")
document = result.document

# O HierarchicalChunkger respeita a hierarquia do documento
chunker = HierarchicalChunker()
chunks = list(chunker.chunk(document))
