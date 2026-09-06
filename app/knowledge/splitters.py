"""文本切分器。"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_splitter(
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str],
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
    )
