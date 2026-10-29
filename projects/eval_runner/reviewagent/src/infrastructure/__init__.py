# Infrastructure Layer
# 提供基础设施能力：文档解析、文件操作等

from .docx_parser import (
    read_docx,
    read_doc,
    read_pdf,
    read_file,
    read_document,
    extract_text_from_element,
    extract_table,
    get_numbering_definitions,
    get_style_numbering,
)

__all__ = [
    'read_docx',
    'read_doc',
    'read_pdf',
    'read_file',
    'read_document',
    'extract_text_from_element',
    'extract_table',
    'get_numbering_definitions',
    'get_style_numbering',
]
