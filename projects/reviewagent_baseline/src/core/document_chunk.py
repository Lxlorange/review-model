"""
Document Chunking Module
-------------------------

Provides document analysis and chunking capabilities for large documents.

Following harness philosophy:
- Code provides capabilities
- AI decides workflow
"""

import re
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class DocumentInfo:
    """Document metadata information"""
    total_chars: int
    total_words: int
    total_lines: int
    estimated_pages: int
    suggested_chunks: int
    file_path: str
    file_name: str


@dataclass
class DocumentChunk:
    """A single chunk of document"""
    chunk_id: str
    chunk_index: int
    content: str
    start_line: int
    end_line: int
    char_count: int
    word_count: int
    strategy: str


def get_document_info(doc_path: str) -> DocumentInfo:
    """
    Get document metadata information.
    
    Args:
        doc_path: Path to the document file
        
    Returns:
        DocumentInfo object with metadata
    """
    path = Path(doc_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {doc_path}")
    
    content = path.read_text(encoding="utf-8")
    
    total_chars = len(content)
    total_lines = content.count('\n') + 1
    
    words = re.findall(r'\b\w+\b', content)
    total_words = len(words)
    
    # 基础估算：标准文件正文一页约 800-1000 字（含排版空白）
    estimated_pages = max(1, total_lines // 40)
    avg_chars_per_page = 900
    estimated_pages = max(estimated_pages, total_chars // avg_chars_per_page)
    
    # 结构化文档附加页数：标准文件含封面、表格、脚注等排版因素
    table_rows = len(re.findall(r'^\|', content, re.MULTILINE))
    estimated_pages += table_rows // 15  # 每约15行表数据加1页
    heading_count = len(re.findall(r'^[1-9]\d*\s', content, re.MULTILINE))
    if heading_count > 3:
        estimated_pages += 2  # 多章节文档附加封面+目次+前言
    estimated_pages = max(1, estimated_pages)
    
    if estimated_pages <= 5:
        suggested_chunks = 1
    elif estimated_pages <= 20:
        suggested_chunks = 2
    elif estimated_pages <= 50:
        suggested_chunks = 3
    else:
        suggested_chunks = max(3, estimated_pages // 15)
    
    return DocumentInfo(
        total_chars=total_chars,
        total_words=total_words,
        total_lines=total_lines,
        estimated_pages=estimated_pages,
        suggested_chunks=suggested_chunks,
        file_path=str(path),
        file_name=path.name,
    )


def chunk_by_lines(content: str, lines_per_chunk: int = 100) -> List[DocumentChunk]:
    """
    Split document by line count.
    
    Args:
        content: Document content
        lines_per_chunk: Approximate lines per chunk
        
    Returns:
        List of DocumentChunk
    """
    lines = content.split('\n')
    chunks = []
    
    for i, start in enumerate(range(0, len(lines), lines_per_chunk)):
        end = min(start + lines_per_chunk, len(lines))
        chunk_lines = lines[start:end]
        chunk_content = '\n'.join(chunk_lines)
        
        words = re.findall(r'\b\w+\b', chunk_content)
        
        chunk = DocumentChunk(
            chunk_id=f"chunk_{i+1}",
            chunk_index=i,
            content=chunk_content,
            start_line=start + 1,
            end_line=end,
            char_count=len(chunk_content),
            word_count=len(words),
            strategy="by_lines",
        )
        chunks.append(chunk)
    
    return chunks


def chunk_by_chapters(content: str) -> List[DocumentChunk]:
    """
    Split document by chapter/section boundaries.
    
    Looks for patterns like:
    - "1 范围", "2 规范性引用文件"
    - "第1章", "第2章"
    - "附录A", "附录B"
    - "前言", "目次"
    
    Args:
        content: Document content
        
    Returns:
        List of DocumentChunk
    """
    lines = content.split('\n')
    
    chapter_patterns = [
        r'^\d+\s+[\u4e00-\u9fff]',
        r'^第\d+章',
        r'^附录\s*[A-Z]',
        r'^前言$',
        r'^目次$',
        r'^范围$',
        r'^参考文献$',
    ]
    
    chapter_indices = [0]
    
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        for pattern in chapter_patterns:
            if re.match(pattern, line_stripped):
                if i > 0:
                    chapter_indices.append(i)
                break
    
    chapter_indices = sorted(list(set(chapter_indices)))
    chapter_indices.append(len(lines))
    
    chunks = []
    
    for i in range(len(chapter_indices) - 1):
        start = chapter_indices[i]
        end = chapter_indices[i + 1]
        chunk_lines = lines[start:end]
        chunk_content = '\n'.join(chunk_lines)
        
        words = re.findall(r'\b\w+\b', chunk_content)
        
        chunk = DocumentChunk(
            chunk_id=f"chunk_{i+1}",
            chunk_index=i,
            content=chunk_content,
            start_line=start + 1,
            end_line=end,
            char_count=len(chunk_content),
            word_count=len(words),
            strategy="by_chapter",
        )
        chunks.append(chunk)
    
    min_chunk_size = 500
    merged_chunks = []
    current_content = ""
    current_start = 1
    chunk_idx = 0
    
    for chunk in chunks:
        if len(current_content) + len(chunk.content) < min_chunk_size and merged_chunks:
            current_content += "\n" + chunk.content
        else:
            if current_content:
                words = re.findall(r'\b\w+\b', current_content)
                merged_chunks.append(DocumentChunk(
                    chunk_id=f"chunk_{chunk_idx+1}",
                    chunk_index=chunk_idx,
                    content=current_content,
                    start_line=current_start,
                    end_line=chunk.start_line - 1,
                    char_count=len(current_content),
                    word_count=len(words),
                    strategy="by_chapter_merged",
                ))
                chunk_idx += 1
            current_content = chunk.content
            current_start = chunk.start_line
    
    if current_content:
        words = re.findall(r'\b\w+\b', current_content)
        merged_chunks.append(DocumentChunk(
            chunk_id=f"chunk_{chunk_idx+1}",
            chunk_index=chunk_idx,
            content=current_content,
            start_line=current_start,
            end_line=len(lines),
            char_count=len(current_content),
            word_count=len(words),
            strategy="by_chapter_merged",
        ))
    
    return merged_chunks if merged_chunks else chunks


def chunk_by_word_count(content: str, words_per_chunk: int = 5000) -> List[DocumentChunk]:
    """
    Split document by approximate word count.
    
    Args:
        content: Document content
        words_per_chunk: Approximate words per chunk
        
    Returns:
        List of DocumentChunk
    """
    words = re.findall(r'\S+', content)
    lines = content.split('\n')
    
    chunks = []
    current_words = []
    current_line = 1
    word_count = 0
    
    for i, word in enumerate(words):
        current_words.append(word)
        if '\n' in word:
            current_line += word.count('\n')
        
        if len(current_words) >= words_per_chunk or i == len(words) - 1:
            chunk_content = ' '.join(current_words)
            chunk_words = re.findall(r'\b\w+\b', chunk_content)
            
            chunk = DocumentChunk(
                chunk_id=f"chunk_{len(chunks)+1}",
                chunk_index=len(chunks),
                content=chunk_content,
                start_line=max(1, current_line - len(current_words) // 2),
                end_line=current_line,
                char_count=len(chunk_content),
                word_count=len(chunk_words),
                strategy="by_word",
            )
            chunks.append(chunk)
            current_words = []
    
    return chunks


def chunk_document(
    doc_path: str,
    strategy: str = "auto",
    chunk_size: int = None,
    num_chunks: int = None,
) -> List[DocumentChunk]:
    """
    Split a document into chunks using the specified strategy.
    
    Args:
        doc_path: Path to the document
        strategy: Chunking strategy:
            - "auto": Automatically choose best strategy
            - "by_chapter": Split by chapter/section boundaries
            - "by_lines": Split by line count
            - "by_word": Split by word count
        chunk_size: Size per chunk (lines for by_lines, words for by_word)
        num_chunks: Number of chunks to create (alternative to chunk_size)
        
    Returns:
        List of DocumentChunk objects
    """
    path = Path(doc_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {doc_path}")
    
    content = path.read_text(encoding="utf-8")
    info = get_document_info(doc_path)
    
    if strategy == "auto":
        if info.estimated_pages <= 5:
            return [DocumentChunk(
                chunk_id="chunk_1",
                chunk_index=0,
                content=content,
                start_line=1,
                end_line=info.total_lines,
                char_count=info.total_chars,
                word_count=info.total_words,
                strategy="single",
            )]
        else:
            return chunk_by_chapters(content)
    
    elif strategy == "by_chapter":
        return chunk_by_chapters(content)
    
    elif strategy == "by_lines":
        lines_per_chunk = chunk_size or 100
        if num_chunks:
            lines_per_chunk = max(50, info.total_lines // num_chunks)
        return chunk_by_lines(content, lines_per_chunk)
    
    elif strategy == "by_word":
        words_per_chunk = chunk_size or 5000
        if num_chunks:
            words_per_chunk = max(1000, info.total_words // num_chunks)
        return chunk_by_word_count(content, words_per_chunk)
    
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")


def merge_findings(
    findings_list: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Merge findings from multiple chunk reviews into a single list.
    
    Args:
        findings_list: List of findings lists from each chunk review
        
    Returns:
        Merged and deduplicated findings list
    """
    all_findings = []
    seen = set()
    
    for findings in findings_list:
        if not findings:
            continue
        for f in findings:
            if not isinstance(f, dict):
                continue
            
            key_parts = [
                str(f.get("chapter", "")),
                str(f.get("original_text", "")),
                str(f.get("problem", "")),
            ]
            key = "|".join(key_parts)[:200]
            
            if key not in seen:
                seen.add(key)
                all_findings.append(f)
    
    all_findings.sort(key=lambda x: (
        str(x.get("chapter", "")),
        x.get("severity", ""),
    ))
    
    return all_findings


def document_info_to_json(info: DocumentInfo) -> str:
    """Convert DocumentInfo to JSON string for tool output."""
    return json.dumps(asdict(info), ensure_ascii=False, indent=2)


def chunks_to_json(chunks: List[DocumentChunk]) -> str:
    """Convert chunks list to JSON string for tool output."""
    result = {
        "total_chunks": len(chunks),
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "chunk_index": c.chunk_index,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "char_count": c.char_count,
                "word_count": c.word_count,
                "strategy": c.strategy,
                "content_preview": c.content[:200] + "..." if len(c.content) > 200 else c.content,
            }
            for c in chunks
        ],
        "full_contents": [
            {
                "chunk_id": c.chunk_id,
                "content": c.content,
            }
            for c in chunks
        ],
    }
    return json.dumps(result, ensure_ascii=False, indent=2)
