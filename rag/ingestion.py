"""
文档摄入模块
负责文档处理和入库逻辑
"""

import sys
import hashlib
from io import BytesIO
import re
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from .chunker import chunk_with_metadata
from .embedder import Embedder
from .vectordb import VectorDB
from config import DATA_DIR, SUPPORTED_FILE_TYPES, ENCODING
from typing import Optional, Dict, List
from tqdm import tqdm


class DocumentTextError(ValueError):
    """An actionable extraction message without library diagnostics or original text."""


def _read_docx_text(source: bytes) -> str:
    from itertools import groupby

    from docx import Document
    from docx.oxml.ns import qn

    # 按正文顺序遍历实际节点，嵌套表自然展开，合并单元格不会按网格重复。
    # 用段落节点分隔文字片段，保留 Paragraph.text 会跳过的行内控件内容。
    body = Document(BytesIO(source)).element.body
    run_tag = qn("w:r")
    nodes = body.iter(qn("w:p"), run_tag)
    paragraphs = []
    for tag, group in groupby(nodes, key=lambda node: node.tag):
        if tag == run_tag:
            text = "".join(run.text for run in group).strip()
            if text:
                paragraphs.append(text)
    if not paragraphs:
        raise DocumentTextError("DOCX 正文和表格中没有可提取的文本")
    return "\n\n".join(paragraphs)


def read_document_file(file_path: Path) -> str:
    """按扩展名读取文档文本，供同步和流式摄入共用。"""
    return extract_document(file_path.read_bytes(), file_path.suffix)


def extract_document(source: bytes, suffix: str) -> str:
    """从已固定的原件读取，解析和存档不能重新打开两次路径。"""
    suffix = suffix.lower()

    if suffix in {".md", ".txt"}:
        return source.decode(ENCODING).replace("\r\n", "\n").replace("\r", "\n")

    if suffix == ".pdf":
        return "\n\n".join(pdf_pages(source))

    if suffix == ".docx":
        return _read_docx_text(source)

    raise ValueError(f"不支持的文件类型: {suffix}")


def pdf_pages(source: bytes):
    """Keep page boundaries available to readers without guessing from whitespace."""
    from pypdf import PdfReader

    pages = PdfReader(BytesIO(source)).pages
    if not pages:
        raise DocumentTextError("PDF 没有可读取的页面")
    for index in range(len(pages)):
        try:
            text = (pages[index].extract_text() or "").strip()
        except Exception as exc:
            raise DocumentTextError(f"PDF 第 {index + 1} 页文本提取失败") from exc
        if not text:
            raise DocumentTextError(f"PDF 第 {index + 1} 页没有可提取的文本，扫描页请先进行 OCR")
        yield text


def build_document_id(filename: str, category: str = "uncategorized") -> str:
    """生成稳定且安全的文档 ID 前缀，避免同名文件或特殊字符导致冲突。"""
    stem = Path(filename).stem
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "document"
    digest = hashlib.sha1(f"{category}:{filename}".encode("utf-8")).hexdigest()[:8]
    return f"{safe_stem}_{digest}"


class DocumentIngestion:
    """
    文档摄入器
    负责文档的读取、分块、向量化和入库
    """

    def __init__(self, vectordb: Optional[VectorDB] = None,
                 embedder: Optional[Embedder] = None):
        """
        初始化文档摄入器

        参数:
            vectordb: VectorDB - 向量数据库实例
            embedder: Embedder - 向量化器实例
        """
        self.vectordb = vectordb or VectorDB()
        self.embedder = embedder or Embedder()

        # 确保集合已创建
        self.vectordb.get_collection()

    def ingest_text(self, text: str, doc_id: str,
                    metadata: Optional[Dict] = None,
                    chunk_size: int = None, chunk_overlap: int = None,
                    replace_existing: bool = False):
        """
        摄入单个文本

        参数:
            text: str - 文本内容
            doc_id: str - 文档ID前缀
            metadata: Dict - 元数据（可选）
            chunk_size: int - 块大小（可选）
            chunk_overlap: int - 重叠大小（可选）

        返回:
            int - 添加的块数量
        """
        if not text or not text.strip():
            return 0

        # 旧脚本没有活动版本事务，不能用删除补偿或依赖 Chroma 忽略重复 ID。
        collection = self.vectordb.get_collection()
        if collection.get(where={"doc_key": doc_id}, include=[])['ids'] or (
            replace_existing and metadata and metadata.get("file") and
            collection.get(where={"file": metadata["file"]}, include=[])['ids']
        ):
            raise ValueError("旧索引已有该文档，请在工作区按版本替换或使用独立空集合")

        # 1. 分块（结构感知切分 + header 元数据）
        chunk_pairs = [
            pair for pair in chunk_with_metadata(text, size=chunk_size, overlap=chunk_overlap)
            if pair[0].strip()
        ]
        if not chunk_pairs:
            return 0

        # 2. 向量化（文档侧编码，不加查询前缀）
        chunks = [pair[0] for pair in chunk_pairs]
        embeddings = self.embedder.encode_documents(chunks, to_list=True)

        # 3. 准备数据：base 元数据 + 每块的 header 元数据 + 定位元数据
        # doc_key / seq / total_chunks 必须进 metadata：Chroma 的 where 只能查
        # metadata，无法对 id 做前缀或范围查询，因此"取同文档相邻 chunk"
        # （用于跨越分块边界补全被切断的语义）依赖这三个字段。
        base_meta = metadata or {}
        total = len(chunks)
        ids = [f"{doc_id}_chunk_{i}" for i in range(total)]
        metadatas = [
            {
                **base_meta,
                **pair[1],
                "doc_key": doc_id,
                "seq": i,
                "total_chunks": total,
            }
            for i, pair in enumerate(chunk_pairs)
        ]

        # 4. 入库
        self.vectordb.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )

        return len(chunks)

    def ingest_file(self, file_path: str, category: Optional[str] = None,
                    original_filename: Optional[str] = None) -> int:
        """
        摄入单个文件

        参数:
            file_path: str - 文件路径
            category: str - 类别（可选）
            original_filename: str - 原始文件名（用于上传临时文件时保留原名）

        返回:
            int - 添加的块数量
        """
        file_path = Path(file_path)

        # 检查文件类型
        if file_path.suffix.lower() not in SUPPORTED_FILE_TYPES:
            print(f"[warn] 跳过不支持的文件类型: {file_path}")
            return 0

        # 读取文件
        try:
            content = read_document_file(file_path)
        except Exception as e:
            print(f"[!!] 读取文件失败 {file_path}: {e}")
            return 0

        # 准备元数据，上传临时文件时使用原始文件名。
        display_name = original_filename or file_path.name
        metadata = {
            "file": display_name,
            "category": category or "uncategorized"
        }

        # 摄入
        doc_id = build_document_id(display_name, metadata["category"])
        chunk_count = self.ingest_text(
            content,
            doc_id,
            metadata,
            replace_existing=True,
        )

        return chunk_count

    def ingest_directory(self, directory_path: str = None,
                         recursive: bool = True) -> Dict:
        """
        摄入整个目录的文档

        参数:
            directory_path: str - 目录路径（默认使用 DATA_DIR）
            recursive: bool - 是否递归处理子目录

        返回:
            Dict - 统计信息
        """
        if directory_path is None:
            directory_path = DATA_DIR

        directory_path = Path(directory_path)

        if not directory_path.exists():
            raise FileNotFoundError(f"目录不存在: {directory_path}")

        print(f"开始摄入文档: {directory_path}")
        print("=" * 70)

        stats = {
            "total_files": 0,
            "total_chunks": 0,
            "success_files": 0,
            "failed_files": 0,
            "categories": {}
        }

        # 遍历目录
        if recursive:
            # 递归处理：每个子目录作为一个类别
            for category_dir in directory_path.iterdir():
                if not category_dir.is_dir():
                    continue

                category = category_dir.name
                print(f"\n处理类别: {category}")

                file_list = list(category_dir.glob("*"))
                file_count = 0
                chunk_count = 0

                for file_path in file_list:
                    if file_path.is_file() and file_path.suffix in SUPPORTED_FILE_TYPES:
                        print(f"  {file_path.name}", end="")

                        try:
                            chunks = self.ingest_file(str(file_path), category)
                            print(f" ({chunks} chunks) [OK]")

                            file_count += 1
                            chunk_count += chunks
                            stats["success_files"] += 1

                        except Exception as e:
                            print(f" [!!] 失败: {e}")
                            stats["failed_files"] += 1

                stats["total_files"] += file_count
                stats["total_chunks"] += chunk_count
                stats["categories"][category] = {
                    "files": file_count,
                    "chunks": chunk_count
                }

        else:
            # 非递归：只处理当前目录的文件
            file_list = list(directory_path.glob("*"))

            for file_path in tqdm(file_list, desc="Processing files"):
                if file_path.is_file() and file_path.suffix in SUPPORTED_FILE_TYPES:
                    try:
                        chunks = self.ingest_file(str(file_path))
                        stats["success_files"] += 1
                        stats["total_chunks"] += chunks
                    except Exception as e:
                        print(f"[!!] 处理失败 {file_path.name}: {e}")
                        stats["failed_files"] += 1

            stats["total_files"] = stats["success_files"] + stats["failed_files"]

        # 打印统计
        print("\n" + "=" * 70)
        print("摄入完成！")
        print("=" * 70)
        print(f"  - 处理文件数: {stats['total_files']}")
        print(f"  - 成功: {stats['success_files']}, 失败: {stats['failed_files']}")
        print(f"  - 生成块数: {stats['total_chunks']}")

        if stats['categories']:
            print(f"\n按类别统计:")
            for cat, cat_stats in stats['categories'].items():
                print(f"  - {cat}: {cat_stats['files']} 文件, {cat_stats['chunks']} 块")

        print(f"\n数据库总文档数: {self.vectordb.count()}")

        return stats

    def __repr__(self):
        return f"DocumentIngestion(db={self.vectordb}, embedder={self.embedder})"


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("DocumentIngestion 模块测试")
    print("=" * 70)

    # 初始化
    ingestion = DocumentIngestion()
    print(f"\n{ingestion}\n")

    # 测试文本摄入
    print("测试文本摄入:")
    print("注意：以下使用示例数据进行测试，实际使用时请替换为您的领域数据\n")

    test_text = """
    示例政策文档

    这是一个用于测试系统功能的示例文档。
    实际使用时，请替换为您所在领域的真实文档内容。

    测试要点：
    - 文档分块功能
    - 向量化处理
    - 数据库存储
    """

    chunk_count = ingestion.ingest_text(
        text=test_text,
        doc_id="test_sample",
        metadata={"category": "test", "file": "sample.md"}
    )

    print(f"[OK] 文本摄入完成，生成 {chunk_count} 个块")

    # 查看数据库状态
    print(f"\n数据库文档数: {ingestion.vectordb.count()}")

    print("\n[OK] 测试完成")
