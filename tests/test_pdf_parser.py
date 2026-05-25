"""pdf_chapter_parser 单元测试"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# 将被测模块加入 path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from docqa.pdf_chapter_parser import PDFChapterParser, CHAPTER_PATTERNS


class TestChapterDetection(unittest.TestCase):
    """章节正则匹配测试。"""

    def test_chinese_chapter(self):
        pattern, _ = CHAPTER_PATTERNS[0]
        self.assertTrue(pattern.match("第一章 Python 基础"))
        self.assertTrue(pattern.match("第十二章 面向对象"))
        self.assertTrue(pattern.match("第3章 数据模型"))

    def test_english_chapter(self):
        pattern, _ = CHAPTER_PATTERNS[1]
        self.assertTrue(pattern.match("Chapter 1 Introduction"))
        self.assertTrue(pattern.match("Chapter 10 Advanced Topics"))

    def test_chinese_section(self):
        pattern, _ = CHAPTER_PATTERNS[2]
        self.assertTrue(pattern.match("第一节 概述"))
        self.assertTrue(pattern.match("第3节 详细分析"))

    def test_non_chapter_lines(self):
        """非章节标题不应匹配。"""
        pattern, _ = CHAPTER_PATTERNS[0]
        self.assertFalse(pattern.match("这是一个普通的句子"))
        self.assertFalse(pattern.match("Python 是一种编程语言"))
        self.assertFalse(pattern.match("Chapter one Introduction"))  # 非数字


class TestExtractChapters(unittest.TestCase):
    """章节提取测试（不需要真实 PDF）。"""

    def setUp(self):
        self.parser = PDFChapterParser(api_key="mock-key")

    def test_extract_mock_pdf(self):
        """用 mock pdfplumber 测试章节分割逻辑。"""
        mock_pages = [
            "第一章 引言\n这是引言内容。",
            "第二章 基础\n这是基础内容。\n这里还有更多。",
            "第三章 进阶\n这是进阶内容。",
        ]

        with patch("pdfplumber.open") as mock_open:
            mock_page = MagicMock()
            mock_page.extract_text.side_effect = mock_pages
            mock_pdf = MagicMock()
            mock_pdf.__iter__.return_value = [mock_page] * 3
            mock_open.return_value.__enter__.return_value = mock_pdf

            chapters = self.parser.extract_chapters(Path("fake.pdf"))

        self.assertEqual(len(chapters), 3)
        self.assertEqual(chapters[0]["title"], "第一章 引言")
        self.assertIn("引言内容", chapters[0]["text"])
        self.assertEqual(chapters[1]["title"], "第二章 基础")
        self.assertEqual(chapters[2]["title"], "第三章 进阶")

    def test_extract_no_chapters(self):
        """无章节标识的文本：整本书作为一个章节。"""
        mock_pages = [
            "这是一段没有章节标识的文本。",
            "另一段普通文本。",
        ]

        with patch("pdfplumber.open") as mock_open:
            mock_page = MagicMock()
            mock_page.extract_text.side_effect = mock_pages
            mock_pdf = MagicMock()
            mock_pdf.__iter__.return_value = [mock_page] * 2
            mock_open.return_value.__enter__.return_value = mock_pdf

            chapters = self.parser.extract_chapters(Path("fake.pdf"))

        self.assertEqual(len(chapters), 1)
        self.assertEqual(chapters[0]["title"], "前言")


class TestBuildIndex(unittest.TestCase):
    """book_index.json 生成测试。"""

    def setUp(self):
        self.parser = PDFChapterParser(api_key="mock-key")

    def test_index_structure(self):
        """验证生成的索引结构正确。"""
        chapters = [
            {"title": "第一章 引言", "page": 1, "text": "引言文本"},
            {"title": "第二章 基础", "page": 10, "text": "基础文本"},
        ]

        # mock API 返回固定摘要
        with patch.object(self.parser, "generate_summary", side_effect=["摘要一", "摘要二"]):
            index = self.parser.build_index("test_book", chapters)

        self.assertEqual(index["book_name"], "test_book")
        self.assertEqual(index["total_chapters"], 2)
        self.assertEqual(len(index["chapters"]), 2)
        self.assertEqual(index["chapters"][0]["file"], "chapter_01.txt")
        self.assertEqual(index["chapters"][0]["title"], "第一章 引言")
        self.assertEqual(index["chapters"][0]["page"], 1)
        self.assertEqual(index["chapters"][0]["summary"], "摘要一")
        self.assertEqual(index["chapters"][1]["file"], "chapter_02.txt")


class TestGenerateSummary(unittest.TestCase):
    """摘要生成测试。"""

    def setUp(self):
        self.parser = PDFChapterParser(api_key="mock-key")

    def test_summary_api_call(self):
        """验证 API 用正确的 prompt 调用。"""
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "这是一个关于 Python 基础的章节。"

        with patch.object(self.parser._client.chat.completions, "create", return_value=mock_resp) as mock_create:
            summary = self.parser.generate_summary("Python 基础内容...")

        self.assertEqual(summary, "这是一个关于 Python 基础的章节。")
        mock_create.assert_called_once()
        call_args = mock_create.call_args[1]
        # 验证 prompt 包含"一句话总结"
        self.assertIn("一句话总结", call_args["messages"][0]["content"])


class TestSaveChapters(unittest.TestCase):
    """章节文件保存测试。"""

    def setUp(self):
        self.parser = PDFChapterParser(api_key="mock-key")

    def test_save_creates_files(self):
        chapters = [
            {"title": "第一章", "page": 1, "text": "一的内容"},
            {"title": "第二章", "page": 5, "text": "二的内容"},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            parser = PDFChapterParser(output_dir=tmpdir, api_key="mock-key")
            parser.save_chapters("test_book", chapters)

            book_dir = Path(tmpdir) / "test_book"
            self.assertTrue(book_dir.exists())
            self.assertTrue((book_dir / "chapter_01.txt").exists())
            self.assertTrue((book_dir / "chapter_02.txt").exists())
            self.assertEqual(
                (book_dir / "chapter_01.txt").read_text(encoding="utf-8"),
                "一的内容",
            )


if __name__ == "__main__":
    unittest.main()
