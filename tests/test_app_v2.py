"""app_v2 单元测试"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from app_v2 import BookQA


def _make_book(parsed: Path, name: str, chapters: list[tuple[str, str]], summaries: list[str]):
    """创建模拟书籍目录结构。"""
    book_dir = parsed / name
    book_dir.mkdir(parents=True)
    for i, (title, text) in enumerate(chapters, 1):
        (book_dir / f"chapter_{i:02d}.txt").write_text(text, encoding="utf-8")
    index = {
        "book_name": name,
        "total_chapters": len(chapters),
        "chapters": [
            {"file": f"chapter_{i:02d}.txt", "title": title, "page": i * 10, "summary": summaries[i-1]}
            for i, (title, _) in enumerate(chapters, 1)
        ],
    }
    (book_dir / "book_index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")


class TestBookListAndSwitch(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        parsed = Path(self.tmpdir.name)
        _make_book(parsed, "python_book",
                   [("第一章", "Python 基础内容"), ("第二章", "面向对象内容")],
                   ["Python 基础", "面向对象"])
        _make_book(parsed, "ml_book",
                   [("第一章", "机器学习入门"), ("第二章", "深度学习")],
                   ["机器学习入门", "深度学习"])
        self.parsed_dir = parsed

    def test_list_books(self):
        qa = BookQA(parsed_dir=self.parsed_dir)
        books = qa.list_books()
        self.assertIn("python_book", books)
        self.assertIn("ml_book", books)

    def test_switch_book(self):
        qa = BookQA(parsed_dir=self.parsed_dir)
        self.assertTrue(qa.switch_book("python_book"))
        self.assertEqual(qa.current_book, "python_book")

    def test_switch_nonexistent_book(self):
        qa = BookQA(parsed_dir=self.parsed_dir)
        self.assertFalse(qa.switch_book("nonexistent"))

    def test_show_index(self):
        qa = BookQA(parsed_dir=self.parsed_dir)
        qa.switch_book("python_book")
        qa.show_index()


class TestMultiTurnContext(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        parsed = Path(self.tmpdir.name)
        _make_book(parsed, "test_book",
                   [("第一章", "测试内容")],
                   ["测试章节"])
        self.parsed_dir = parsed

    def test_history_retains_5_rounds(self):
        qa = BookQA(parsed_dir=self.parsed_dir)
        qa.switch_book("test_book")

        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "回答"

        with patch.object(qa._client.chat.completions, "create", return_value=mock_resp):
            for i in range(7):
                qa.ask(f"问题 {i+1}")

        self.assertEqual(len(qa._history), 10)
        self.assertEqual(qa._history[0]["content"], "问题 3")
        self.assertEqual(qa._history[-1]["content"], "回答")


class TestChapterMatching(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        parsed = Path(self.tmpdir.name)
        _make_book(parsed, "test_book",
                   [
                       ("第一章", "ch01"),
                       ("第二章", "ch02"),
                       ("第三章", "ch03"),
                       ("第四章", "ch04"),
                       ("第五章", "ch05"),
                   ],
                   ["Python 入门", "Python 数据结构", "面向对象编程", "文件处理", "第三方库"])
        self.parsed_dir = parsed

    def test_match_returns_3_or_less(self):
        qa = BookQA(parsed_dir=self.parsed_dir)
        qa.switch_book("test_book")
        chapters = qa._books["test_book"]["chapters"]

        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "0,2,4"

        with patch.object(qa._client.chat.completions, "create", return_value=mock_resp):
            result = qa._match_chapters("面向对象怎么学", chapters)

        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["summary"], "Python 入门")
        self.assertEqual(result[1]["summary"], "面向对象编程")
        self.assertEqual(result[2]["summary"], "第三方库")

    def test_match_fewer_than_3_chapters(self):
        qa = BookQA(parsed_dir=self.parsed_dir)
        chapters = [
            {"file": "c1.txt", "title": "第一章", "page": 1, "summary": "概述"},
            {"file": "c2.txt", "title": "第二章", "page": 10, "summary": "细节"},
        ]
        result = qa._match_chapters("测试", chapters)
        self.assertEqual(len(result), 2)


class TestBuildContext(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        parsed = Path(self.tmpdir.name)
        _make_book(parsed, "test_book",
                   [("第一章", "第一章内容"), ("第二章", "第二章内容")],
                   ["概述", "细节"])
        self.parsed_dir = parsed

    def test_build_context_includes_chapter_text(self):
        qa = BookQA(parsed_dir=self.parsed_dir)
        qa.switch_book("test_book")
        chapters = qa._books["test_book"]["chapters"]
        context = qa._build_context(chapters)
        self.assertIn("第一章内容", context)
        self.assertIn("第二章内容", context)


if __name__ == "__main__":
    unittest.main()
