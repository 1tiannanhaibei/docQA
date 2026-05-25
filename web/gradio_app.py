"""app_web.py —— Gradio Web 演示界面

功能：
  1. PDF 上传 → 自动解析章节 + 构建知识图谱（含进度条）
  2. 聊天问答：KG 路由 → 章节定位 → 带来源标注回答
  3. 对比模式开关：同时显示常规问答 vs 图谱增强问答
  4. 底部信息栏：书籍名、章节数、KG 概念/关系数
  5. 友好错误提示

启动：
    python app_web.py
    访问 http://localhost:7860
"""

import json
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr
from openai import OpenAI

PARED_DIR = Path("data/parsed")


# ═══════════════════════════════════════════
# 核心逻辑
# ═══════════════════════════════════════════

def get_client():
    from docqa.config import get_config
    cfg = get_config()
    return OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)


def parse_and_build_kag(pdf_path: str, progress=gr.Progress()):
    """上传 PDF → 章节解析 → 知识图谱构建。"""
    if not pdf_path:
        return "请先选择一个 PDF 文件", "", {}, {}

    pdf_path = Path(pdf_path)
    progress(0.0, desc="正在解析 PDF 章节...")

    # Step 1: 章节解析
    from docqa.pdf_chapter_parser import PDFChapterParser
    cp = PDFChapterParser(pdf_dir=str(pdf_path.parent), output_dir=str(PARED_DIR))
    try:
        book_index = cp.process_one(str(pdf_path))
        book_name = book_index["book_name"]
        total_chapters = book_index["total_chapters"]
    except Exception as e:
        return f"❌ 解析失败: {e}", "", {}, {}

    progress(0.5, desc="正在构建知识图谱...")

    # Step 2: 构建知识图谱
    from src.preprocess import KnowledgeGraphBuilder
    kgb = KnowledgeGraphBuilder(parsed_dir=PARED_DIR)
    graph = kgb.build(book_name)

    progress(1.0, desc="完成！")

    # 构建信息文本
    info = (
        f"书籍: **{book_name}** | "
        f"章节: {total_chapters} | "
        f"KG 概念: {graph.get('concept_count', 0)} | "
        f"KG 关系: {graph.get('relation_count', 0)}"
    )

    return f"✅ 解析完成！{info}", book_name, graph, book_index


def get_available_books() -> list[str]:
    """扫描已解析的书籍。"""
    if not PARED_DIR.exists():
        return []
    books = []
    for d in sorted(PARED_DIR.iterdir()):
        if d.is_dir() and (d / "book_index.json").exists():
            books.append(d.name)
    return books


def load_book_data(book_name: str):
    """加载指定书籍的索引、章节、图谱。"""
    if not book_name:
        return {}, {}, {}

    book_dir = PARED_DIR / book_name
    idx = json.loads((book_dir / "book_index.json").read_text(encoding="utf-8"))
    chapters = {}
    for ch in idx["chapters"]:
        ch_file = book_dir / ch["file"]
        if ch_file.exists():
            chapters[ch["title"]] = ch_file.read_text(encoding="utf-8")

    graph_path = book_dir / "knowledge_graph.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8")) if graph_path.exists() else {}

    return idx, chapters, graph


def refresh_book_list():
    books = get_available_books()
    if not books:
        return gr.update(choices=[], value=None), "暂无已解析的书籍，请先上传 PDF。"
    return gr.update(choices=books, value=books[0]), f"已加载 {len(books)} 本书"


def select_book(book_name: str):
    """切换书籍时更新状态。"""
    if not book_name:
        return "", [], [], {}, {}, {}, ""
    idx, chapters, graph = load_book_data(book_name)
    info = (
        f"书籍: **{book_name}** | "
        f"章节: {idx.get('total_chapters', 0)} | "
        f"KG 概念: {graph.get('concept_count', 0)} | "
        f"KG 关系: {graph.get('relation_count', 0)}"
    )
    return info, [], [], idx, chapters, graph, ""


def ask_kg_enhanced(question: str, chapters: dict, graph: dict, history: list):
    """图谱增强问答，返回带来源标注的回答 + 耗时详情。"""
    if not graph or not chapters:
        return "请先上传 PDF 并构建知识图谱。", history, ""

    client = get_client()
    timing = {}

    try:
        # Step 1: KG 路由
        t0 = time.time()
        route = _route_question(client, question, graph)
        timing["路由"] = f"{time.time() - t0:.1f}s"

        # Step 2: 组装上下文
        matched = route.get("chapters", [])
        context = _build_context(matched, chapters)

        # Step 3: 生成回答
        t0 = time.time()
        draft = _generate_with_citations(client, context, question)
        timing["回答"] = f"{time.time() - t0:.1f}s"

        # Step 4: 验证
        t0 = time.time()
        final = _verify_answer(client, draft["text"], context[:3000], question)
        timing["验证"] = f"{time.time() - t0:.1f}s"

        routes_str = f"**路由章节**: {', '.join(matched[:3]) if matched else '自动选择前3章'}\n"
        timing_str = f"**耗时**: {' | '.join(f'{k}: {v}' for k, v in timing.items())}\n\n"
        answer = routes_str + timing_str + final["text"]

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})

        return answer, history, timing_str

    except Exception as e:
        return f"❌ 错误: {e}", history, ""


def ask_plain(question: str, chapters: dict, history: list):
    """常规全文问答（无图谱），拼接全部章节直接提问。"""
    if not chapters:
        return "请先上传 PDF。", history, ""

    client = get_client()
    full_text = "\n\n".join(
        f"=== {title} ===\n{text}"
        for title, text in chapters.items()
    )

    try:
        t0 = time.time()
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "请根据文档内容回答问题，末尾标注来源章节。"},
                {"role": "user", "content": f"文档:\n{full_text}\n\n问题: {question}"},
            ],
            temperature=0.5,
            max_tokens=2048,
        )
        elapsed = time.time() - t0
        answer = f"**耗时**: {elapsed:.1f}s\n\n{resp.choices[0].message.content}"

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        return answer, history, f"耗时: {elapsed:.1f}s"
    except Exception as e:
        return f"❌ 错误: {e}", history, ""


def chat_respond(message: str, chat_history: list, chapters: dict, graph: dict,
                 enable_compare: bool, compare_history: list):
    """统一的聊天响应入口。"""
    if not message.strip():
        return "", chat_history, compare_history, "", ""

    if not chapters:
        msg = "请先上传 PDF 并等待解析完成。"
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": msg})
        return "", chat_history, compare_history, "", ""

    # KG 增强回答
    kg_answer, chat_history, timing_kg = ask_kg_enhanced(
        message, chapters, graph, chat_history
    )

    # 常规回答（对比模式）
    plain_answer = ""
    timing_plain = ""
    if enable_compare:
        plain_answer, compare_history, timing_plain = ask_plain(
            message, chapters, compare_history
        )

    timing_info = f"KG 增强: {timing_kg}"
    if enable_compare:
        timing_info += f"\n常规问答: {timing_plain}"

    return "", chat_history, compare_history, plain_answer, timing_info


# ═══════════════════════════════════════════
# 内部辅助
# ═══════════════════════════════════════════

def _route_question(client: OpenAI, question: str, graph: dict) -> dict:
    kg_summary = {
        "concepts": graph.get("concepts", []),
        "relations": graph.get("relations", [])[:30],
    }
    prompt = (
        "请根据以下知识图谱，判断用户问题最可能关联哪些核心概念和章节。\n\n"
        f"知识图谱:\n{json.dumps(kg_summary, ensure_ascii=False, indent=2)}\n\n"
        f"用户问题: {question}\n\n"
        '返回 JSON: {{"concepts": [...], "chapters": [...]}}，最多 3 个章节。'
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=500,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"concepts": [], "chapters": []}


def _build_context(titles: list[str], chapters: dict[str, str]) -> str:
    parts = []
    for t in titles:
        if t in chapters:
            parts.append(f"=== {t} ===\n{chapters[t]}")
        else:
            for k, v in chapters.items():
                if t in k or k in t:
                    parts.append(f"=== {k} ===\n{v}")
                    break
    if not parts:
        for title, text in list(chapters.items())[:3]:
            parts.append(f"=== {title} ===\n{text}")
    return "\n\n".join(parts)


def _generate_with_citations(client: OpenAI, context: str, question: str) -> dict:
    prompt = (
        "你是一个严谨的教材问答助手。严格基于以下章节原文回答。\n\n"
        "规则:\n"
        "1. 每个观点都必须在原文中有依据\n"
        "2. 引用原文处标注: [来源：第X章 第Y段]\n"
        "3. 不使用任何外部知识\n\n"
        f"章节内容:\n{context}\n\n"
        f"用户问题: {question}"
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5, max_tokens=2048,
    )
    return {
        "text": resp.choices[0].message.content,
        "prompt": resp.usage.prompt_tokens if resp.usage else 0,
        "completion": resp.usage.completion_tokens if resp.usage else 0,
    }


def _verify_answer(client: OpenAI, draft: str, context: str, question: str) -> dict:
    prompt = (
        "你是严格的学术审稿人，检查以下回答是否严格基于原文。\n\n"
        f"问题: {question}\n\n"
        f"原文（前3000字）:\n{context[:3000]}\n\n"
        f"待审回答:\n{draft}\n\n"
        "修正要求: 删除/重写超出原文的内容，修正错误来源标注。"
        "若完全正确，直接输出原回答。"
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2, max_tokens=2048,
    )
    return {"text": resp.choices[0].message.content}


def count_citations(text: str) -> int:
    return len(re.findall(r'\[来源[：:][^\]]+\]', text))


# ═══════════════════════════════════════════
# Gradio UI
# ═══════════════════════════════════════════

css = """
.gradio-container { max-width: 1100px !important; }
.status-bar { padding: 10px; border-radius: 8px; background: #f0f0f0; font-size: 14px; }
.footer { text-align: center; color: #888; margin-top: 20px; }
"""


def build_ui():
    with gr.Blocks(title="DocQA — 知识图谱增强问答") as demo:
        # ---- 状态 ----
        book_name_st = gr.State("")
        book_index_st = gr.State({})
        chapters_st = gr.State({})
        graph_st = gr.State({})

        gr.Markdown("# 📚 DocQA — 知识图谱增强问答系统")
        gr.Markdown("上传 PDF 教材 → 自动解析章节 → 构建知识图谱 → 智能问答")

        # ---- 文件上传区 ----
        with gr.Row():
            with gr.Column(scale=2):
                upload = gr.File(
                    label="📤 上传 PDF 教材",
                    file_types=[".pdf"],
                    type="filepath",
                )
            with gr.Column(scale=3):
                upload_status = gr.Markdown("")

        # ---- 书籍选择 ----
        with gr.Row():
            book_dropdown = gr.Dropdown(
                label="📖 已解析的书籍",
                choices=get_available_books(),
                value=None,
                interactive=True,
                scale=3,
            )
            refresh_btn = gr.Button("🔄 刷新", scale=1)
            book_info = gr.Markdown("暂无已解析书籍", elem_classes=["status-bar"])

        # ---- 对比模式开关 ----
        with gr.Row():
            compare_toggle = gr.Checkbox(
                label="🔍 对比模式 — 同时显示「常规问答」和「图谱增强」两个回答",
                value=False,
            )

        # ---- 聊天区 ----
        with gr.Row():
            with gr.Column(scale=1, visible=True) as kg_col:
                gr.Markdown("### 🧠 图谱增强问答")
                kg_chat = gr.Chatbot(
                    label="KG 增强对话",
                    height=500,
                )
                kg_timing = gr.Markdown("")

            with gr.Column(scale=1, visible=False) as plain_col:
                gr.Markdown("### 📄 常规问答（无图谱）")
                plain_chat = gr.Chatbot(
                    label="常规对话",
                    height=500,
                )
                plain_timing = gr.Markdown("")

        # ---- 输入框 ----
        with gr.Row():
            msg_input = gr.Textbox(
                label="💬 输入你的问题",
                placeholder="例如：请总结第三章的核心内容...",
                scale=8,
            )
            send_btn = gr.Button("发送", variant="primary", scale=1)
            clear_btn = gr.Button("清空对话", scale=1)

        # ---- 底部信息 ----
        gr.Markdown(
            "📊 **指标说明**: 引用标注率 = 回答中包含 [来源：第X章] 标注的比例。"
            "图谱增强通过四步流程（路由→组装→回答→验证）提升引用准确性。",
            elem_classes=["footer"],
        )

        # ═══════════════════════ 事件绑定 ═══════════════════════

        # 上传文件
        def on_upload(pdf_path):
            if not pdf_path:
                return (
                    "请选择一个 PDF 文件", "",
                    book_name_st.value, book_index_st.value,
                    chapters_st.value, graph_st.value,
                    [], [],
                )
            status, bname, graph, idx = parse_and_build_kag(str(pdf_path))
            chapters = {}
            if idx and bname:
                _, chapters, graph = load_book_data(bname)
            info_text = ""
            if bname and idx:
                info_text = (
                    f"书籍: **{bname}** | "
                    f"章节: {idx.get('total_chapters', 0)} | "
                    f"KG 概念: {graph.get('concept_count', 0)} | "
                    f"KG 关系: {graph.get('relation_count', 0)}"
                )
            # 刷新下拉列表
            books = get_available_books()
            return (
                status, bname, gr.update(choices=books, value=bname), info_text,
                idx, chapters, graph,
                [], [],
            )

        upload.upload(
            on_upload, upload,
            [upload_status, book_name_st, book_dropdown, book_info,
             book_index_st, chapters_st, graph_st,
             kg_chat, plain_chat],
        )

        # 刷新书籍列表
        refresh_btn.click(
            refresh_book_list, None,
            [book_dropdown, book_info],
        )

        # 切换书籍
        def on_select_book(book_name):
            info, _, _, idx, chapters, graph, _ = select_book(book_name)
            return book_name, info, idx, chapters, graph, [], []

        book_dropdown.change(
            on_select_book, book_dropdown,
            [book_name_st, book_info, book_index_st, chapters_st, graph_st,
             kg_chat, plain_chat],
        )

        # 对比模式切换
        def toggle_compare(enabled):
            return (
                gr.update(visible=True),
                gr.update(visible=enabled),
            )

        compare_toggle.change(
            toggle_compare, compare_toggle,
            [kg_col, plain_col],
        )

        # 发送消息
        def on_send(message, kg_history, chapters, graph,
                    enable_compare, plain_history):
            if not message.strip():
                return (
                    "", kg_history, plain_history, "", "",
                )
            if not chapters:
                err = "请先上传 PDF 并等待解析完成。"
                kg_history.append({"role": "user", "content": message})
                kg_history.append({"role": "assistant", "content": err})
                return "", kg_history, plain_history, "", ""

            # KG 增强
            kg_answer, kg_history, timing_kg = ask_kg_enhanced(
                message, chapters, graph, kg_history
            )

            # 常规
            plain_answer = ""
            timing_plain = ""
            if enable_compare:
                plain_answer, plain_history, timing_plain = ask_plain(
                    message, chapters, plain_history
                )

            kg_info = f"**KG 增强耗时**: {timing_kg}"
            plain_info = f"**常规问答耗时**: {timing_plain}" if enable_compare else ""

            return (
                "", kg_history, plain_history, plain_answer, kg_info, plain_info,
            )

        send_btn.click(
            on_send,
            [msg_input, kg_chat, chapters_st, graph_st, compare_toggle, plain_chat],
            [msg_input, kg_chat, plain_chat, plain_chat, kg_timing, plain_timing],
        )

        msg_input.submit(
            on_send,
            [msg_input, kg_chat, chapters_st, graph_st, compare_toggle, plain_chat],
            [msg_input, kg_chat, plain_chat, plain_chat, kg_timing, plain_timing],
        )

        # 清空对话
        def clear_chat():
            return [], [], "", ""

        clear_btn.click(
            clear_chat, None,
            [kg_chat, plain_chat, kg_timing, plain_timing],
        )

        # 初始加载
        demo.load(
            refresh_book_list, None,
            [book_dropdown, book_info],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=css,
    )
