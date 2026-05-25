"""evaluate.py —— 双模式基准评测

对比「全文检索 (app_v2)」和「图谱增强 (app_v3)」两种问答模式，
记录回答内容、耗时、token 消耗、引用标注率，输出 CSV + eval_summary.md。

用法:
    python evaluate.py                      # 全部 20 题
    python evaluate.py --difficulty 3       # 仅测难度 3 的题
    python evaluate.py --questions 1,2,3    # 指定题号
"""

import csv
import json
import re
import sys
import time
from pathlib import Path
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PARED_DIR = Path("data/parsed")
QUESTIONS_FILE = Path("data/questions.json")
OUTPUT_CSV = Path("outputs/eval_results.csv")
OUTPUT_SUMMARY = Path("outputs/eval_summary.md")

STAGE_LABELS = {
    "route": "1.路由",
    "build_context": "2.组装",
    "generate": "3.回答",
    "verify": "4.验证",
}


# ═══════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════

def load_config():
    from docqa.config import get_config
    return get_config()


def load_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def word_count(text: str) -> int:
    return len(re.findall(r'[一-鿿]', text))


def count_citations(text: str) -> int:
    return len(re.findall(r'\[来源[：:][^\]]+\]', text))


def has_citation(text: str) -> bool:
    return count_citations(text) > 0


# ═══════════════════════════════════════════
# 模式 A: 全文检索 (模拟 app_v2 逻辑)
# ═══════════════════════════════════════════

def build_full_context(book_dir: Path) -> str:
    """拼接指定书籍的全部章节全文。"""
    idx_path = book_dir / "book_index.json"
    if not idx_path.exists():
        return ""
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    parts = []
    for ch in index["chapters"]:
        ch_file = book_dir / ch["file"]
        if ch_file.exists():
            parts.append(f"=== {ch['title']} ===\n{ch_file.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


def ask_full_text(client: OpenAI, context: str, question: str) -> dict:
    """模式 A: 全文拼接后直接提问，返回 (answer, tokens)。"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "你是一个教材问答助手。请根据提供的文档内容回答问题，回答末尾标注 [来源：第X章]。如果文档不足以回答，请明确告知。"},
            {"role": "user", "content": f"文档内容:\n{context}\n\n问题: {question}"},
        ],
        temperature=0.5,
        max_tokens=2048,
    )
    return {
        "text": resp.choices[0].message.content,
        "prompt_tokens": resp.usage.prompt_tokens if resp.usage else 0,
        "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
        "total_tokens": resp.usage.total_tokens if resp.usage else 0,
    }


# ═══════════════════════════════════════════
# 模式 B: 图谱增强 (模拟 app_v3 流程)
# ═══════════════════════════════════════════

def load_graph(book_dir: Path) -> dict:
    graph_path = book_dir / "knowledge_graph.json"
    if graph_path.exists():
        return json.loads(graph_path.read_text(encoding="utf-8"))
    return {}


def load_chapter_texts(book_dir: Path) -> dict[str, str]:
    idx_path = book_dir / "book_index.json"
    if not idx_path.exists():
        return {}
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    texts = {}
    for ch in index["chapters"]:
        ch_file = book_dir / ch["file"]
        if ch_file.exists():
            texts[ch["title"]] = ch_file.read_text(encoding="utf-8")
    return texts


def route_via_kg(client: OpenAI, question: str, graph: dict) -> dict:
    """Step 1: KG 路由。"""
    kg_summary = {
        "concepts": graph.get("concepts", []),
        "relations": graph.get("relations", [])[:30],
    }
    prompt = (
        "请根据以下知识图谱，判断用户问题最可能关联哪些核心概念和章节。\n\n"
        f"知识图谱:\n{json.dumps(kg_summary, ensure_ascii=False, indent=2)}\n\n"
        f"用户问题: {question}\n\n"
        '返回 JSON: {{"concepts": [...], "chapters": [...]}}，最多 3 个章节。\n'
        "章节标题必须严格匹配图谱中的标题。"
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=500,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        result = {"concepts": [], "chapters": []}
    result["_tokens"] = {
        "prompt": resp.usage.prompt_tokens if resp.usage else 0,
        "completion": resp.usage.completion_tokens if resp.usage else 0,
        "total": resp.usage.total_tokens if resp.usage else 0,
    }
    return result


def build_kg_context(route_result: dict, chapter_texts: dict[str, str]) -> str:
    """Step 2: 组装上下文。"""
    matched = route_result.get("chapters", [])
    parts = []
    for title in matched:
        text = chapter_texts.get(title)
        if text:
            parts.append(f"=== {title} ===\n{text}")
        else:
            for key, val in chapter_texts.items():
                if title in key or key in title:
                    parts.append(f"=== {key} ===\n{val}")
                    break
    if not parts:
        for title, text in list(chapter_texts.items())[:3]:
            parts.append(f"=== {title} ===\n{text}")
    return "\n\n".join(parts)


def generate_with_citations(client: OpenAI, context: str, question: str) -> dict:
    """Step 3: 带来源标注的回答。"""
    prompt = (
        "你是一个严谨的教材问答助手。请严格基于以下章节原文回答用户问题。\n\n"
        "规则:\n"
        "1. 每个观点都必须能在原文中找到确切依据\n"
        "2. 在引用原文处标注: [来源：第X章 第Y段]\n"
        "3. 不要使用任何外部知识，只使用提供的章节内容\n"
        "4. 如果原文不足以回答某个方面，请明确说明\n\n"
        f"章节内容:\n{context}\n\n"
        f"用户问题: {question}"
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
        max_tokens=2048,
    )
    return {
        "text": resp.choices[0].message.content,
        "prompt_tokens": resp.usage.prompt_tokens if resp.usage else 0,
        "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
        "total_tokens": resp.usage.total_tokens if resp.usage else 0,
    }


def verify_answer(client: OpenAI, draft: str, context: str, question: str) -> dict:
    """Step 4: 二次验证。"""
    prompt = (
        "你是一位严格的学术审稿人。请检查以下回答是否严格基于原文内容。\n\n"
        f"用户问题: {question}\n\n"
        f"原文内容（前 3000 字）:\n{context[:3000]}\n\n"
        f"待审回答:\n{draft}\n\n"
        "检查要点:\n"
        "1. 回答中的每个观点是否可在原文中找到确切依据？\n"
        "2. 是否有引用超出原文范围的任何外部知识？\n"
        "3. 来源标注是否格式正确且内容准确？\n\n"
        "请修正以下问题后输出最终答案:\n"
        "- 删除或重写任何超出原文范围的内容\n"
        "- 修正错误的来源标注\n"
        "- 补充遗漏的来源标注\n\n"
        "如果原回答完全正确，直接输出原回答。"
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=2048,
    )
    return {
        "text": resp.choices[0].message.content,
        "prompt_tokens": resp.usage.prompt_tokens if resp.usage else 0,
        "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
        "total_tokens": resp.usage.total_tokens if resp.usage else 0,
    }


def ask_kg_enhanced(
    client: OpenAI, question: str, graph: dict, chapter_texts: dict[str, str]
) -> dict:
    """模式 B: 完整图谱增强四步流程。返回 {text, steps, total_tokens}。"""
    steps = {}

    # Step 1
    t0 = time.time()
    route = route_via_kg(client, question, graph)
    steps["route"] = {"time": time.time() - t0, "tokens": route.pop("_tokens", {})}

    # Step 2
    t0 = time.time()
    context = build_kg_context(route, chapter_texts)
    steps["build_context"] = {"time": time.time() - t0, "chars": len(context)}

    # Step 3
    t0 = time.time()
    draft = generate_with_citations(client, context, question)
    steps["generate"] = {"time": time.time() - t0, "tokens": {
        "prompt": draft["prompt_tokens"], "completion": draft["completion_tokens"],
        "total": draft["total_tokens"]
    }}

    # Step 4
    t0 = time.time()
    final = verify_answer(client, draft["text"], context, question)
    steps["verify"] = {"time": time.time() - t0, "tokens": {
        "prompt": final["prompt_tokens"], "completion": final["completion_tokens"],
        "total": final["total_tokens"]
    }}

    total_tokens = (
        steps["route"]["tokens"].get("total", 0)
        + steps["generate"]["tokens"].get("total", 0)
        + steps["verify"]["tokens"].get("total", 0)
    )

    return {
        "text": final["text"],
        "steps": steps,
        "total_tokens": total_tokens,
        "matched_chapters": route.get("chapters", []),
        "matched_concepts": route.get("concepts", []),
    }


# ═══════════════════════════════════════════
# 主评测流程
# ═══════════════════════════════════════════

def run_eval(
    question_ids: list[int] | None = None,
    difficulty: int | None = None,
):
    cfg = load_config()
    client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)

    questions = load_questions(QUESTIONS_FILE)
    if question_ids:
        questions = [q for q in questions if q["id"] in question_ids]
    if difficulty:
        questions = [q for q in questions if q.get("difficulty") == difficulty]

    print(f"加载 {len(questions)} 道测试题")
    print("=" * 70)

    csv_rows = []
    case_studies = []  # 典型案例收集

    for q in questions:
        qid = q["id"]
        question = q["question"]
        diff = q.get("difficulty", "?")
        qtype = q.get("type", "?")
        print(f"\n[Q{qid}] 难度:{diff} 类型:{qtype}")
        print(f"  {question[:80]}...")

        book_dir = PARED_DIR / "test_book"
        if not book_dir.exists():
            print(f"  [跳过] 书籍目录不存在")
            continue

        full_context = build_full_context(book_dir)
        graph = load_graph(book_dir)
        chapter_texts = load_chapter_texts(book_dir)

        # ── 模式 A: 全文检索 ──
        print("  模式A (全文)...", end=" ", flush=True)
        try:
            t0 = time.time()
            result_a = ask_full_text(client, full_context, question)
            t_a = time.time() - t0
            row_a = {
                "id": qid, "difficulty": diff, "type": qtype,
                "question": question, "mode": "full_text",
                "answer_text": result_a["text"][:200],
                "answer_length": word_count(result_a["text"]),
                "has_citation": has_citation(result_a["text"]),
                "citation_count": count_citations(result_a["text"]),
                "prompt_tokens": result_a["prompt_tokens"],
                "completion_tokens": result_a["completion_tokens"],
                "total_tokens": result_a["total_tokens"],
                "time_seconds": round(t_a, 1),
            }
            csv_rows.append(row_a)
            print(f"字数:{row_a['answer_length']} 来源:{row_a['has_citation']} token:{row_a['total_tokens']} ({t_a:.1f}s)")
        except Exception as e:
            print(f"失败: {e}")
            csv_rows.append({
                "id": qid, "difficulty": diff, "type": qtype,
                "question": question, "mode": "full_text",
                "answer_length": 0, "has_citation": False, "citation_count": 0,
                "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                "time_seconds": 0,
            })

        # ── 模式 B: 图谱增强 ──
        if graph:
            print("  模式B (KG)...", end=" ", flush=True)
            try:
                t0 = time.time()
                result_b = ask_kg_enhanced(client, question, graph, chapter_texts)
                t_b = time.time() - t0

                step_tokens = sum(
                    s.get("tokens", {}).get("total", 0)
                    for s in result_b["steps"].values()
                )

                row_b = {
                    "id": qid, "difficulty": diff, "type": qtype,
                    "question": question, "mode": "kg_enhanced",
                    "answer_text": result_b["text"][:200],
                    "answer_length": word_count(result_b["text"]),
                    "has_citation": has_citation(result_b["text"]),
                    "citation_count": count_citations(result_b["text"]),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": step_tokens,
                    "time_seconds": round(t_b, 1),
                    "matched_chapters": ",".join(result_b.get("matched_chapters", [])),
                    "matched_concepts": ",".join(result_b.get("matched_concepts", [])),
                }
                csv_rows.append(row_b)
                print(f"字数:{row_b['answer_length']} 来源:{row_b['has_citation']} "
                      f"引用:{row_b['citation_count']} token:{step_tokens} ({t_b:.1f}s)")

                # 收集典型案例（难度 3、4 且引用数 > 0）
                if diff >= 2 and row_b["citation_count"] > 0:
                    case_studies.append({
                        "id": qid, "question": question, "difficulty": diff,
                        "answer": result_b["text"],
                        "citations": row_b["citation_count"],
                        "time": t_b,
                    })
            except Exception as e:
                print(f"失败: {e}")
                csv_rows.append({
                    "id": qid, "difficulty": diff, "type": qtype,
                    "question": question, "mode": "kg_enhanced",
                    "answer_length": 0, "has_citation": False, "citation_count": 0,
                    "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                    "time_seconds": 0,
                })
        else:
            print("  模式B (KG)... 跳过 (图谱不存在)")

    # ── 写入 CSV ──
    fieldnames = [
        "id", "difficulty", "type", "question", "mode",
        "answer_text", "answer_length",
        "has_citation", "citation_count",
        "prompt_tokens", "completion_tokens", "total_tokens",
        "time_seconds",
        "matched_chapters", "matched_concepts",
    ]
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(csv_rows)

    # ── 生成 eval_summary.md ──
    generate_summary(csv_rows, questions, case_studies)

    print(f"\n✅ CSV: {OUTPUT_CSV}")
    print(f"✅ 报告: {OUTPUT_SUMMARY}")


def generate_summary(rows: list[dict], questions: list[dict], case_studies: list[dict]):
    """生成 Markdown 评测报告。"""
    full = [r for r in rows if r["mode"] == "full_text"]
    kg = [r for r in rows if r["mode"] == "kg_enhanced"]

    def avg(items, key):
        vals = [r[key] for r in items if r[key] > 0]
        return sum(vals) / len(vals) if vals else 0

    def pct(items, key):
        if not items:
            return 0
        return sum(1 for r in items if r[key]) / len(items) * 100

    lines = []
    lines.append("# DocQA 双模式评测报告\n")
    lines.append(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"测试题目: {len(questions)} 题\n")

    # 1. 准确率对比表
    lines.append("## 1. 引用准确率对比\n")
    lines.append("| 指标 | 全文检索模式 | 图谱增强模式 | 提升 |")
    lines.append("|------|------------|------------|------|")
    lines.append(
        f"| 引用标注率 | {pct(full, 'has_citation'):.0f}% "
        f"({sum(1 for r in full if r['has_citation'])}/{len(full)}) | "
        f"{pct(kg, 'has_citation'):.0f}% "
        f"({sum(1 for r in kg if r['has_citation'])}/{len(kg)}) | "
        f"{pct(kg, 'has_citation') - pct(full, 'has_citation'):+.0f}% |"
    )
    lines.append(
        f"| 平均引用数 | {avg(full, 'citation_count'):.1f} | "
        f"{avg(kg, 'citation_count'):.1f} | "
        f"{avg(kg, 'citation_count') - avg(full, 'citation_count'):+.1f} |"
    )

    # 2. 平均时间
    lines.append("\n## 2. 平均耗时\n")
    lines.append("| 指标 | 全文检索模式 | 图谱增强模式 |")
    lines.append("|------|------------|------------|")
    lines.append(f"| 平均耗时 | {avg(full, 'time_seconds'):.1f}s | {avg(kg, 'time_seconds'):.1f}s |")
    lines.append(f"| 平均 Token | {avg(full, 'total_tokens'):.0f} | {avg(kg, 'total_tokens'):.0f} |")
    lines.append(f"| 平均字数 | {avg(full, 'answer_length'):.0f} | {avg(kg, 'answer_length'):.0f} |")

    # 3. 按难度分组的引用准确率
    lines.append("\n## 3. 按难度分组的引用准确率\n")
    lines.append("| 难度 | 题型 | 题数 | 全文-引用率 | KG-引用率 | 提升 |")
    lines.append("|------|------|------|-----------|---------|------|")
    for diff in [1, 2, 3, 4]:
        diff_full = [r for r in full if r.get("difficulty") == diff]
        diff_kg = [r for r in kg if r.get("difficulty") == diff]
        if not diff_full and not diff_kg:
            continue
        types = set(r.get("type", "") for r in rows if r.get("difficulty") == diff)
        lines.append(
            f"| L{diff} | {','.join(types)} | {len(diff_full)} | "
            f"{pct(diff_full, 'has_citation'):.0f}% | "
            f"{pct(diff_kg, 'has_citation'):.0f}% | "
            f"{pct(diff_kg, 'has_citation') - pct(diff_full, 'has_citation'):+.0f}% |"
        )

    # 4. 每道题的详细对比
    lines.append("\n## 4. 逐题对比\n")
    lines.append("| ID | 难度 | 题型 | 问题摘要 | 全文-字数 | 全文-来源 | KG-字数 | KG-来源 | KG-引用数 | KG-耗时 |")
    lines.append("|-----|------|------|----------|----------|----------|---------|---------|----------|--------|")
    for q in questions:
        qid = q["id"]
        r_full = next((r for r in full if r["id"] == qid), None)
        r_kg = next((r for r in kg if r["id"] == qid), None)
        lines.append(
            f"| {qid} | L{q.get('difficulty', '?')} | {q.get('type', '?')} | "
            f"{q['question'][:30]}... | "
            f"{r_full['answer_length'] if r_full else '-'} | "
            f"{'✓' if r_full and r_full['has_citation'] else '✗'} | "
            f"{r_kg['answer_length'] if r_kg else '-'} | "
            f"{'✓' if r_kg and r_kg['has_citation'] else '✗'} | "
            f"{r_kg['citation_count'] if r_kg else '-'} | "
            f"{r_kg['time_seconds']}s" if r_kg else "- |"
        )

    # 5. 典型案例分析
    if case_studies:
        lines.append("\n## 5. 典型案例分析\n")
        for cs in case_studies[:5]:
            lines.append(f"### Q{cs['id']} (L{cs['difficulty']}) — {cs['question'][:50]}...\n")
            lines.append(f"- 引用标注: {cs['citations']} 处")
            lines.append(f"- 耗时: {cs['time']:.1f}s\n")
            answer_preview = cs["answer"]
            if len(answer_preview) > 400:
                answer_preview = answer_preview[:400] + "..."
            lines.append(f"**回答摘录:**\n\n{answer_preview}\n")

    OUTPUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8")


# ═══════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════

def main():
    import argparse
    ap = argparse.ArgumentParser(description="双模式基准评测")
    ap.add_argument("--questions", type=str, default=None, help="题目，如 1,3,5 或 1-5")
    ap.add_argument("--difficulty", type=int, default=None, help="按难度筛选 (1-4)")
    args = ap.parse_args()

    q_ids = None
    if args.questions:
        if "-" in args.questions:
            a, b = args.questions.split("-")
            q_ids = list(range(int(a), int(b) + 1))
        else:
            q_ids = [int(x.strip()) for x in args.questions.split(",")]

    run_eval(question_ids=q_ids, difficulty=args.difficulty)


if __name__ == "__main__":
    main()
