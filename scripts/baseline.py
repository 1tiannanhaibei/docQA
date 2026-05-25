"""gte_baseline.py —— GTE 向量检索 Baseline

评估 GTE 中文 embedding 模型在章节级检索任务上的表现：
1. 加载 data/parsed/ 下所有章节，取前 200 字向量化
2. 对每个问题检索 Top-K 章节（默认 Top-3）
3. 输出 Top-1 / Top-3 命中率

用法:
    python gte_baseline.py
    python gte_baseline.py --top-k 5
    python gte_baseline.py --no-synthetic   # 仅使用真实 parsed 数据
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# ── 项目根目录 ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PARSED_DIR = PROJECT_ROOT / "data" / "parsed"
QUESTIONS_FILE = PROJECT_ROOT / "data" / "questions.json"


# ═══════════════════════════════════════════════════════
# 问题 → 正确答案章节 映射表（ground truth）
# 每道题对应一个或多个 target chapter 标题子串
# ═══════════════════════════════════════════════════════

GROUND_TRUTH = {
    1:  ["引言"],
    2:  ["引言", "医疗影像诊断"],
    3:  ["个性化医疗"],
    4:  ["药物研发"],
    5:  ["引言", "医疗影像诊断"],
    6:  ["医疗影像诊断"],
    7:  ["药物研发"],
    8:  ["个性化医疗"],
    9:  ["引言"],
    10: ["未来发展"],
    11: ["医疗影像诊断", "个性化医疗"],
    12: ["药物研发", "个性化医疗"],
    13: ["引言", "医疗影像诊断", "药物研发"],
    14: ["未来发展", "医疗影像诊断", "个性化医疗"],
    15: ["医疗影像诊断", "药物研发", "个性化医疗"],
    16: ["医疗影像诊断", "个性化医疗"],
    17: ["药物研发"],
    18: ["未来发展"],
    19: ["个性化医疗"],
    20: ["引言", "医疗影像诊断", "药物研发", "个性化医疗", "未来发展"],
}


# ═══════════════════════════════════════════════════════
# 合成章节数据（当 data/parsed/ 为空时的 fallback）
# ═══════════════════════════════════════════════════════

SYNTHETIC_CHAPTERS = {
    "第一章 引言": (
        "本章作为全书开篇，系统阐述了人工智能在医疗健康领域的应用前景与研究现状。"
        "作者首先回顾了AI技术的发展历程，从早期的专家系统到如今的深度学习革命，"
        "指出医疗健康是AI技术最具社会价值的应用场景之一。"
        "本章提出了三大核心应用方向：医疗影像诊断、药物研发加速和个性化精准医疗，"
        "并在此基础上引出后续各章的详细论述。"
        "同时，本章也概要性地讨论了AI医疗面临的数据隐私、算法可解释性和临床验证等挑战，"
        "为全书的展开奠定了基础框架。"
    ),
    "第二章 医疗影像诊断": (
        "本章聚焦于人工智能在医疗影像诊断领域的应用进展。"
        "深度学习模型在X光片、CT扫描、MRI和病理切片等影像数据的自动分析中展现出超越人类医生的准确率。"
        "研究表明，在肺结节检测任务中，AI模型的敏感度达到94%以上，假阳性率比放射科医生低11%。"
        "在眼底视网膜病变筛查中，AI系统已获得FDA批准用于临床部署。"
        "本章详细介绍了卷积神经网络(CNN)、视觉Transformer(ViT)等主流架构在医学影像中的应用，"
        "并讨论了数据标注成本高、跨医院泛化能力不足等实际挑战，"
        "最后展望了多模态融合影像诊断的发展趋势。"
    ),
    "第三章 药物研发": (
        "本章深入探讨了人工智能在药物研发全流程中的革新性应用。"
        "传统药物研发从靶点发现到获批上市平均需要10-15年，投入超过10亿美元。"
        "AI技术正在加速这一进程：在靶点识别阶段利用图神经网络分析蛋白质相互作用网络；"
        "在分子生成阶段使用生成式模型设计具有特定药理性质的新分子；"
        "在临床试验阶段通过自然语言处理自动匹配患者与试验方案。"
        "本章以AlphaFold蛋白质结构预测为标志性案例，展示了深度学习在分子模拟中的突破性进展，"
        "并对比了传统高通量筛选与AI驱动的虚拟筛选在效率和成本上的差异。"
    ),
    "第四章 个性化医疗": (
        "本章围绕个性化精准医疗的核心理念展开论述。"
        "个性化医疗旨在根据患者的基因组学、蛋白质组学、代谢组学等多维度生物信息，"
        "为其量身定制预防、诊断和治疗方案。AI技术在整合多组学数据、"
        "构建疾病风险预测模型和推荐靶向药物方面发挥着关键作用。"
        "本章介绍了多模态AI模型如何融合电子健康记录、基因测序数据和影像报告，"
        "生成综合的患者画像。在肿瘤治疗领域，AI系统可依据基因突变谱系推荐最适配的靶向药物，"
        "实现从'一刀切'到'一人一方'的范式转变。本章还讨论了伴随诊断试剂盒与AI联合应用的监管路径。"
    ),
    "第五章 AI医疗未来发展": (
        "本章以前瞻性视角探讨了AI医疗技术的发展趋势与面临的系统性挑战。"
        "核心议题包括：联邦学习如何在保护患者隐私的前提下实现多中心数据协作；"
        "可解释性AI(XAI)技术在医疗决策中的必要性与实现路径；"
        "AI医疗器械的审评审批政策演进及中美欧监管框架比较。"
        "本章还讨论了发展中国家引入AI医疗系统面临的独特挑战——数据基础设施薄弱、"
        "专业人才短缺和资金有限——并提出了分阶段实施策略。"
        "最后，作者从技术、政策、伦理和商业四个维度给出了面向医院管理层和投资人的建议，"
        "描绘了AI医疗从实验室到临床大规模落地的路线图。"
    ),
}


# ═══════════════════════════════════════════════════════
# 核心逻辑
# ═══════════════════════════════════════════════════════

def load_gte_model(model_path: str):
    """加载 GTE 中文 base 模型。"""
    from sentence_transformers import SentenceTransformer
    print(f"加载模型: {model_path}")
    t0 = time.time()
    model = SentenceTransformer(model_path)
    print(f"  加载完成 ({time.time() - t0:.1f}s)")
    return model


def load_chapters(parsed_dir: Path) -> list[dict]:
    """从 data/parsed/ 加载所有章节。

    Returns:
        [{"book": str, "title": str, "chapter_file": str, "text": str}, ...]
    """
    chapters = []
    if not parsed_dir.exists():
        return chapters

    for book_dir in sorted(parsed_dir.iterdir()):
        if not book_dir.is_dir():
            continue
        idx_file = book_dir / "book_index.json"
        if not idx_file.exists():
            continue
        book_index = json.loads(idx_file.read_text(encoding="utf-8"))
        for ch in book_index.get("chapters", []):
            ch_file = book_dir / ch["file"]
            text = ""
            if ch_file.exists():
                text = ch_file.read_text(encoding="utf-8")
            chapters.append({
                "book": book_dir.name,
                "title": ch["title"],
                "chapter_file": ch["file"],
                "text": text,
            })
    return chapters


def build_synthetic_chapters() -> list[dict]:
    """用内置合成章节数据构造 chapter 列表。"""
    chapters = []
    for title, text in SYNTHETIC_CHAPTERS.items():
        chapters.append({
            "book": "test_book",
            "title": title,
            "chapter_file": "",
            "text": text,
        })
    return chapters


def embed_chapters(model, chapters: list[dict], n_chars: int = 200) -> np.ndarray:
    """对每个章节前 n_chars 字做向量化，返回 (N, D) ndarray。"""
    texts = [ch["text"][:n_chars] for ch in chapters]
    t0 = time.time()
    embeddings = model.encode(texts, normalize_embeddings=True)
    print(f"向量化 {len(chapters)} 个章节 ({time.time() - t0:.2f}s), "
          f"维度={embeddings.shape[1]}")
    return embeddings


def cosine_search(query_vec: np.ndarray, db: np.ndarray, top_k: int = 3) -> np.ndarray:
    """余弦相似度检索（已归一化时等价于内积），返回 top_k 索引。"""
    scores = db @ query_vec  # (N, D) @ (D,) = (N,)
    # 取 top_k 索引（scores 降序）
    if top_k >= len(scores):
        return np.argsort(scores)[::-1]
    # 部分排序取 top_k
    idx = np.argpartition(-scores, top_k)[:top_k]
    return idx[np.argsort(-scores[idx])]


def is_hit(predicted_titles: list[str], target_keywords: list[str]) -> bool:
    """检查预测的章节标题列表是否至少命中一个 target 关键词。"""
    for pred in predicted_titles:
        for kw in target_keywords:
            if kw in pred:
                return True
    return False


def load_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(
    model,
    chapters: list[dict],
    db: np.ndarray,
    questions: list[dict],
    top_k: int = 3,
) -> dict:
    """运行检索评测。

    Returns:
        {"top1_hits": int, "topN_hits": int, "total": int, "details": [...]}
    """
    chapter_titles = [ch["title"] for ch in chapters]
    top1_hits = 0
    topN_hits = 0
    details = []

    for q in questions:
        qid = q["id"]
        question = q["question"]
        target = GROUND_TRUTH.get(qid, [])

        if not target:
            continue

        # 向量化问题
        q_vec = model.encode([question], normalize_embeddings=True)[0]

        # 检索
        top_indices = cosine_search(q_vec, db, top_k=top_k)
        top1_title = chapter_titles[top_indices[0]]
        topN_titles = [chapter_titles[i] for i in top_indices]

        hit1 = is_hit([top1_title], target)
        hitN = is_hit(topN_titles, target)

        if hit1:
            top1_hits += 1
        if hitN:
            topN_hits += 1

        details.append({
            "id": qid,
            "difficulty": q.get("difficulty", "?"),
            "type": q.get("type", "?"),
            "question": question[:60],
            "target": target,
            "top1": top1_title,
            "top1_hit": hit1,
            f"top{top_k}": topN_titles,
            f"top{top_k}_hit": hitN,
        })

    return {
        "top1_hits": top1_hits,
        "topN_hits": topN_hits,
        "total": len(questions),
        "details": details,
    }


def print_report(model, result: dict, chapters: list[dict], top_k: int, elapsed: float):
    """打印评测报告。"""
    n = result["total"]
    top1_rate = result["top1_hits"] / n * 100 if n else 0
    topN_rate = result["topN_hits"] / n * 100 if n else 0

    print("\n" + "=" * 60)
    print("  GTE Baseline — 章节检索评测报告")
    print("=" * 60)
    print(f"  Embedding 模型: GTE (general-text-embedding) chinese-base")
    dim = (model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension")
           else model.get_sentence_embedding_dimension())
    print(f"  Embedding 维度: {dim}")
    print(f"  章节数: {len(chapters)}")
    print(f"  评测问题数: {n}")
    print(f"  总耗时: {elapsed:.1f}s")
    print("-" * 60)
    print(f"  Top-1 命中率:   {result['top1_hits']}/{n} = {top1_rate:.1f}%")
    print(f"  Top-{top_k} 命中率:  {result['topN_hits']}/{n} = {topN_rate:.1f}%")
    print("-" * 60)

    # 按难度分组统计
    for diff in [1, 2, 3, 4]:
        subset = [d for d in result["details"] if d["difficulty"] == diff]
        if not subset:
            continue
        s_topN = sum(1 for d in subset if d[f"top{top_k}_hit"])
        print(f"  L{diff} ({len(subset)}题)  Top-{top_k} 命中: {s_topN}/{len(subset)} "
              f"= {s_topN/len(subset)*100:.0f}%")

    print("=" * 60)

    # 逐题明细
    print(f"\n{'ID':<4} {'难度':<4} {'题型':<10} {'命中':<5} {'问题摘要'}")
    print("-" * 80)
    for d in result["details"]:
        hit_str = f"✓Top1" if d["top1_hit"] else (f"✓Top{top_k}" if d[f"top{top_k}_hit"] else "✗")
        print(f"{d['id']:<4} L{d['difficulty']:<3} {d['type']:<10} {hit_str:<5} {d['question']}")

    # 失败案例
    failures = [d for d in result["details"] if not d[f"top{top_k}_hit"]]
    if failures:
        print(f"\n── 未命中详情 ({len(failures)} 题) ──")
        for d in failures:
            print(f"  Q{d['id']} (L{d['difficulty']}) target={d['target']}")
            print(f"    → Top-1: {d['top1']}")
            print(f"    → Top-{top_k}: {d[f'top{top_k}']}")


# ═══════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="GTE 向量检索 Baseline")
    parser.add_argument("--top-k", type=int, default=3, help="检索 Top-K (默认 3)")
    parser.add_argument("--no-synthetic", action="store_true",
                        help="仅使用真实 parsed 数据，不 fallback 到合成章节")
    parser.add_argument("--n-chars", type=int, default=200,
                        help="每个章节取前 N 字符做向量化 (默认 200)")
    args = parser.parse_args()

    # 1. 加载模型
    from docqa.config import get_config
    cfg = get_config()
    model = load_gte_model(cfg.embedding_model)

    # 2. 加载章节
    chapters = load_chapters(PARSED_DIR)
    if chapters:
        print(f"从 data/parsed/ 加载 {len(chapters)} 个章节")
    elif not args.no_synthetic:
        print("data/parsed/ 为空，使用内置合成章节数据")
        chapters = build_synthetic_chapters()
    else:
        print("错误: data/parsed/ 无章节数据，且 --no-synthetic 已设置")
        sys.exit(1)

    for i, ch in enumerate(chapters):
        preview = ch["text"][:args.n_chars].replace("\n", " ")
        print(f"  [{i+1}] {ch['title']:<20s} → {preview[:80]}...")

    # 3. 向量化
    t0 = time.time()
    db = embed_chapters(model, chapters, n_chars=args.n_chars)

    # 4. 加载问题
    questions = load_questions(QUESTIONS_FILE)
    print(f"加载 {len(questions)} 个评测问题")

    # 5. 评测
    result = evaluate(model, chapters, db, questions, top_k=args.top_k)
    elapsed = time.time() - t0

    # 6. 报告
    print_report(model, result, chapters, args.top_k, elapsed)


if __name__ == "__main__":
    main()
