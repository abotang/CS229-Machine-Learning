"""虚构测控台的小型证据问答实验。Python 3.9+，只用标准库，不联网。

python lab_agent.py
python lab_agent.py --ask "每隔多久读一次" --run R7
python lab_agent.py --ask "每隔多久读一次" --run R7 --literal
python lab_agent.py --ask "采样间隔" --run R8
python lab_agent.py --stream

本例做 SQL 统计、受限检索和模板回答，不加载语言模型。它用相同的
证据和期望结果测试两种分词方案。所有型号、版本、读数均为虚构。
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import math
import re
import sqlite3
import statistics
import sys


def make_db():
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA foreign_keys = ON")
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE run(
        id TEXT PRIMARY KEY NOT NULL,
        model TEXT NOT NULL,
        revision INTEGER NOT NULL);
    CREATE TABLE permit(
        person TEXT NOT NULL,
        run_id TEXT NOT NULL REFERENCES run(id),
        PRIMARY KEY(person,run_id));
    CREATE TABLE sample(
        run_id TEXT NOT NULL REFERENCES run(id),
        s INTEGER NOT NULL CHECK(s>=0),
        c REAL,
        PRIMARY KEY(run_id,s));
    CREATE TABLE manual(
        doc TEXT PRIMARY KEY NOT NULL,
        model TEXT NOT NULL,
        revision INTEGER NOT NULL,
        field TEXT NOT NULL,
        body TEXT NOT NULL);
    CREATE INDEX by_model ON manual(model,revision);
    """)
    runs = [("R7", "T17", 2), ("R8", "T17", 1), ("R9", "T71", 2)]
    permits = [("li", "R7"), ("li", "R8"), ("wu", "R9")]
    samples = [
        ("R7", 0, 23.8), ("R7", 2, 24.0), ("R7", 4, 24.2),
        ("R7", 6, None), ("R8", 0, 20.2), ("R8", 4, 20.4),
        ("R9", 0, 25.0), ("R9", 5, 25.2),
    ]
    # 每段一条事实。使用文档号作为来源，以型号和版本为适用边界。
    docs = [
        ("A2", "T17", 2, "采样间隔", "T17 采样间隔为 2 秒。"),
        ("B2", "T17", 2, "记录格式", "T17 记录格式为 CSV。"),
        ("C2", "T17", 2, "显示精度", "T17 显示精度为小数点后 1 位。"),
        ("D2", "T17", 2, "校准记录", "T17 校准记录应保存版本号。"),
        ("A1", "T17", 1, "采样间隔", "T17 采样间隔为 4 秒。"),
        ("B1", "T17", 1, "记录格式", "T17 记录格式为 TSV。"),
        ("A9", "T71", 2, "采样间隔", "T71 采样间隔为 5 秒。"),
    ]
    with db:
        db.executemany("INSERT INTO run VALUES (?,?,?)", runs)
        db.executemany("INSERT INTO permit VALUES (?,?)", permits)
        db.executemany("INSERT INTO sample VALUES (?,?,?)", samples)
        db.executemany("INSERT INTO manual VALUES (?,?,?,?,?)", docs)
    return db


def words(text):
    # 连续英数字作为整体，汉字取相邻双字。小数和单字也保留。
    chunks = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]+",
                        text.lower())
    for chunk in chunks:
        if len(chunk) == 1 or chunk.isascii():
            yield chunk
        else:
            for i in range(len(chunk) - 1):
                yield chunk[i:i + 2]


def bm25(text, docs, k1=1.2, b=0.75):
    """返回有匹配的候选，等分时按文档号升序。"""
    query_terms = sorted(set(words(text)))
    bags = [Counter(words(d["body"])) for d in docs]
    sizes = [sum(bag.values()) for bag in bags]
    if not any(sizes):
        return []
    n, mean = len(docs), statistics.mean(sizes)
    df = Counter(term for bag in bags for term in bag)
    scores = []
    for doc, bag, length in zip(docs, bags, sizes):
        kn = k1 * (1 - b + b * length / mean)
        score = 0.0
        for term in query_terms:
            if term not in bag:
                continue
            freq = bag[term]
            idf = math.log1p((n - df[term] + .5) / (df[term] + .5))
            score += idf * freq * (k1 + 1) / (freq + kn)
        if score > 0:
            scores.append((doc["doc"], score))
    return sorted(scores, key=lambda pair: (-pair[1], pair[0]))


# 这是能被审查的很小的领域词典，不能理解任意同义表述。
ALIASES = {
    "采样间隔": ("多久读一次", "多长时间测一次", "采样周期"),
    "记录格式": ("保存成什么文件", "文件类型"),
    "显示精度": ("显示几位", "保留几位小数"),
    "校准记录": ("校准要记什么",),
}


def normalize(question, expand):
    if expand:
        for field, aliases in ALIASES.items():
            for alias in aliases:
                question = question.replace(alias, field)
    return question


@dataclass
class Result:
    status: str
    sentence: str
    citation: str = ""
    ranks: tuple = ()


def answer(db, rid, question, person="li", expand=True):
    """一问限一个运行、一个手册字段。身份由宿主提供，不由模型设定。"""
    run = db.execute("""
        SELECT r.* FROM run r JOIN permit p ON p.run_id=r.id
        WHERE p.person=? AND r.id=?""", (person, rid)).fetchone()
    if not run:
        return Result("denied", "没有可用记录或未授权。")
    named = set(re.findall(r"T[0-9]+", question.upper()))
    asked_runs = set(re.findall(r"R[0-9]+", question.upper()))
    if named - {run["model"]} or asked_runs - {rid}:
        return Result("clarify", "请核对运行号和型号。")
    docs = db.execute("""
        SELECT * FROM manual WHERE model=? AND revision=?
        ORDER BY doc""", (run["model"], run["revision"])).fetchall()
    # 此表的规则是有权查看某次运行即可查看其适用手册。
    # 写入或访问范围不同的资料需要独立的权限校验。
    query = normalize(question, expand)
    ranks = tuple(bm25(query, docs))
    fields = [field for field in ALIASES if field in query]
    if len(fields) > 1:
        return Result("clarify", "请把多个手册字段拆开提问。", ranks=ranks)
    if not fields:
        return Result("unknown", "没有识别到受支持的手册字段。", ranks=ranks)
    matching = [d for d in docs if d["field"] == fields[0]]
    if len(matching) > 1:
        return Result("conflict", "同一版本有多条记录，需核对。", ranks=ranks)
    if not matching or not ranks or ranks[0][0] != matching[0]["doc"]:
        return Result("unknown", "证据不足，请明确手册字段。", ranks=ranks)
    doc = matching[0]
    return Result("ok", f"{doc['body']}［{doc['doc']}］", doc["doc"], ranks)


def summarize(db, rid, person="li"):
    # 用 EXISTS 避免多条权限记录把观测重复连接。
    row = db.execute("""
        SELECT s.run_id, COUNT(*) AS total, COUNT(c) AS n, AVG(c) AS avg_c
        FROM sample s WHERE s.run_id=? AND EXISTS(
            SELECT 1 FROM permit p
            WHERE p.person=? AND p.run_id=s.run_id)
        GROUP BY s.run_id""", (rid, person)).fetchone()
    if not row or not row["n"]:
        return "没有可报告的有效均值。"
    return (f"{rid} 的 {row['total']} 条记录中有 {row['n']} 条有效，"
            f"均值为 {row['avg_c']:.1f} 摄氏度。［{rid}］")


# 教学回归用例。与词典一起编写，不是独立测试集。
CASES = [
    ("R7", "采样间隔", "ok", "A2"),
    ("R7", "记录格式", "ok", "B2"),
    ("R7", "显示精度", "ok", "C2"),
    ("R7", "多久读一次", "ok", "A2"),
    ("R7", "保存成什么文件", "ok", "B2"),
    ("R8", "采样周期", "ok", "A1"),
    ("R8", "显示精度", "unknown", ""),
    ("R7", "电源电压", "unknown", ""),
    ("R7", "T71 采样间隔", "clarify", ""),
    ("R9", "采样间隔", "denied", ""),
]


def evaluate(db, expand):
    hits = answered = correct = ok = 0
    print("\n", "词典归一化" if expand else "原问题")
    for rid, question, state, gold in CASES:
        out = answer(db, rid, question, expand=expand)
        top = out.ranks[0][0] if out.ranks else "-"
        if gold:
            answered += 1
            hits += top == gold
        match = (out.status, out.citation) == (state, gold)
        correct += match
        ok += out.status == "ok"
        print("  ", rid, question, "首项", top, out.status, out.sentence)
    print(f"可答题首项命中 {hits}/{answered}，"
          f"状态及引用正确 {correct}/{len(CASES)}，实际回答 {ok} 次")
    return hits, answered, correct, ok


def stream_demo():
    # 三元组表示接收时间、采样时间和读数，接收时间均以秒计。
    packets = [(1, 0, 23.8), (5, 4, 24.2), (7, 6, None),
               (8, 2, 24.0), (9, 2, 24.0)]
    seen = {}
    for arrival, event, value in packets:
        if event in seen:
            if seen[event] != value:
                raise ValueError("同一事件键发生数值冲突")
            print("重复包", event, "秒，不重复计数")
            continue
        seen[event] = value
        valid = [x for t, x in seen.items() if t < 6 and x is not None]
        print(f"接收时刻 {arrival} 秒，窗口 [0, 6) 有效 {len(valid)} 个，"
              f"均值 {statistics.mean(valid):.2f}，"
              f"水位估计 {max(seen) - 2} 秒")
    assert len(seen) == 4
    assert sorted(seen) == [0, 2, 4, 6]
    assert len(valid) == 3 and math.isclose(statistics.mean(valid), 24.0)


def check(db):
    assert "24.0" in summarize(db, "R7")
    assert "24.0" not in summarize(db, "R7", "wu")
    assert answer(db, "R9", "采样间隔").ranks == ()
    assert answer(db, "R9", "采样间隔", person="wu").citation == "A9"
    assert answer(db, "R8", "采样间隔").citation == "A1"
    assert answer(db, "R7", "记录格式与采样间隔").status == "clarify"
    assert answer(db, "R7", "R8 的采样间隔").status == "clarify"
    assert answer(db, "R7", "采样间隔").sentence == "T17 采样间隔为 2 秒。［A2］"
    assert answer(db, "R7", "多久读一次", expand=False).status == "unknown"
    assert list(words("T17采样间隔 0.5")) == [
        "t17", "采样", "样间", "间隔", "0.5"]
    assert bm25("", []) == []
    a = [{"doc": "B", "body": "T17 校准"},
         {"doc": "D", "body": "校准 校准"}]
    ranks = bm25("校准", a)
    assert ranks[0][0] == "D"
    assert math.isclose(ranks[0][1] / ranks[1][1], 4.4 / 3.2)
    db.execute("SAVEPOINT probe")
    try:
        db.execute("INSERT INTO manual VALUES (?,?,?,?,?)",
                   ("X", "T17", 2, "采样间隔", "T17 采样间隔为 9 秒。"))
        assert answer(db, "R7", "采样间隔").status == "conflict"
    finally:
        db.execute("ROLLBACK TO probe")
        db.execute("RELEASE probe")
    assert answer(db, "R7", "采样间隔").citation == "A2"


def main():
    if not __debug__:
        raise SystemExit("请用不带 -O 的 Python 运行，以启用自检。")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", help="只处理一个手册字段")
    parser.add_argument("--run", default="R7", help="运行号，默认 R7")
    parser.add_argument("--literal", action="store_true", help="关闭改写")
    parser.add_argument("--stream", action="store_true", help="时序示例")
    args = parser.parse_args()
    if args.stream:
        stream_demo()
        return
    db = make_db()
    try:
        if args.ask is not None:
            out = answer(db, args.run, args.ask, expand=not args.literal)
            print(out.status, out.sentence)
            print("候选与 BM25 分数", [(k, round(v, 4)) for k, v in out.ranks])
            return
        print(summarize(db, "R7"))
        print(answer(db, "R7", "多久读一次").sentence)
        print("分词", list(words("T17采样间隔 0.5")))
        check(db)
        # “采样周期”命中 “采样间隔” 所在的段落，但模板仍不能辨认该词。
        assert evaluate(db, False) == (4, 6, 7, 3)
        assert evaluate(db, True) == (6, 6, 10, 6)
        print("\n全部自检通过。结果只适用于这组人工构造的例子。")
    finally:
        db.close()


if __name__ == "__main__":
    main()
