"""标准库练习。只访问自己创建的临时演示目录，结束后自动清理。"""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


class Calibrator:
    """把仪器读数映射为估计温差。"""

    def __init__(self, w, b):
        self.w = w
        self.b = b

    def predict(self, x):
        return self.w * x + self.b


def make_demo(folder):
    """包含五条好记录和四条问题记录。保持采集序号为字符串。"""
    path = folder / "readings.csv"
    rows = [
        ("001", "-2", "-3"), ("002", "-1", "-1"),
        ("003", "0", "1"), ("004", "1", "3"),
        ("005", "2", "5"), ("006", "", "7"),
        ("007", "bad", "9"), ("008", "NaN", "11"),
        ("003", "1", "3"),
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "x", "y"])
        writer.writerows(rows)
    return path


def read_pairs(path):
    """同一编号只接受第一条有效记录，拒收时保存行号与原因。"""
    pairs, rejected = [], []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "x", "y"]:
            raise ValueError("expected id, x, y in that order")
        for row in reader:
            ident = (row["id"] or "").strip()
            sx, sy = [(row[k] or "").strip() for k in ("x", "y")]
            reason = ""
            if None in row:
                reason = "extra field"
            elif not ident or not sx or not sy:
                reason = "missing"
            elif ident in seen:
                reason = "duplicate"
            else:
                try:
                    x, y = float(sx), float(sy)
                except ValueError:
                    reason = "invalid number"
                else:
                    if not (math.isfinite(x) and math.isfinite(y)):
                        reason = "nonfinite"
            if reason:
                rejected.append({"line": reader.line_num, "reason": reason})
                continue
            seen.add(ident)
            pairs.append((x, y))
    return pairs, rejected


def mse(model, pairs):
    if not pairs:
        raise ValueError("no valid samples")
    errors = [(model.predict(x) - y) ** 2 for x, y in pairs]
    return sum(errors) / len(errors)


def run():
    model = Calibrator(2, 1)
    assert model.predict(0) == 1
    assert model.predict(-2) == -3
    assert model.predict(1.5) == 4
    try:
        mse(model, [])
    except ValueError as error:
        assert str(error) == "no valid samples"
    else:
        raise AssertionError("empty input should raise ValueError")

    with TemporaryDirectory(prefix="ai_python_") as temporary:
        folder = Path(temporary)
        csv_path = make_demo(folder)
        data, bad = read_pairs(csv_path)
        result = {
            "valid": len(data), "rejected": bad,
            "mse_zero": mse(Calibrator(0, 0), data),
            "mse_model": mse(model, data),
        }
        path = folder / "report.json"
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        path.write_text(text, encoding="utf-8")
        restored = json.loads(path.read_text(encoding="utf-8"))
        assert restored == result
        assert (0., 1.) in data and result["valid"] == 5
        assert [r["line"] for r in bad] == [7, 8, 9, 10]
        assert result["mse_zero"] == 9.0 and result["mse_model"] == 0.0
        print(text)
    print("OK: read, clean, calibrate, JSON round trip")


if __name__ == "__main__":
    run()
