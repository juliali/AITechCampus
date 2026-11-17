"""按已核定的批次归属汇总货款。输入为 UTF-8 CSV，输出为 UTF-8 JSON。"""
import csv
import json
import sys
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

def reconcile(path):
    headers = ("凭证行号", "批次", "类别", "金额")
    buckets, unassigned, seen = {}, [], set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if rows.fieldnames != list(headers):
            raise ValueError("表头及顺序须为 " + ",".join(headers))
        for index, row in enumerate(rows, 2):
            if None in row or any(row[k] is None for k in headers):
                raise ValueError(f"第 {index} 行列数不符")
            key, batch, kind, raw = [row[k].strip() for k in headers]
            if not key or key in seen or kind not in ("交付", "退抵", "收款"):
                raise ValueError(f"第 {index} 行凭证行号重复、缺失或类别无效")
            seen.add(key)
            try:
                amount = Decimal(raw)
            except InvalidOperation:
                raise ValueError(f"第 {index} 行金额无效") from None
            if not amount.is_finite() or amount < 0 or amount.as_tuple().exponent < -2 or amount >= Decimal("1E18"):
                raise ValueError(f"第 {index} 行金额应为非负、最多两位小数且小于 10^18")
            if not batch:
                if kind != "收款":
                    raise ValueError(f"第 {index} 行非收款项目须有批次")
                unassigned.append({"凭证行号": key, "金额": str(amount)})
                continue
            group = buckets.setdefault(batch, {"交付": Decimal(0), "退抵": Decimal(0), "收款": Decimal(0), "凭证": []})
            group[kind] += amount
            group["凭证"].append(key)
    for group in buckets.values():
        group["待核余额"] = group["交付"] - group["退抵"] - group["收款"]
    return {"批次": buckets, "未分配收款": unassigned,
            "未分配收款合计": sum((Decimal(r["金额"]) for r in unassigned), Decimal(0))}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec = 48
        try:
            result = reconcile(args.csv)
        except (ValueError, OSError) as error:
            parser.exit(2, str(error) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
