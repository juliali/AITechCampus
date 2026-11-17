"""Local UTF-8 case input and decimal validation helpers (Python 3.10+)."""
import argparse
import json
import sys
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, getcontext
from pathlib import Path

getcontext().prec = 48
D = Decimal
def num(value):
    if isinstance(value, bool):
        raise ValueError("金额、比例或数量不能为布尔值")
    x = Decimal(str(value))
    if not x.is_finite() or abs(x) >= D("1e25") or x.as_tuple().exponent < -18:
        raise ValueError("数值须有限，量级或小数位超出范围")
    return x

def pos(value):
    x = num(value)
    if x < 0:
        raise ValueError("须提供非负值")
    return x

def money(x):
    return format(x.quantize(D("0.01"), rounding=ROUND_HALF_UP), "f")

def day(s):
    return date.fromisoformat(s)

def required(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("缺少非空标识、依据或来源")
    return s.strip()

def unique(rows,key):
    seen=set()
    for r in rows:
        v=required(r[key])
        if v in seen:raise ValueError("重复标识："+v)
        seen.add(v)
    return rows

def run(fn):
    p=argparse.ArgumentParser(description=fn.__doc__)
    p.add_argument("case",type=Path,help="UTF-8 JSON 案件输入")
    a=p.parse_args()
    try:
        case=json.loads(a.case.read_text("utf-8-sig"),parse_float=Decimal)
        result=fn(case)
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError, IndexError) as e:
        p.exit(2,"输入或处理错误："+str(e)+"\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
