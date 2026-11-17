"""只计算同口径面积差和误差率；结算价款须另按合同及适用规则处理。"""
import argparse
from decimal import Decimal, InvalidOperation, localcontext

def positive(raw):
    try:
        value = Decimal(raw)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("请输入十进制面积") from None
    if not value.is_finite() or value <= 0 or value >= Decimal("1E12") or value.as_tuple().exponent < -8:
        raise argparse.ArgumentTypeError("面积须大于零、小于 10^12，且小数不超过八位")
    return value

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("contract", type=positive, help="合同面积")
    p.add_argument("measured", type=positive, help="实测面积")
    args = p.parse_args()
    with localcontext() as ctx:
        ctx.prec = 48
        delta = args.measured - args.contract
        print(f"面积差 {delta:f}；误差率分式 ({delta:f} / {args.contract:f}) × 100%；展示值 {delta * 100 / args.contract:.8f}%")
