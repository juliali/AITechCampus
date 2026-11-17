from collections import defaultdict
from decimal import ROUND_DOWN
from caseio import D, pos, money, unique, required, run
def calculate(c):
    """单项资产，顺位及同顺位按比例受偿条件由律师根据分配方案确认。"""
    gross=pos(c["处置收入"]);cost=pos(c["已核处置费用"])
    if cost>gross:raise ValueError("费用超过收入，应另核资金来源")
    pool=gross-cost;groups=defaultdict(list);out=[]
    for r in unique(c["债权"],"债权号"):
        val=pos(r["可参加金额"])
        if val!=val.quantize(D(".01")) or type(r["经确认顺位"])!=int or r["经确认顺位"]<1:raise ValueError("金额须精确到分，顺位须为正整数")
        required(r["顺位依据"]);groups[r["经确认顺位"]].append((r["债权号"],val))
    if pool!=pool.quantize(D(".01")):raise ValueError("处置净额须精确到分")
    for level,claims in sorted(groups.items()):
        total=sum((v for _,v in claims),D(0));available=min(total,pool)
        shares=[(available*v/total if total else D(0)) for _,v in claims]
        cents=[v.quantize(D(".01"),rounding=ROUND_DOWN) for v in shares]
        left=int((available-sum(cents))*100)
        order=sorted(range(len(claims)),key=lambda i:(-(shares[i]-cents[i]),claims[i][0]))
        for i in order[:left]:cents[i]+=D(".01")
        for (key,amt),paid in zip(claims,cents):out.append({"债权号":key,"顺位":level,"可参加金额":amt,"试算受偿":money(paid),"未偿":money(amt-paid)})
        pool-=available
    return {"分配":out,"剩余":money(pool),"尾差规则":"按最大余数分到分；同余数按债权号。法院另有规则时另算。"}
if __name__=="__main__":run(calculate)
