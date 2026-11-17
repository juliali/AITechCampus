"""分月核算约定工资及经审核的加班，按不同用工口径分别运行。"""
from caseio import D, money, pos, required, unique, run, day
def calculate(c):
    """标准工时。休息日只计未补休时数。工资与加班实付分列。"""
    if c["工时制"]!="标准工时":raise ValueError("综合工时或不定时工作制须另行核实规则")
    if not c["月份"]:raise ValueError("无月度资料")
    unique(c["月份"],"月");unique(c["记录"],"行号")
    months={r["月"]:r for r in c["月份"]}
    details={m:[] for m in months}
    pending=[]; seen=set()
    rates={"延时":D("1.5"),"休息日":D(2),"法定假日":D(3)}
    for k,v in c.get("倍率",{}).items():
        if k not in rates or pos(v)<rates[k]:raise ValueError("额外倍率不得低于本口径最低标准")
        rates[k]=pos(v)
    for r in c["记录"]:
        date=day(r["日期"]);m=date.strftime("%Y-%m")
        if m not in months:raise ValueError("缺少所在月份工资资料")
        kind=r["类别"];h=pos(r["小时"]);comp=pos(r["已补休小时"])
        if kind not in ("延时","休息日","法定假日") or comp>h or (kind!="休息日" and comp):
            raise ValueError("加班类型或补休记录不符")
        source=required(r["来源"])
        status=r["安排证据"]
        if status not in ("已确认","待核"):raise ValueError("安排证据状态不明")
        key=(date,required(r["时段"]))
        if key in seen:raise ValueError("同日同一时段多次录入")
        seen.add(key)
        if status=="待核":
            pending.append({"行号":r["行号"],"日期":date,"来源":source,"待核小时":h});continue
        hourly=pos(months[m]["加班月基数"])/(D("21.75")*8)
        mult=rates[kind]
        details[m].append({"行号":r["行号"],"来源":source,"日期":date,"时段":r["时段"],"类别":kind,"小时工资":hourly,"计入小时":h-comp,"倍率":mult,"应付":(h-comp)*hourly*mult})
    out=[]
    for m,r in months.items():
        day(m+"-01");required(r["工资依据"])
        basic=pos(r["本月普通应发"]);paid=pos(r["普通实发"]);op=pos(r["加班实付"])
        overtime=sum((i["应付"] for i in details[m]),D(0))
        out.append({"月":m,"普通差额":money(basic-paid),"加班应付":money(overtime),"加班差额":money(overtime-op),"合计差额":money(basic-paid+overtime-op),"加班明细":details[m]})
    return {"月份":out,"待核不计入":pending,"口径":"工资付款须采用与应发相同口径，税费和代扣另行核对；月份内汇总后取分。"}
if __name__=="__main__":run(calculate)
