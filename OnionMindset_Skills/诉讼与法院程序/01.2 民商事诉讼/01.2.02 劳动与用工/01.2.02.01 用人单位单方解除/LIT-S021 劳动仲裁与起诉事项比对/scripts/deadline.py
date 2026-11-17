"""程序到期日试算。仅处理已经核定的期间规则与起算日。"""
from caseio import day, required, run
from datetime import timedelta, datetime
from calendar import monthrange

SOURCE="https://www.beijing.gov.cn/cs/gncs/zcwj/202603/t20260327_4568275.html"
ranges=[("01-01","01-03"),("02-15","02-23"),("04-04","04-06"),("05-01","05-05"),("06-19","06-21"),("09-25","09-27"),("10-01","10-07")]
def statutory():
    holidays=set()
    for a,b in ranges:
        t=day("2026-"+a)
        while t<=day("2026-"+b):
            holidays.add(t);t+=timedelta(days=1)
    return {2026:(holidays,{day("2026-"+v) for v in ("01-04","02-14","02-28","05-09","09-20","10-10")},SOURCE)}

def calculate(c):
    """按各个送达版本分别输出未顺延及复核后的末日。"""
    cal=statutory() if c.get("日历地区","中国大陆")=="中国大陆" else {}
    for y,entry in c.get("补充日历",{}).items():
        year=int(y);off=set(map(day,entry["放假"]));on=set(map(day,entry["上班"]))
        if off&on or any(v.year!=year for v in off|on):raise ValueError("日历日期或调班冲突")
        cal[year]=(off,on,required(entry["官方出处"]))
    sources=set()
    def work(t):
        if t.year not in cal:raise ValueError(f"缺少 {t.year} 年有效放假调休资料")
        off,on,src=cal[t.year];sources.add(src)
        return t in on or (t.weekday()<5 and t not in off)
    n=c["期间"];unit=c["单位"];roll=c["末日顺延"]
    if type(n)!=int or not 1<=n<=36600 or type(roll)!=bool:raise ValueError("期间须为正整数，顺延选项为布尔值")
    dates=c["起算事件"];required(c["规则依据"])
    if not dates:raise ValueError("未提供已核送达或知悉事件")
    rows=[]
    if unit=="小时":
        if roll:raise ValueError("小时期间与顺延并用需要单独核对规则；请明确截止政策")
        for r in dates:
            start=datetime.fromisoformat(r["时刻"])
            if start.utcoffset() is None:raise ValueError("小时推算须提供带时区的 ISO 起始时刻")
            # The supplied timestamp is the confirmed anchor, not the time of document preparation.
            stop=start+timedelta(hours=n);rows.append({"起算时刻":start.isoformat(),"来源":required(r["来源"]),"末时":stop.isoformat()})
        return {"规则依据":c["规则依据"],"单位":unit,"方案":rows}
    for r in dates:
        start=day(r["日期"]);t=start
        if unit=="自然日":t+=timedelta(days=n)
        elif unit=="工作日":
            left=n
            while left:
                t+=timedelta(days=1);left-=int(work(t))
        elif unit in ("月","年"):
            offset=start.year*12+start.month-1+n*(12 if unit=="年" else 1)
            y,m=divmod(offset,12);t=start.replace(year=y,month=m+1,day=min(start.day,monthrange(y,m+1)[1]))
        else:raise ValueError("不支持该单位；按小时、暂停或特殊期间另核")
        raw=t
        if roll:
            while not work(t):t+=timedelta(days=1)
        rows.append({"起算日期":start,"来源":required(r["来源"]),"原末日":raw,"末日":t})
    return {"规则依据":c["规则依据"],"期间":n,"单位":unit,"末日顺延":roll,"方案":rows,"最早候选末日":min(r["末日"] for r in rows),"日历出处":sorted(sources)}
if __name__=="__main__":run(calculate)
