"""标准工时已核班次与工资单 CSV 转为月度工资试算；输入本地时区、按自然日拆分。"""
import argparse,csv,json,sys
from pathlib import Path
from datetime import datetime,time
from caseio import D,pos
from wages import calculate
def csvrows(f):
    with f.open(encoding="utf-8-sig",newline="") as h:return list(csv.DictReader(h))
def evaluate(shifts,wages):
    months=csvrows(wages)
    records=[];periods=[]
    for r in csvrows(shifts):
        a=datetime.fromisoformat(r["开始"]);b=datetime.fromisoformat(r["结束"])
        if a.tzinfo or b.tzinfo:raise ValueError("统一转换为办案地本地时间后录入")
        if b<=a or (a.date()!=b.date() and (b.time()!=time(0) or (b.date()-a.date()).days!=1)):
            raise ValueError("时段反向或跨过日界：须按实际日期和日别拆行")
        if any(a<stop and start<b for start,stop in periods):raise ValueError("同一员工的班次时段重叠")
        periods.append((a,b))
        mins=D(str((b-a).total_seconds()))/60;rest=pos(r["休息分钟"])
        if rest>mins:raise ValueError("休息长于时段")
        records.append({"行号":r["行号"],"日期":a.date().isoformat(),"时段":r["开始"]+"~"+r["结束"],"类别":r["类别"],"小时":(mins-rest)/60,"已补休小时":pos(r["已补休小时"]),"安排证据":r["安排证据"],"来源":r["来源"]})
    return calculate({"工时制":"标准工时","月份":months,"记录":records})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("shifts",type=Path);p.add_argument("wages",type=Path);a=p.parse_args();sys.stdout.reconfigure(encoding="utf8");print(json.dumps(evaluate(a.shifts,a.wages),ensure_ascii=False,default=str,indent=2))
