"""导出已确认的办案任务到本地 ICS，不写入任何外部日历。"""
import argparse,hashlib,json
from datetime import date,datetime,timezone,timedelta
from pathlib import Path
def escape(s):
    return str(s).replace("\\","\\\\").replace(";","\\;").replace(",","\\,").replace("\r","").replace("\n","\\n")
def folded(line):
    chunks=[];part=""
    for ch in line:
        if len((part+ch).encode())>73:chunks.append(part);part=" "
        part+=ch
    return chunks+[part]
def calendar(c):
    lines=["BEGIN:VCALENDAR","VERSION:2.0","PRODID:-//OnionMindset//Litigation//ZH","CALSCALE:GREGORIAN"];seen=set()
    for r in c["任务"]:
        key=(r["案号"],r["任务号"])
        if key in seen:raise ValueError("案号内任务号重复")
        seen.add(key)
        if r["状态"]=="待核":continue
        if r["状态"]!="确认" or not all([*key,r["来源"],r["负责人"]]):raise ValueError("状态、来源或负责人缺失")
        t=date.fromisoformat(r["已核日期"]);uid=hashlib.sha256(json.dumps(key,ensure_ascii=False).encode()).hexdigest()+'@onionmindset.local'
        lines+=["BEGIN:VEVENT","UID:"+uid,"DTSTAMP:"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),"DTSTART;VALUE=DATE:"+t.strftime("%Y%m%d"),"DTEND;VALUE=DATE:"+(t+timedelta(days=1)).strftime("%Y%m%d"),"SUMMARY:"+escape(r["案号"]+" "+r["事项"]),"DESCRIPTION:"+escape(r["负责人"]+" / "+r["来源"]),"END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(part for line in lines for part in folded(line))+"\r\n"
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("spec",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    content=calendar(json.loads(a.spec.read_text("utf-8-sig")))
    with a.out.open("xb") as f:f.write(content.encode("utf8"))
