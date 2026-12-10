"""按原件指纹读取文字与已核定的页面，不将OCR自动视为真实。"""
import json,hashlib,re,unicodedata
from pathlib import Path
from decimal import Decimal
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s):return re.sub(r"\s+","",unicodedata.normalize("NFKC",s))
def pages(path):
 p=Path(path);raw=p.read_bytes()
 if p.suffix.lower()==".pdf":
  from pypdf import PdfReader
  from io import BytesIO
  return [x.extract_text() or "" for x in PdfReader(BytesIO(raw)).pages]
 return raw.decode("utf-8-sig").split("\f")
def read_page(path,page,review_file=None):
 path=Path(path);pp=pages(path)
 if type(page)!=int or not 1<=page<=len(pp):raise ValueError("SOURCE_PAGE_MISSING")
 raw=pp[page-1];digest=sha(path);state="text_only"
 if review_file:
  report=json.loads(Path(review_file).read_text(encoding="utf-8-sig"))
  dd=[d for d in report.get("documents",[]) if d.get("sha256")==digest]
  if len(dd)!=1:raise ValueError("REVIEW_SOURCE_HASH_MISMATCH")
  matches=[x for x in dd[0].get("pages",[]) if x.get("page")==page]
  if len(matches)!=1:raise ValueError("REVIEW_PAGE_MISSING")
  v=matches[0];r=v.get("review",{})
  if r.get("source_sha256")!=digest or r.get("render_sha256")!=v.get("render_sha256") or not r.get("render_sha256"):raise ValueError("REVIEW_STALE")
  if not r.get("reviewer") or not r.get("reason") or r.get("decision") not in ["text_confirmed","corrected"]:raise ValueError("REVIEW_INCOMPLETE")
  raw=r.get("text","") if r["decision"]=="corrected" else "\n".join(v.get("text_lines",[]))
  if not raw.strip():raise ValueError("REVIEW_TEXT_EMPTY")
  state="reviewed"
 return raw,{"source_sha256":digest,"page":page,"state":state,"review_file":str(review_file) if review_file else None}
CN={"零":0,"〇":0,"一":1,"壹":1,"二":2,"贰":2,"两":2,"三":3,"叁":3,"四":4,"肆":4,"五":5,"伍":5,"六":6,"陆":6,"七":7,"柒":7,"八":8,"捌":8,"九":9,"玖":9}
UN={"十":10,"拾":10,"百":100,"佰":100,"千":1000,"仟":1000}
def chinese_number(s):
 total=section=num=0
 for ch in s:
  if ch in CN:num=CN[ch]
  elif ch in UN:section+=(num or 1)*UN[ch];num=0
  elif ch in "万亿":
   section+=num;num=0
   if ch=="万":total+=section*10000
   else:total=(total+section)*100000000
   section=0
  else:raise ValueError("中文金额字符不支持")
 return Decimal(total+section+num)
def amounts(s):
 s=unicodedata.normalize("NFKC",s)
 for m in re.finditer(r"(?<![A-Za-z0-9_.,])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_.]|,\d)",s):yield Decimal(m[0].replace(",",""))
 for m in re.finditer(r"([零〇一二三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟两]+)[元圆](?:([零一二三四五六七八九壹贰叁肆伍陆柒捌玖])角)?(?:([零一二三四五六七八九壹贰叁肆伍陆柒捌玖])分)?",s):
  yield chinese_number(m[1])+Decimal(CN.get(m[2],0))/10+Decimal(CN.get(m[3],0))/100
