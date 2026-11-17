"""定位官方公开材料中的条文。支持取得的 HTML/TXT/PDF，以及单个已知官方公开 URL。"""
import argparse,hashlib,io,json,sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.parse import urlsplit
LIMIT=12*1024*1024
def allowed(url):
    u=urlsplit(url);h=(u.hostname or '').lower()
    hosts=('gov.cn','court.gov.cn','npc.gov.cn','spp.gov.cn')
    if u.scheme!='https' or u.username or u.password or u.port not in (None,443) or not any(h==s or h.endswith('.'+s) for s in hosts):
        raise ValueError("在线入口只读取已知中国官方 HTTPS 原文；其他法域请在授权取得文件后用 --file 核对。")
class Redirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        allowed(newurl);return super().redirect_request(req,fp,code,msg,headers,newurl)
class Paragraphs(HTMLParser):
    def __init__(self):super().__init__();self.items=[];self.current=[];self.hidden=0
    def flush(self):
        s=''.join(self.current).strip()
        if s:self.items.append(s)
        self.current=[]
    def handle_starttag(self,t,a):
        if t in ('script','style','noscript'):self.hidden+=1
        if t in ('p','div','br','tr','li','h1','h2'):self.flush()
    def handle_endtag(self,t):
        if t in ('script','style','noscript'):self.hidden=max(0,self.hidden-1)
        if t in ('p','div','tr','li','h1','h2'):self.flush()
    def handle_data(self,d):
        if not self.hidden:self.current.append(d)
def load_source(f,url):
    if f:
        if f.stat().st_size>LIMIT:raise ValueError("文件过大，先分卷")
        return f.read_bytes(),f.suffix.lower(),str(f),""
    allowed(url)
    with build_opener(Redirect()).open(Request(url,headers={'User-Agent':'LegalSourceReader/1.0'}),timeout=15) as res:
        data=res.read(LIMIT+1)
        if len(data)>LIMIT:raise ValueError("超出下载上限")
        kind=res.headers.get_content_type()
        if kind not in ('application/pdf','text/plain','text/html','application/xhtml+xml'):raise ValueError("未知响应类型")
        return data,{'application/pdf':'.pdf','text/plain':'.txt'}.get(kind,'.html'),res.geturl(),res.headers.get_content_charset() or ''
def locate(f,url,terms,encoding):
    data,kind,source,codec=load_source(f,url);rows=[]
    if kind=='.pdf':
        from pypdf import PdfReader
        for n,p in enumerate(PdfReader(io.BytesIO(data)).pages,1):
            rows.extend((n,s) for s in (p.extract_text() or '').splitlines() if s.strip())
    else:
        text=data.decode(encoding or codec or 'utf-8-sig')
        if kind in ('.htm','.html'):
            h=Paragraphs();h.feed(text);h.flush();items=h.items
        elif kind=='.txt':items=text.splitlines()
        else:raise ValueError("仅支持 HTML/TXT/PDF")
        rows=[(i,s) for i,s in enumerate(items,1) if s.strip()]
    out=[]
    for i,(pos,s) in enumerate(rows):
        if any(term in s for term in terms):
            out.append({"段或页":pos,"原文":s,"邻段":[v for _,v in rows[max(0,i-1):i+2]]})
    return {"读取来源":source,"原文件SHA256":hashlib.sha256(data).hexdigest(),"可读段数":len(rows),"命中":out,"状态":"取得匹配段；核对必需条件、版本和上下文" if out else "未命中，检查全文、渲染或文字层；不能推定不存在"}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument("--url");g.add_argument("--file",type=Path)
    p.add_argument("--encoding");p.add_argument("--term",action="append",required=True);a=p.parse_args()
    if any(not s.strip() for s in a.term):p.error("不可搜索空词")
    sys.stdout.reconfigure(encoding="utf8");print(json.dumps(locate(a.file,a.url,a.term,a.encoding),ensure_ascii=False,indent=2))
