"""读取本地 .eml 的可见报头与附件摘要；不建立网络连接，不认定真实发件人。"""
import argparse,hashlib,json,sys
from email import policy
from email.parser import BytesParser
from pathlib import Path
def inspect(f):
    raw=f.read_bytes();m=BytesParser(policy=policy.default).parsebytes(raw)
    return {"文件":f.name,"原件SHA256":hashlib.sha256(raw).hexdigest(),"报头":{k:[str(v) for v in m.get_all(k,[])] for k in ("From","To","Date","Message-ID","Received","Authentication-Results")},"附件":[{"名称":p.get_filename(),"SHA256":hashlib.sha256(p.get_payload(decode=True) or b"").hexdigest()} for p in m.iter_attachments()],"解析提示":[str(d) for d in m.defects],"范围":"报头均为所提供文件中的记载；数字签名、域名验证、原服务器日志另核。"}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("eml",type=Path,nargs="+");a=p.parse_args();sys.stdout.reconfigure(encoding="utf-8");print(json.dumps([inspect(f) for f in a.eml],ensure_ascii=False,indent=2))
