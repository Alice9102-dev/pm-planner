"""One place for language-model calls. Uses Claude when ANTHROPIC_API_KEY is set (works on Streamlit Cloud), otherwise local Ollama."""
import json, os, urllib.request, urllib.error

def provider(): return "claude" if os.environ.get("ANTHROPIC_API_KEY") else "ollama"
def default_model(): return "claude-haiku-5-5" if provider()=="claude" else "llama3.2"

def _post(url,body,headers,timeout):
    req=urllib.request.Request(url,json.dumps(body).encode(),{"Content-Type":"application/json",**headers})
    try: return json.load(urllib.request.urlopen(req,timeout=timeout))
    except urllib.error.HTTPError as e: raise OSError(f"HTTP {e.code}: {e.read().decode()[:200]}")

def _claude(body):
    url=os.environ.get("ANTHROPIC_URL","https://api.anthropic.com/v1/messages")
    return _post(url,body|{"max_tokens":1000},{"x-api-key":os.environ["ANTHROPIC_API_KEY"],"anthropic-version":"2023-06-01"},90)

def generate(prompt,model):
    if provider()=="claude": return "".join(b.get("text","") for b in _claude({"model":model,"messages":[{"role":"user","content":prompt}]})["content"])
    return _post("http://localhost:11434/api/generate",{"model":model,"stream":False,"prompt":prompt},{},60)["response"]

def chat(model,messages,specs):
    """messages and the reply use Ollama's format; Claude's format is converted both ways."""
    if provider()=="ollama":
        return _post("http://localhost:11434/api/chat",{"model":model,"messages":messages,"tools":specs,"stream":False,"options":{"temperature":0}},{},180)["message"]
    out=[]; ids=[]; res=[]; k=0
    for m in messages[1:]:
        if m["role"]=="tool": res.append({"type":"tool_result","tool_use_id":ids.pop(0),"content":m["content"]}); continue
        if res: out.append({"role":"user","content":res}); res=[]
        if m.get("tool_calls"):
            b=[]
            for c in m["tool_calls"]:
                k+=1; ids.append(f"toolu_{k:04}"); b.append({"type":"tool_use","id":ids[-1],"name":c["function"]["name"],"input":c["function"]["arguments"]})
            out.append({"role":"assistant","content":b})
        else: out.append({"role":m["role"],"content":m["content"]})
    if res: out.append({"role":"user","content":res})
    tools=[{"name":s["function"]["name"],"description":s["function"]["description"],"input_schema":s["function"]["parameters"]} for s in specs]
    r=_claude({"model":model,"system":messages[0]["content"],"messages":out,"tools":tools})
    calls=[{"function":{"name":b["name"],"arguments":b["input"]}} for b in r["content"] if b["type"]=="tool_use"]
    msg={"role":"assistant","content":"".join(b.get("text","") for b in r["content"] if b["type"]=="text")}
    return msg|({"tool_calls":calls} if calls else {})
