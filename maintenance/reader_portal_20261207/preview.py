# Local reading-layout QA with the same Markdown sources, plus MathJax SVG math.
from pathlib import Path
import argparse,json,re,html,urllib.request,hashlib,subprocess
from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;CACHE=HERE/'cache/preview';OUT=HERE/'preview'
EDGE=Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
def slug(s):
 s=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',s);s=re.sub(r'[^\w\- ]','',s,flags=re.UNICODE);return re.sub(r' +','-',s.strip().lower())
def render(rel):
 p=ROOT/rel;text=p.read_text(encoding='utf-8');math=[]
 def take(tex,display):
  key=f'GNSSMATHTOKEN{len(math):04d}END';math.append((key,tex.strip(),display));return '\n\n'+key+'\n\n' if display else key
 text=re.sub(r'^```math\s*\n([\s\S]*?)^```\s*$',lambda m:take(m.group(1),True),text,flags=re.M)
 text=re.sub(r'\$\$([\s\S]*?)\$\$',lambda m:take(m.group(1),True),text)
 text=re.sub(r'\$`([^\n]+?)`\$',lambda m:take(m.group(1),False),text)
 text=re.sub(r'(?<![\\$])\$(?!\$)([^\n$]+?)(?<!\\)\$',lambda m:take(m.group(1),False),text)
 md=MarkdownIt('commonmark',{'html':True}).enable('table');body=md.render(text)
 for key,tex,display in math:
  mark=html.escape(tex);node=('<div class="math-display">\\['+mark+'\\]</div>') if display else ('<span class="math-inline">\\('+mark+'\\)</span>')
  body=body.replace('<p>'+key+'</p>',node).replace(key,node)
 used={}
 def head(m):
  inner=m.group(2);plain=re.sub('<[^>]+>','',inner);key=slug(html.unescape(plain));num=used.get(key,0);used[key]=num+1;key=key if num==0 else f'{key}-{num}';return f'<h{m.group(1)} id="{key}">{inner}</h{m.group(1)}>'
 body=re.sub(r'<h([1-6])>(.*?)</h\1>',head,body,flags=re.S)
 def link(m):
  attr,url=m.groups()
  if url.startswith(('http:','https:','data:','#','mailto:','file:')):return m.group(0)
  name,sep,anchor=url.partition('#');target=(p.parent/name).resolve().as_uri()+(sep+anchor if sep else '')
  return attr+'="'+html.escape(target,quote=True)+'"'
 body=re.sub(r'(href|src)="([^"]+)"',link,body)
 css='''*{box-sizing:border-box}body{margin:0;background:#fff;color:#1f2937;font:16px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}.markdown-body{max-width:1080px;padding:34px 42px 80px;margin:auto;overflow-wrap:break-word}h1,h2,h3{line-height:1.35;color:#17344d}h1{font-size:32px;border-bottom:1px solid #d8dee4;padding-bottom:14px}h2{font-size:24px;margin-top:38px;border-bottom:1px solid #d8dee4;padding-bottom:9px}h3{font-size:19px;margin-top:30px}a{color:#0969da;text-decoration:none}a:hover{text-decoration:underline}p,ul,ol{margin:14px 0}table{display:block;max-width:100%;overflow-x:auto;border-collapse:collapse;margin:18px 0;font-size:14px}th,td{border:1px solid #d8dee4;padding:10px 13px;text-align:left}th{background:#f1f6f8;font-weight:600}tr:nth-child(even){background:#f8fafc}blockquote{margin:20px 0;padding:10px 18px;border-left:4px solid #0969da;background:#eff6ff;color:#264861}img{max-width:100%;height:auto;vertical-align:middle}code{font:13px/1.5 Consolas,monospace;background:#eff2f5;padding:2px 4px;border-radius:4px;overflow-wrap:anywhere}pre{padding:16px;background:#f6f8fa;overflow:auto}pre code{padding:0;background:none}details{padding:12px 16px;background:#f7f9fb;border:1px solid #dce5eb;border-radius:6px;margin:18px 0}summary{cursor:pointer;font-weight:600}.math-display{overflow-x:auto;padding:10px 0}.math-inline{display:inline}mjx-container{max-width:100%}@media(max-width:600px){.markdown-body{padding:20px 16px 50px}h1{font-size:25px}h2{font-size:21px}h3{font-size:18px}body{font-size:15px}table{font-size:13px}th,td{padding:8px 10px}}'''
 config={'tex':{'inlineMath':[['\\(','\\)']],'displayMath':[['\\[','\\]']],'processEscapes':True},'svg':{'fontCache':'global'},'options':{'skipHtmlTags':['script','noscript','style','textarea','pre','code']}}
 page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>'+css+'</style><script>window.MathJax='+json.dumps(config)+';</script><script defer src="'+(CACHE/'tex-svg.js').as_uri()+'"></script></head><body><article class="markdown-body">'+body+'</article></body></html>'
 dest=CACHE/(Path(rel).stem+'.html');dest.write_text(page,encoding='utf-8');return dest,len(math)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');args=parser.parse_args();CACHE.mkdir(parents=True,exist_ok=True);OUT.mkdir(exist_ok=True)
 script=CACHE/'tex-svg.js'
 if not script.exists():
  req=urllib.request.Request('https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js',headers={'User-Agent':'GNSS-doc-preview/1.0'})
  with urllib.request.urlopen(req,timeout=25) as response:script.write_bytes(response.read())
 report={'date':'2026-12-07','preview_type':'local MarkdownIt + MathJax SVG; not a screenshot of GitHub unless live section is present','mathjax_version':'3.2.2','views':[]}
 with sync_playwright() as p:
  browser=p.chromium.launch(executable_path=str(EDGE),headless=True,args=['--disable-gpu']);context=browser.new_context(viewport={'width':1360,'height':1000},device_scale_factor=1)
  for rel in ['README.md','docs/research/04_EVALUATION.md','docs/research/11_RESEARCH_GUIDE.md','docs/research/05_EXPERIMENTS.md','docs/research/13_EXPERIMENT_CATALOG.md']:
   path,count=render(rel);page=context.new_page();page.goto(path.as_uri(),wait_until='load',timeout=45000);page.wait_for_function('window.MathJax && MathJax.startup && MathJax.startup.promise',timeout=30000);page.evaluate('MathJax.startup.promise');page.evaluate('document.fonts.ready')
   errors=page.locator('[data-mml-node="merror"],mjx-merror,.mjx-merror').count();rendered=page.locator('mjx-container').count();broken=page.locator('img').evaluate_all('(images)=>images.filter(i=>!i.complete||!i.naturalWidth).map(i=>i.src)')
   assert not errors,(rel,'math errors');assert rendered>=count,(rel,rendered,count);assert not broken,broken
   for width in ([1360,390] if rel=='README.md' else [1360]):
    page.set_viewport_size({'width':width,'height':1000 if width>600 else 844});page.wait_for_timeout(150)
    overflow=page.evaluate('document.documentElement.scrollWidth>window.innerWidth+1');assert not overflow,(rel,width,'page overflow')
    record={'document':rel,'width':width,'math_expressions':count,'rendered_math':rendered,'math_errors':errors,'page_horizontal_overflow':overflow,'broken_images':broken,'tables':page.locator('table').count()}
    if rel=='README.md':
     name='home_desktop.png' if width>600 else 'home_mobile.png';top='home_desktop_top.png' if width>600 else 'home_mobile_top.png';page.screenshot(path=str(OUT/top));page.screenshot(path=str(OUT/name),full_page=True);record['screenshot']='preview/'+name;record['viewport_screenshot']='preview/'+top
    if rel=='docs/research/04_EVALUATION.md':
     heading=page.locator('h3').filter(has_text='3.1 CRPS').first;heading.evaluate('(e)=>e.scrollIntoView({block:"start"})');page.screenshot(path=str(OUT/'metrics_crps.png'));record['screenshot']='preview/metrics_crps.png'
    report['views'].append(record)
   page.close()
  if args.live:
   page=context.new_page();page.goto('https://github.com/langwangluoji/gnss-western-us-zwd',wait_until='domcontentloaded',timeout=45000)
   article=page.locator('article.markdown-body').first;article.wait_for(timeout=20000)
   assert '先把表格里的名字读清楚' in article.inner_text(),'GitHub has not served the updated README yet'
   page.wait_for_function('() => document.querySelectorAll("article math").length >= 7',timeout=25000);page.evaluate('document.fonts.ready');page.wait_for_timeout(500)
   article.locator('h1').first.evaluate('(e)=>e.scrollIntoView({block:"start"})');page.evaluate('window.scrollBy(0,-90)');page.wait_for_timeout(250);page.screenshot(path=str(OUT/'github_live.png'))
   report['live_github']={'url':page.url,'updated_readme_observed':True,'screenshot':'preview/github_live.png'};page.close()
   page=context.new_page();page.goto('https://github.com/langwangluoji/gnss-western-us-zwd/blob/main/docs/research/04_EVALUATION.md',wait_until='domcontentloaded',timeout=45000)
   article=page.locator('article.markdown-body').first;article.wait_for(timeout=20000)
   page.wait_for_function('() => document.querySelectorAll("article math").length >= 65',timeout=25000)
   errors=article.locator('merror').count();assert errors==0
   raw=article.locator('p,td').evaluate_all('(es)=>es.map(e=>e.textContent).filter(t=>t.includes("$"))');assert not raw,raw
   # Check escapes survived: a set brace, a negative spacing command and a norm.
   tex=article.locator('math').evaluate_all('(es)=>es.map(e=>e.getAttribute("data-latex")||"")')
   for token in [r'\{',r'\!',r'\|']:assert any(token in t for t in tex),('lost TeX escape',token)
   heading=article.locator('h3').filter(has_text='3.1 CRPS').first;heading.scroll_into_view_if_needed();page.wait_for_timeout(500);page.screenshot(path=str(OUT/'github_metrics_live.png'))
   report['live_github']['metrics']={'url':page.url,'math_expressions_rendered':len(tex),'math_errors':errors,'unrendered_dollar_expressions':len(raw),'tex_escapes_preserved':True,'screenshot':'preview/github_metrics_live.png'};page.close()
   report['live_github']['content_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
  context.close();browser.close()
 (HERE/'preview.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
