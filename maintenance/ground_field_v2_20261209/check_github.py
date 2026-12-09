from pathlib import Path
from playwright.sync_api import sync_playwright
import json
out=Path('maintenance/ground_field_v2_20261209')
url='https://github.com/langwangluoji/gnss-western-us-zwd/blob/codex/data-compaction-20261127/docs/research_notes/2026-12-09-ground-field-v2-design.md'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True)
 page=b.new_page(viewport={'width':1500,'height':1100});res=page.goto(url,wait_until='networkidle',timeout=60000)
 page.locator('article').wait_for(timeout=30000)
 article=page.locator('article');article.get_by_text('训练先均值回归预热',exact=False).scroll_into_view_if_needed();page.wait_for_timeout(1500);page.screenshot(path=str(out/'github-math.png'));article.screenshot(path=str(out/'github-preview.png'))
 images=article.locator('img').evaluate_all('(xs)=>xs.map(x=>({src:x.src,complete:x.complete,width:x.naturalWidth}))')
 assert 'The following macros are not allowed' not in article.inner_text()
 math=article.locator('math, mjx-container, .MathJax, .katex').count()
 links=article.locator('a').evaluate_all('(xs)=>xs.map(x=>x.href)')
 result={'url':url,'http_status':res.status,'images':images,'math_render_nodes':math,'links':links}
 (out/'github-check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'http_status':res.status,'images':images,'math_render_nodes':math},ensure_ascii=False));b.close()
