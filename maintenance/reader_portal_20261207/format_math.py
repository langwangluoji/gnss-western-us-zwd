"""Preserve TeX through GitHub Markdown, including adjacent Chinese text."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
FILES = ['README.md', 'HANDOFF_FOR_GPT.md', 'docs/research/00_CHARTER.md',
         'docs/research/03_MODELS.md', 'docs/research/04_EVALUATION.md',
         'docs/research/06_RESULTS.md', 'docs/research/11_RESEARCH_GUIDE.md']

for name in FILES:
    path = ROOT / name
    source = path.read_text(encoding='utf-8')
    # A fenced math block passes TeX escapes intact to GitHub's math renderer.
    text = re.sub(r'^\$\$\s*\n([\s\S]*?)^\$\$\s*$',
                  lambda m: '```math\n' + m.group(1).rstrip() + '\n```',
                  source, flags=re.M)
    # GitHub's code-delimited inline syntax handles Chinese adjacency reliably.
    text = re.sub(r'(?<![\\$])\$(?![$`])([^\n$]+?)(?<![\\`])\$',
                  lambda m: '$`' + m.group(1) + '`$', text)
    if text != source:
        path.write_text(text, encoding='utf-8', newline='\n')
        print(name)
