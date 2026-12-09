# 设计发布验证

主设计、11条实验登记、三张SVG/PNG与Gemini复核已发布。verification.json记录本地链接、格式和来源哈希；github-check.json记录在线HTTP 200、三图加载和两个数学渲染节点。已实际检查在线公式；将GitHub不支持的operatorname宏替换为mathrm。

设计发布提交包含旧提案7b82aa2；首次设计提交2ab113d，公式修复a901cbb。最终远端一致性在发布收尾提交后由git ls-remote核对。无训练、无新划分、无新测试标签读取。

verify.py本地检查；render_figures.py生成可编辑文本SVG与PNG；check_github.py使用已安装Edge/Playwright验证公开页面。外部定位文档仅记录来源哈希，复跑来源核验需该本地文件。
