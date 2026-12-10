# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 离线分页识别与卷间比对

可输入一份或多份原件。先提取 PDF 文字层，纯扫描页本机 OCR。混合页、错误文字层用 --force-ocr 重识别。输出原文、页行、主题上下文和文字差异。需要 Python 的 pypdf、pypdfium2、Pillow，Windows 另需系统中文 OCR 语言包；其他系统需本地 Tesseract 及 chi_sim。手写、旋转或低清材料需核原页；不把字面未命中当作反证。

```console
python scripts/scan.py "examples/工具核验/第1卷.pdf" "examples/工具核验/第2卷.pdf" --topic 离开 --topic 衣服
```

### 两份业务清单逐项比对

先从原材料提取两份有原件定位的 UTF-8 CSV，按「权利项、引证号」联结，只比较「引证位置、决定评价」。一对多保留候选，不强配；所引同名主体和业务键须人工核实。

```console
python scripts/align.py "examples/工具核验/左表.csv" "examples/工具核验/右表.csv"
```

### 法源版本时点筛选

先回正式文本核效力区间，再上传本地版本索引。区间含施行日、不含首个失效日；处理过渡、特别或溯及规定仍由律师回原文。

```console
python scripts/versions.py "examples/工具核验/版本.json"
```

### 公开原文获取与段落定位

对已知中国官方发布页可改用 --url 加 HTTPS 地址；动态加载、图形验证和登录应改用有权取得的文件。本地 HTML、TXT 或 PDF 可用 --file。返回原文及相邻段、页段位置和SHA256；模块不判断效力或穷尽检索。PDF 可选依赖 pypdf。

```console
python scripts/public_text.py --file "examples/工具核验/模拟发布页.html" --term 施行
```

### 授权数据离线检索

先取得有权使用的导出或官方原文，把编号、名称、别名、摘录及出处导为示例 CSV。只能在这些记录中找候选；不能自动访问法院、客户库、登记簿、付费数据库或判断冲突及法律效力。

```console
python scripts/lookup.py "examples/工具核验/授权摘录.csv" "专利"
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
