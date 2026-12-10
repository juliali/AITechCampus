# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 离线分页识别与卷间比对

可输入一份或多份原件。先提取 PDF 文字层，纯扫描页本机 OCR。混合页、错误文字层用 --force-ocr 重识别。输出原文、页行、主题上下文和文字差异。需要 Python 的 pypdf、pypdfium2、Pillow，Windows 另需系统中文 OCR 语言包；其他系统需本地 Tesseract 及 chi_sim。手写、旋转或低清材料需核原页；不把字面未命中当作反证。

```console
python scripts/scan.py "examples/工具核验/第1卷.pdf" "examples/工具核验/第2卷.pdf" --topic 离开 --topic 衣服
```

### 两份业务清单逐项比对

先从原材料提取两份有原件定位的 UTF-8 CSV，按「诊疗节点、病历号」联结，只比较「记载时间、操作记录」。一对多保留候选，不强配；所引同名主体和业务键须人工核实。

```console
python scripts/align.py "examples/工具核验/左表.csv" "examples/工具核验/右表.csv"
```

### 多来源事件时间线

以有证据的最早日、最晚日和原话录入；无日期的事件留空。输出重叠区间与未知日期，排序次序不证明因果。

```console
python scripts/chronology.py "examples/工具核验/事件.json"
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
