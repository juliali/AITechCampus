# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 离线分页识别与卷间比对

可输入一份或多份原件。先提取 PDF 文字层，纯扫描页本机 OCR。混合页、错误文字层用 --force-ocr 重识别。输出原文、页行、主题上下文和文字差异。需要 Python 的 pypdf、pypdfium2、Pillow，Windows 另需系统中文 OCR 语言包；其他系统需本地 Tesseract 及 chi_sim。手写、旋转或低清材料需核原页；不把字面未命中当作反证。

```console
python scripts/scan.py "examples/工具核验/第1卷.pdf" "examples/工具核验/第2卷.pdf" --topic 离开 --topic 衣服
```

### 逐项金额底稿

适用算式「交付本金 −已归本金回款 +已核可入账利息 −已归利息回款」。旧据换据不得重复计本；未分配回款另列。 独立方案、主体与币种分别汇总；缺证行不计入。示例列名是输入字段，输出保留输入、算项和原件位置。

```console
python scripts/worksheet.py "examples/工具核验/分项.json"
```

### 本金与利息流水

单利按左闭右开分段，输入已核利率及还款抵充。不推定法律上限或换据资本化；截止日作为不含的区间终点。融资租赁另核租物处置与费用。

```console
python scripts/loan.py "examples/工具核验/借款流水.json"
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
