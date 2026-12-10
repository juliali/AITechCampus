# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 分段执行金额

每项生效债务独立运行，输入首个计息日、截止日、经核日率、期初余额和有依据的抵充分项。含首日与截止日，付款当日计至当日后减本；停计区间仅影响加倍部分。不同到期日、判定基数或利率须分项分段。抵充顺序由执行名义、法律及当事人约定先核，不由模型自行分配。[最高法迟延履行利息解释](https://www.court.gov.cn/zixun/xiangqing/6628.html)

```console
python scripts/execution.py "examples/工具核验/case.json"
```

### 离线分页识别与卷间比对

可输入一份或多份原件。先提取 PDF 文字层，纯扫描页本机 OCR。混合页、错误文字层用 --force-ocr 重识别。输出原文、页行、主题上下文和文字差异。需要 Python 的 pypdf、pypdfium2、Pillow，Windows 另需系统中文 OCR 语言包；其他系统需本地 Tesseract 及 chi_sim。手写、旋转或低清材料需核原页；不把字面未命中当作反证。

```console
python scripts/scan.py "examples/工具核验/第1卷.pdf" "examples/工具核验/第2卷.pdf" --topic 离开 --topic 衣服
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
