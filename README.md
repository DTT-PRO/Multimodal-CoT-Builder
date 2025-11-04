# 多模态思维链数据集构建器 (Multimodal-CoT-Builder)

`Multimodal-CoT-Builder` 是一个强大的数据处理流水线，旨在将从学术文献（特别是通过 `MinerU` 等工具解析的）中提取的原始多模态内容，转化为结构化、高质量、可用于多模态大模型微调的思维链（Chain-of-Thought, CoT）数据集。

## ✨ 功能特性

- **多模态解析**: 智能解析包含文本、图像、表格、公式等多种类型的内容。
- **上下文感知QA生成**: 利用大型视觉语言模型（如 GPT-4V），结合上下文信息（如图像的临近文本）进行精准的 QA 对生成。
- **多源推理**: 从文本、图像、表格、公式等不同模态中分别生成需要推理才能解答的 QA 对。
- **并发处理**: 异步执行 API 调用，并通过信号量控制并发数，高效处理大量数据。
- **标准化输出**: 自动将生成的 CoT 数据转换为 `ShareGPT` 和 `Alpaca` 等主流微调框架兼容的格式。

## 🚀 快速开始

### 1. 环境准备

克隆本仓库并安装所需的依赖项：

```bash
git clone https://github.com/your-username/Multimodal-CoT-Builder.git
cd Multimodal-CoT-Builder
pip install -r requirements.txt
```

### 2. 配置

复制并重命名配置文件，然后填入你的信息：

```bash
cp configs/config.yaml.template configs/config.yaml
```

编辑 `configs/config.yaml`，至少需要填入你的 OpenAI API 密钥：

```yaml
openai:
  api_key: "sk-YOUR_API_KEY_HERE"
  # vision_model: "gpt-4-vision-preview" # 可选，默认为此模型
  # text_model: "gpt-4-turbo-preview"   # 可选，默认为此模型
```

### 3. 准备数据

将 `MinerU` 工具的输出文件夹放置在项目可访问的位置。例如，一个名为 `mineru_output_paper1` 的文件夹。

### 4. 运行流水线

执行主脚本，并指定 `MinerU` 的输出目录：

```bash
python main.py --mineru-dir /path/to/your/mineru_output_paper1
```

### 5. 查看结果

处理完成后，所有生成的数据集文件将位于 `output_dataset/` 目录（或你在配置文件中指定的 `output_dir`）中，包括：

- `dataset_sharegpt.json`: ShareGPT 格式，适用于多轮对话微调。
- `dataset_alpaca.json`: Alpaca 格式，适用于指令微调。
- `dataset_cot_raw.json`: 包含所有元数据的原始 CoT 数据，便于进一步分析。

## 🔧 项目结构

```
Multimodal-CoT-Builder/
├── main.py                     # 主执行脚本
├── cot_builder/                # 核心逻辑模块
│   ├── parser.py               # 解析 MinerU 输出
│   ├── knowledge_extractor.py  # 调用 LLM 抽取 QA
│   ├── cot_generator.py        # 整合 QA 数据
│   └── dataset_formatter.py    # 格式化为标准数据集
├── configs/
│   └── config.yaml             # 配置文件
├── requirements.txt            # Python 依赖
└── README.md                   # 本说明文件
```

## 💡 如何扩展

- **支持新的解析源**: 在 `cot_builder/` 下创建一个新的解析器类（如 `MyFormatParser`），使其输出 `MultimodalElement` 列表，然后在 `main.py` 中替换 `MinerUParser`。
- **定制 Prompt**: 直接修改 `cot_builder/knowledge_extractor.py` 中的 prompt 字符串，以适应不同的领域或抽取要求。
- **添加新的输出格式**: 在 `cot_builder/dataset_formatter.py` 中添加一个新的 `_to_my_format()` 方法，并在 `format_and_save` 中调用它。
