# main.py
import argparse
import asyncio
import yaml
from pathlib import Path
from tqdm import tqdm
from cot_builder.parser import MinerUParser, DataType
from cot_builder.knowledge_extractor import KnowledgeExtractor
from cot_builder.cot_generator import CoTGenerator
from cot_builder.dataset_formatter import DatasetFormatter

async def process_pipeline(config: dict, mineru_dir: str):
    """
    执行完整的数据处理和数据集生成流水线。
    """
    # 步骤 1: 解析 MinerU 输出
    print("🚀 开始执行多模态思维链数据集构建流水线...")
    parser = MinerUParser(mineru_dir)
    elements = parser.parse_elements()

    # 将元素按类型分组
    text_elements = [e for e in elements if e.type == DataType.TEXT]
    image_elements = [e for e in elements if e.type == DataType.IMAGE]
    table_elements = [e for e in elements if e.type == DataType.TABLE]
    formula_elements = [e for e in elements if e.type == DataType.FORMULA]
    
    # 构建页面文本上下文索引，用于图像分析
    page_text_context = {}
    for elem in text_elements:
        page = elem.metadata.get('page')
        if page not in page_text_context:
            page_text_context[page] = []
        page_text_context[page].append(elem.content)

    # 步骤 2 & 3: 并行抽取知识和QA，并收集
    print("🧠 正在调用大模型进行知识抽取和 QA 生成...")
    extractor = KnowledgeExtractor(config)
    cot_generator = CoTGenerator()
    
    tasks = []
    # 为每种类型的元素创建异步任务
    for elem in tqdm(elements, desc="创建任务"):
        context = None
        if elem.type == DataType.IMAGE:
            page = elem.metadata.get('page')
            context = " ".join(page_text_context.get(page, []))
        tasks.append((extractor.extract_qa_from_element(elem, context), elem))
    
    # 使用信号量控制图像任务的并发数量
    semaphore = asyncio.Semaphore(config['processing']['max_image_tasks_in_parallel'])
    
    async def run_with_semaphore(task, element):
        if element.type == DataType.IMAGE:
            async with semaphore:
                return await task
        return await task

    # 执行所有任务
    results = await asyncio.gather(*(run_with_semaphore(task, elem) for task, elem in tasks))

    # 收集结果
    for result, element in zip(results, (elem for _, elem in tasks)):
        cot_generator.add_qa_pairs(result, element)

    final_dataset = cot_generator.generate_dataset()
    
    # 步骤 4: 格式化并保存最终的数据集
    formatter = DatasetFormatter(config['processing']['output_dir'])
    formatter.format_and_save(final_dataset)
    
    print("🎉 流水线执行完毕！")

def main():
    parser = argparse.ArgumentParser(description="多模态思维链数据集构建工具")
    parser.add_argument("--mineru-dir", required=True, help="包含 MinerU 输出文件的目录路径。")
    parser.add_argument("--config-file", default="./configs/config.yaml", help="项目配置文件的路径。")
    args = parser.parse_args()

    # 加载配置
    with open(args.config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 检查输出目录是否存在
    Path(config['processing']['output_dir']).mkdir(parents=True, exist_ok=True)
    
    # 运行异步处理流程
    asyncio.run(process_pipeline(config, args.mineru_dir))

if __name__ == "__main__":
    main()