# cot_builder/dataset_formatter.py
import json
from pathlib import Path
from typing import List, Dict

class DatasetFormatter:
    """
    将生成的思维链数据集转换为不同微调框架所需的标准格式。
    """
    def __init__(self, output_dir: str):
        self.output_path = Path(output_dir)
        self.output_path.mkdir(parents=True, exist_ok=True)

    def format_and_save(self, data: List[Dict]):
        """
        执行所有格式化转换并保存结果。
        """
        print("📝 正在将数据格式化为 ShareGPT 和 Alpaca 格式...")
        
        # 转换为 ShareGPT 格式
        sharegpt_data = self._to_sharegpt(data)
        self._save_json(sharegpt_data, "dataset_sharegpt.json")
        
        # 转换为 Alpaca 格式
        alpaca_data = self._to_alpaca(data)
        self._save_json(alpaca_data, "dataset_alpaca.json")

        # 保存原始的、包含所有元数据的CoT数据
        self._save_json(data, "dataset_cot_raw.json")
        
        print(f"✅ 数据集已保存至目录: {self.output_path}")

    def _save_json(self, data: List[Dict], filename: str):
        """将数据保存为JSON文件。"""
        with open(self.output_path / filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _to_sharegpt(self, data: List[Dict]) -> List[Dict]:
        """转换为 ShareGPT 多轮对话格式。"""
        sharegpt_list = []
        for item in data:
            if not item.get('question') or not item.get('answer'):
                continue
            
            # 构建思维链的详细回答
            cot_answer = "让我一步步思考：\n" + "\n".join(f"- {step}" for step in item.get('chain_of_thought', []))
            cot_answer += f"\n\n因此，最终答案是：{item['answer']}"
            
            conversation = {
                "conversations": [
                    {"from": "human", "value": item['question']},
                    {"from": "gpt", "value": cot_answer}
                ]
            }
            
            # 如果有图像，添加到对话中
            if "image_path" in item:
                # ShareGPT 格式通常在顶层或 'human' turn 中包含图像
                conversation["image"] = item["image_path"]

            sharegpt_list.append(conversation)
        return sharegpt_list

    def _to_alpaca(self, data: List[Dict]) -> List[Dict]:
        """转换为 Alpaca 指令微调格式。"""
        alpaca_list = []
        for item in data:
            if not item.get('question') or not item.get('answer'):
                continue

            # 思维链可以作为输出的一部分
            output = "思维链：\n" + "\n".join(f"- {step}" for step in item.get('chain_of_thought', []))
            output += f"\n\n答案：{item['answer']}"
            
            alpaca_item = {
                "instruction": item['question'],
                "input": "",  # Alpaca 格式中，图像路径通常放在 input 或一个专门的字段
                "output": output
            }
            
            # 如果有图像，将其路径添加到 'images' 字段（兼容LLaVA-Factory）
            if "image_path" in item:
                alpaca_item["images"] = [item["image_path"]]

            alpaca_list.append(alpaca_item)
        return alpaca_list
