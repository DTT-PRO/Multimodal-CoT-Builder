# cot_builder/cot_generator.py
from typing import List, Dict, Any
from .parser import MultimodalElement, DataType

class CoTGenerator:
    """
    收集、整合并组织从各个模态提取的QA对，形成最终的思维链数据集。
    """
    def __init__(self):
        self.collected_qa_pairs: List[Dict] = []

    def add_qa_pairs(self, qa_result: Dict, source_element: MultimodalElement):
        """
        将提取到的QA对添加到收集中，并附加上下文元数据。
        """
        if not qa_result or 'qa_pairs' not in qa_result:
            return
            
        for qa in qa_result['qa_pairs']:
            # 为每个QA对添加丰富的元数据，用于后续的格式化和分析
            qa_entry = {
                "type": "qa_pair",
                "modality": source_element.type.value,
                "source_element_id": source_element.id,
                "question": qa.get("question"),
                "chain_of_thought": qa.get("chain_of_thought", []),
                "answer": qa.get("answer"),
            }
            # 为多模态任务附加图像路径
            if source_element.type == DataType.IMAGE:
                qa_entry["image_path"] = source_element.content
            
            self.collected_qa_pairs.append(qa_entry)

    def generate_dataset(self) -> List[Dict]:
        """
        返回所有收集到的、带有元数据的QA对作为最终数据集。
        """
        print(f"✅ CoT生成器: 共收集了 {len(self.collected_qa_pairs)} 条高质量的思维链QA对。")
        # 未来可在此处添加更复杂的任务生成逻辑，如多元素综合推理
        return self.collected_qa_pairs
