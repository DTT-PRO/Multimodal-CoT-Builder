# cot_builder/parser.py
import json
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
import hashlib

# 定义数据结构
class DataType(Enum):
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    FORMULA = "formula"

@dataclass
class MultimodalElement:
    """定义一个标准化的多模态元素结构"""
    id: str
    type: DataType
    content: Any
    metadata: Dict[str, Any] = field(default_factory=dict)

class MinerUParser:
    """
    解析 MinerU 工具的输出文件夹，将其转换为标准化的多模态元素列表。
    """
    def __init__(self, mineru_output_dir: str):
        self.output_dir = Path(mineru_output_dir)
        self.images_dir = self.output_dir / "images"
        self._content_list = self._load_json_file("*_content_list.json")

    def _load_json_file(self, pattern: str) -> List[Dict]:
        """动态查找并加载指定模式的 JSON 文件。"""
        try:
            json_file = next(self.output_dir.glob(pattern))
            with open(json_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (StopIteration, json.JSONDecodeError) as e:
            print(f"警告: 未能找到或解析 '{pattern}' 文件: {e}")
            return []

    def parse_elements(self) -> List[MultimodalElement]:
        """
        遍历 content_list.json，生成一个包含所有多模态元素的列表。
        """
        elements = []
        if not self._content_list:
            return elements

        for item in self._content_list:
            page_num = item.get('page_num', item.get('page_idx', 0))
            elements.extend(self._parse_single_item(item, page_num))
        
        print(f"✅ 解析器: 从 MinerU 输出中成功解析了 {len(elements)} 个多模态元素。")
        return elements

    def _parse_single_item(self, item: Dict, page_num: int) -> List[MultimodalElement]:
        """解析单个 JSON 条目并创建 MultimodalElement 对象。"""
        elements = []
        elem_type_str = item.get('type', 'text').lower()
        
        # 使用内容和元数据生成一个稳定的ID
        unique_str = f"{page_num}-{elem_type_str}-{str(item.get('content', ''))[:50]}"
        elem_id = hashlib.md5(unique_str.encode()).hexdigest()[:12]

        metadata = {'page': page_num, 'bbox': item.get('bbox')}
        
        try:
            if elem_type_str == 'text':
                content = item.get('content', item.get('text', ''))
                elements.append(MultimodalElement(id=elem_id, type=DataType.TEXT, content=content, metadata=metadata))
            
            elif elem_type_str == 'image':
                img_path_str = item.get('img_path', item.get('path', ''))
                if not img_path_str: return []

                img_path = self.images_dir / Path(img_path_str).name
                if img_path.exists():
                    metadata['caption'] = item.get('image_caption', item.get('caption', ''))
                    metadata['footnote'] = item.get('image_footnote', '')
                    elements.append(MultimodalElement(id=elem_id, type=DataType.IMAGE, content=str(img_path), metadata=metadata))
                else:
                    print(f"警告: 图像文件不存在 - {img_path}")

            elif elem_type_str == 'table':
                elements.append(MultimodalElement(id=elem_id, type=DataType.TABLE, content=item.get('content', ''), metadata=metadata))
            
            elif elem_type_str in ['formula', 'equation']:
                elements.append(MultimodalElement(id=elem_id, type=DataType.FORMULA, content=item.get('content', ''), metadata=metadata))
        
        except Exception as e:
            print(f"警告: 解析元素时出错: {item}, 错误: {e}")
            
        return elements
