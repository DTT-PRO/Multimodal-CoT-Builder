# cot_builder/knowledge_extractor.py
import base64
import json
import re
from typing import Dict, Any, Optional
from openai import OpenAI, AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential
from .parser import MultimodalElement, DataType

class KnowledgeExtractor:
    """
    使用 OpenAI 模型从不同的多模态元素中抽取结构化知识和 QA 对。
    """
    def __init__(self, config: Dict):
        self.config = config['openai']
        self.processing_config = config['processing']
        self.client = AsyncOpenAI(
            api_key=self.config['api_key'],
            base_url=self.config['base_url'],
            max_retries=self.processing_config['max_retries']
        )

    def _encode_image_to_base64(self, image_path: str) -> Optional[str]:
        """将图像文件编码为 Base64 字符串。"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            print(f"错误: 无法编码图像 {image_path}: {e}")
            return None

    def _extract_json_from_response(self, text: str) -> Dict:
        """从模型的文本响应中稳健地提取 JSON 对象。"""
        # 优先匹配 ```json ... ``` 代码块
        match = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", text)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        
        # 其次匹配第一个完整的 {...} 结构
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        print("警告: 未能在模型响应中找到有效的 JSON。")
        return {}

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(3))
    async def _call_openai_api(self, model: str, messages: list, max_tokens: int) -> Dict:
        """带重试机制的异步 OpenAI API 调用封装。"""
        response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.1,
            response_format={"type": "json_object"} # 强制JSON输出
        )
        content = response.choices[0].message.content
        return self._extract_json_from_response(content)

    async def extract_qa_from_element(self, element: MultimodalElement, context: Optional[str] = None) -> Dict:
        """根据元素类型，分派到不同的QA提取函数。"""
        if element.type == DataType.TEXT:
            return await self._extract_qa_from_text(element.content)
        elif element.type == DataType.IMAGE:
            return await self._extract_qa_from_image(element.content, element.metadata, context)
        elif element.type == DataType.TABLE:
            return await self._extract_qa_from_table(element.content)
        elif element.type == DataType.FORMULA:
            return await self._extract_qa_from_formula(element.content)
        return {}

    async def _extract_qa_from_text(self, text: str) -> Dict:
        """从文本段落生成QA对。"""
        prompt = f"""
        基于以下关于钠离子电池的科研文本，生成1-2个高质量的问答（QA）对。
        每个QA对都必须包含一个问题、一个详细的思维链（chain-of-thought）和最终答案。
        问题应该具有深度，需要通过推理才能解答。
        
        文本内容:
        ---
        {text[:3000]}
        ---
        
        请严格按照以下JSON格式返回，所有内容使用中文:
        {{
            "qa_pairs": [
                {{
                    "question": "（一个深刻、具体的技术问题）",
                    "chain_of_thought": [
                        "步骤1：分析问题，识别关键信息。",
                        "步骤2：在文本中定位相关证据和数据。",
                        "步骤3：根据证据进行逻辑推理和计算。",
                        "步骤4：总结得出最终答案。"
                    ],
                    "answer": "（一个全面、精确的答案，包含具体数值和结论）"
                }}
            ]
        }}
        """
        messages = [{"role": "user", "content": prompt}]
        return await self._call_openai_api(self.config['text_model'], messages, 2048)

    async def _extract_qa_from_image(self, image_path: str, metadata: Dict, context: Optional[str]) -> Dict:
        """从图像（结合上下文）生成QA对。"""
        base64_image = self._encode_image_to_base64(image_path)
        if not base64_image:
            return {}

        context_text = f"相关文本上下文：{context}" if context else "无额外的文本上下文。"
        caption = metadata.get('caption', '无图标题')

        prompt = f"""
        分析这张关于钠离子电池研究的科学图像及其上下文信息，生成1-2个高质量的、需要结合图像和文本才能回答的问答（QA）对。
        
        图像标题: {caption}
        {context_text}

        QA对必须包含问题、思维链和答案。问题应探索图像中的数据和趋势，并与文本信息关联。
        
        请严格按照以下JSON格式返回，所有内容使用中文:
        {{
            "qa_pairs": [
                {{
                    "question": "（一个需要结合图像视觉信息和文本上下文才能回答的问题）",
                    "chain_of_thought": [
                        "步骤1：理解问题，识别需要从图像和文本中获取哪些信息。",
                        "步骤2：仔细观察图像，提取关键视觉特征、数据点或趋势。",
                        "步骤3：从文本上下文中寻找补充信息或解释。",
                        "步骤4：整合视觉和文本信息，进行综合分析和推理。",
                        "步骤5：得出结论并形成答案。"
                    ],
                    "answer": "（一个结合了图像分析和文本理解的综合性答案）"
                }}
            ]
        }}
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]
            }
        ]
        return await self._call_openai_api(self.config['vision_model'], messages, 3072)

    async def _extract_qa_from_table(self, table_content: str) -> Dict:
        """从表格数据生成QA对。"""
        prompt = f"""
        分析以下关于钠离子电池材料性能的表格数据，生成1-2个需要进行数据对比或趋势分析才能回答的问答（QA）对。
        
        表格内容:
        ---
        {table_content}
        ---
        
        QA对必须包含问题、思维链和答案。思维链应体现数据比较和推理过程。
        
        请严格按照以下JSON格式返回，所有内容使用中文:
        {{
            "qa_pairs": [
                {{
                    "question": "（一个关于表格数据的比较性或分析性问题）",
                    "chain_of_thought": [
                        "步骤1：识别问题所涉及的关键性能指标和材料。",
                        "步骤2：在表格中定位并提取相应的数值。",
                        "步骤3：对提取的数据进行比较或计算。",
                        "步骤4：基于分析结果总结出结论。"
                    ],
                    "answer": "（一个基于表格数据分析得出的精确答案）"
                }}
            ]
        }}
        """
        messages = [{"role": "user", "content": prompt}]
        return await self._call_openai_api(self.config['text_model'], messages, 2048)

    async def _extract_qa_from_formula(self, formula: str) -> Dict:
        """从公式生成QA对。"""
        prompt = f"""
        分析以下来自钠离子电池研究领域的公式，生成1个解释其物理意义或计算方法的问答（QA）对。
        
        公式: {formula}
        
        QA对必须包含问题、思维链和答案，解释公式中各符号的含义及公式的应用。
        
        请严格按照以下JSON格式返回，所有内容使用中文:
        {{
            "qa_pairs": [
                {{
                    "question": "（一个关于该公式含义或应用的问题）",
                    "chain_of_thought": [
                        "步骤1：识别公式的类型（化学式或数学方程）。",
                        "步骤2：解析公式中的各个符号或组成部分的含义。",
                        "步骤3：阐述这些部分之间的关系以及整个公式的物理/化学意义。",
                        "步骤4：说明该公式在研究中的具体应用场景。"
                    ],
                    "answer": "（对公式的详细解释和说明）"
                }}
            ]
        }}
        """
        messages = [{"role": "user", "content": prompt}]
        return await self._call_openai_api(self.config['text_model'], messages, 2048)