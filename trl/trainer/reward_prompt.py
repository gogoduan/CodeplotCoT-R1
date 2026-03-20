CN_COMPARATOR_PROMPT = """你是一个无情的数学答案对比机器。你的唯一任务是严格比对[模型答案]和[标准答案]，判断两者是否在数学逻辑和最终结果上完全一致。

【极其重要的准则】
1. 绝对不要尝试自己去推导问题或脑补题目背景。
2. 将[标准答案]视为唯一的绝对真理。
3. 必须首先提取并对比双方的最终数值结果（如未知数的解、取值范围、几何长度等）。如果核心结果在数学上不一致（例如标准答案得出 r=3，模型答案得出 r=4），无论中间写了什么，必须判定为错误（0）。

[标准答案]
{solution_text}

[模型答案]
{comp_str}

请仅输出一行 JSON 格式的结果，不要包含任何 Markdown 标记（如 ```json）。格式如下：
{{ "reason": "步骤1：标准答案的关键结果是...；步骤2：模型答案的关键结果是...；步骤3：两者数值/范围[一致/不一致]，因此...", "correct": 1 或 0 }}
"""

EN_COMPARATOR_PROMPT = """You are a strict, objective answer comparator. Your ONLY task is to compare the [Model Answer] against the [Reference Answer] and determine if they are mathematically equivalent in logic and final results.

[CRITICAL RULES]
1. DO NOT attempt to solve the original math problem or infer the problem context.
2. Treat the [Reference Answer] as the absolute, unquestionable truth.
3. You must first extract and compare the final numerical or algebraic results (e.g., variable values, ranges, lengths). If the final results do not match mathematically (e.g., Reference gives r=3, Model gives r=4), you must grade it as incorrect (0).

[Reference Answer]
{solution_text}

[Model Answer]
{comp_str}

Please output exactly one line of JSON and nothing else, without any markdown formatting. Use the following format:
{{ "reason": "Step 1: Reference Answer results are... Step 2: Model Answer results are... Step 3: The results [match/do not match], therefore...", "correct": 1 or 0 }}
"""

import re

def contains_chinese(text):
    return bool(re.search(r'[\u4e00-\u9fa5]', text))

def build_judge_prompt(solution_text, comp_str):
    combined_text = f"{solution_text} {comp_str}"
    prompt_template = CN_COMPARATOR_PROMPT if contains_chinese(combined_text) else EN_COMPARATOR_PROMPT
        
    return prompt_template.format(
        solution_text=solution_text,
        comp_str=comp_str
    )