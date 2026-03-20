import json
import pandas as pd
from tqdm import tqdm
from datasets import Dataset, Features, Value, Image

input_path = "data_filtered_2500_final_pad.jsonl"
output_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/trl/Draft_data/data_filtered_2500_final_pad_hf.parquet"

records = []
with open(input_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(tqdm(f)):
        if i > 100:  # 可删，调试限制
            break
        line = line.strip()
        if not line:
            continue
        data = json.loads(line)

        # 提取 human & gpt 内容
        human = next((c["value"] for c in data["conversations"] if c["from"] == "human"), "")
        gpt = next((c["value"] for c in data["conversations"] if c["from"] == "gpt"), "")

        # 获取非 _rec 图片路径
        image_paths = [p for p in data.get("image", []) if "_rec" not in p]

        gpt_clean = gpt.replace("<image>", "").strip()

        record = {
            "image": image_paths,
            "problem": human.strip().replace("<image>", ""),
            "solution": gpt_clean,
        }
        records.append(record)

# 转成 HF Dataset
dataset = Dataset.from_pandas(pd.DataFrame(records))
dataset.to_parquet(output_path)

print(f"✅ Saved {len(dataset)} samples to {output_path} with Image feature.")