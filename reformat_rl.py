from datasets import load_dataset, Features, Sequence, Image as HfImage, Value
from PIL import Image
import os

# 1. 你的原始数据集路径
RAW_DATA_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/trl/Math-VR-RL"
# 期望保存处理后数据的路径
SAVE_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/trl/Math-VR-RL-Processed"

print("正在加载原始数据集...")
dataset = load_dataset(RAW_DATA_PATH, split="train")

def make_conversation_batched(examples):
    prompts = []
    all_images = []
    solutions = []
    
    # examples 是一个包含多个样本的字典的列表
    for i in range(len(examples["problem"])):
        try:
            # === 1. 构建当前样本的 prompt (暂不添加到总列表) ===
            current_prompt = [
                {"role": "user", "content": {"type": "text", "text": examples["problem"][i]}},
            ]
            current_solution = examples["solution"][i]
            
            # === 2. 处理当前样本的图片 ===
            curr_images = []
            for img_path in examples["image"][i]:
                # 替换旧的路径前缀
                # new_path = img_path.replace(
                #     "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/3A/multimodal/duanchengqi/datasets/questions", 
                #     "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/data"
                # )
                # 确保即使路径以 / 开头也能正确处理
                # if not new_path.startswith("/"):
                #     new_path = "/" + new_path
                    
                # 如果这里图片不存在或损坏，会直接触发 Exception 跳到 except 块
                curr_images.append(Image.open(img_path).convert("RGB"))
                
            processed_images = []
            for img in curr_images:
                if img.size[0] > 512:
                    processed_images.append(img.resize((512, 512)))
                elif img.size[0] < 224:
                    processed_images.append(img.resize((224, 224)))
                else:
                    processed_images.append(img)
            
            # === 3. 只有当上面所有操作都没报错时，才将三元组统一加入总列表 ===
            prompts.append(current_prompt)
            all_images.append(processed_images)
            solutions.append(current_solution)
            
        except Exception as e:
            print(f"丢弃样本 {i}，原因: {e}")
            # 捕获异常：只要上面有任何一行报错，就会直接来到这里
            # 当前 sample 的数据不会被 append，从而实现了自动丢弃整个坏样本
            # print(f"丢弃样本 {i}，原因: {e}") # 如果你想看具体是什么错误，可以取消注释这行
            continue

    # 返回的列表长度可能会小于传入的 batch_size，Hugging Face 会自动处理这种过滤
    return {"prompt": prompts, "images": all_images, "solution": solutions}

print("开始多进程离线处理图片和格式 (带自动异常过滤)...")
# 获取原始列名，方便处理完后直接移除，节省硬盘空间
original_columns = dataset.column_names

processed_dataset = dataset.map(
    make_conversation_batched,
    batched=True,
    batch_size=100,      
    num_proc=16,         
    remove_columns=original_columns, # 清理掉原始的 "problem", "image" 等列
    desc="Processing and resizing images"
)

# 2. 强制指定特征类型，确保 PIL Image 被正确序列化为二进制保存
new_features = Features({
    "prompt": Sequence({
        "role": Value("string"),
        "content": {
            "type": Value("string"),
            "text": Value("string")
        }
    }),
    "images": Sequence(HfImage()), 
    "solution": Value("string")
})

processed_dataset = processed_dataset.cast(new_features)

print(f"处理完成！有效样本数: {len(processed_dataset)} (原样本数: {len(dataset)})")
print(f"正在将处理好的数据持久化到: {SAVE_PATH}")
processed_dataset.save_to_disk(SAVE_PATH)
print("✅ 离线数据构建并保存完成！")