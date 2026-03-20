import os
from datasets import load_dataset
from tqdm import tqdm

# 1. 配置你的输入目录、输出 Parquet 路径，以及图片保存路径
input_dir = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/trl/Draft_data/MathCanvas-Instruct/data/train" 
output_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/trl/Draft_data/mathcanvas_reformatted.parquet"
image_save_dir = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/native_mm/duanchengqi/Math-Code/trl/Draft_data/MathCanvas-Instruct/data/images"

# 确保图片保存目录存在
os.makedirs(image_save_dir, exist_ok=True)
print(f"📁 图片将被保存至: {image_save_dir}")

print("⏳ 正在加载原始 Parquet 文件...")
# 注意：使用 data_files 来匹配通配符
ds = load_dataset("parquet", data_files=f"{input_dir}/*.parquet", split="train")

def extract_pure_text(interleave_data):
    """从 interleave 格式中提取并拼接纯文本"""
    texts = []
    if isinstance(interleave_data, list) and len(interleave_data) > 0 and isinstance(interleave_data[0], dict):
        for item in interleave_data:
            if item.get("type") == "text":
                texts.append(item.get("content", ""))
    elif isinstance(interleave_data, dict) and "type" in interleave_data and "content" in interleave_data:
        for t, c in zip(interleave_data["type"], interleave_data["content"]):
            if t == "text":
                texts.append(c)
                
    return "\n".join(texts).strip()

def process_row(row):
    # 1. 提取 problem
    cleaned_problem = extract_pure_text(row.get("question_interleave", []))
    
    # 2. 提取 solution (你指定了只用 answer)
    cleaned_solution = row.get("answer", "")
    
    # 3. 处理图片：保存到本地并记录路径
    images = row.get("question_images", [])
    # 获取当前题目的唯一 ID (如 "mathcanvas_instruct_2")，如果没有则用个默认的
    row_id = row.get("id", "unknown_id") 
    image_paths = []
    
    for idx, img in enumerate(images):
        if img is not None:
            # 统一转成 RGB 模式，防止有些带透明通道的 PNG 存 JPG 会报错
            if img.mode != 'RGB':
                img = img.convert('RGB')
                
            # 命名规则：题目ID_图片索引.jpg (例如: mathcanvas_instruct_2_0.jpg)
            file_name = f"{row_id}_{idx}.jpg"
            file_path = os.path.join(image_save_dir, file_name)
            
            # 把图片保存到硬盘/分布式存储
            img.save(file_path)
            
            # 将绝对路径加入列表
            image_paths.append(file_path)
    return {
        "image": image_paths,
        "problem": cleaned_problem,
        "solution": cleaned_solution
    }

print("🚀 开始并行提取图片和转换数据格式...")
# 这里你设置了 num_proc=1。如果在分布式存储上存 20 万张图片很慢，
# 建议把这里的 1 改成 8 或者 16，多进程存图会快非常多！
formatted_ds = ds.map(
    process_row, 
    remove_columns=ds.column_names, 
    num_proc=16,
    desc="Extracting & Saving Images"
)

print(f"💾 正在保存为全新的 Parquet 文件...")
formatted_ds.to_parquet(output_path)

print(f"✅ 转换完成！共处理了 {len(formatted_ds)} 条数据，保存在: {output_path}")
print(f"🖼️ 所有的图片已经全部提取并保存在了: {image_save_dir}")