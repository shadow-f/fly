# extract_action.py
import json, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "./Qwen2.5-0.5B"          

system_prompt = (
    "你是一个无人机动作规划助手。请根据用户的中文口语描述，"
    "把任务拆解为一组标准 JSON 动作。严格遵循之前给出的 JSON 模式，"
    "不要输出额外文字、解释或代码块标记。\n\n"
    "示例:\n"
    "用户: 起飞之后往前飞两米然后原地顺时针转一圈最后降落\n"
    'JSON:{"actions":[{"type":"takeoff"},{"type":"move","direction":"forward","distance_cm":200},'
    '{"type":"rotate","direction":"cw","degrees":360},{"type":"land"}]}'
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

def text2json(sentence: str) -> dict:
    """输入中文句子，返回解析好的 JSON 字典"""
    prompt = f"{system_prompt}\n用户: {sentence}\nJSON:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    # print(repr(text))
    sentence_norm = sentence.strip()
    pair_pattern = re.compile(r"用户:\s*(.*?)\s*\nJSON:\s*({.*?})(?=\n用户:|$)", re.S)
    matches = pair_pattern.findall(text)
    for user_text, json_candidate in reversed(matches):
        if user_text.strip() != sentence_norm:
            continue
        candidate = json_candidate.strip().strip("`")
        try:
            parsed = json.loads(candidate)
            # print(repr(candidate))
            return parsed
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()

    def parse_first_valid_json(parts):
        for segment in parts:
            candidate = segment.strip().strip("`")
            for offset, ch in enumerate(candidate):
                if ch != "{":
                    continue
                try:
                    obj, end = decoder.raw_decode(candidate[offset:])
                    json_fragment = candidate[offset:offset + end]
                    return obj, json_fragment
                except json.JSONDecodeError:
                    continue
        return None, None

    segments = text.split("JSON:")
    obj, json_fragment = parse_first_valid_json(segments[1:] if len(segments) > 1 else segments)
    if obj is None or json_fragment is None:
        raise ValueError("未能在模型输出中找到合法 JSON")
    # print(repr(json_fragment.strip()))
    return obj

if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    import time

    print("CUDA 可用:", torch.cuda.is_available())
    print("当前设备:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    
    while True:
        user = input("\n请输入指令（q 退出）：")
        if user.lower() == "q":
            break
        try:
            time_start = time.time()
            print(text2json(user))
            time_end = time.time()
            print(f"解析耗时: {time_end - time_start:.2f} 秒")
        except Exception as e:
            print("解析失败：", e)