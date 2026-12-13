import time
from typing import cast

import torch
import transformers as tr
from pathlib import Path
from transformers import PreTrainedTokenizerBase
extract_prompt = Path("system_prompt").read_text(encoding="utf-8")
user_question = Path("user_prompt").read_text(encoding="utf-8")

# 优先使用你微调/合并后的模型；如果没有，再改成基础模型。
base_model = "./qwen-merged-model" # "./qwen-merged-model"  # 也可以改成 "Qwen/Qwen2.5-0.5B-Instruct"
model = tr.AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)
tokenizer = cast(
    PreTrainedTokenizerBase,
    cast(object, tr.AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)),
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model.eval()
print("model loaded")

while(1):
    # 推理测试
    print("input q:")
    question=input()  #"i2Active是什么软件？" #"同步节点的数据端口如何修改？"

    messages = [
        {"role": "system", "content": extract_prompt},
        {"role": "user", "content": user_question},
    ]

    # messages = [
    #     {"role": "system", "content": "你是hermes，一个智能助手，你清晰明了地回答用户提出的问题。"},
    #     {"role": "user", "content": question},
    # ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    print(prompt)

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[-1]

    start = time.time()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=65535,
            do_sample=True,
            temperature=0.3,
            top_p=0.95,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    end = time.time()

    usetime = end - start
    print('100tk use time: ', usetime, 's')
    print('avg: ', 100/usetime, 's')

    response = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
    print(response)



# inputs = tokenizer("你是一个AI助手，使用问题-答案对回答用户提出的问题，回答以\"<end>\"结束,下面是用户的问题：问题：" + question + " 答案：", return_tensors="pt")