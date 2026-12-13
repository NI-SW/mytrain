import json
from typing import Any

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    default_data_collator,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from datasets import Dataset


def load_sharegpt_jsonl(path):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            messages = item.get("messages", [])
            if not isinstance(messages, list) or not messages:
                continue
            if not any(m.get("role") == "assistant" for m in messages if isinstance(m, dict)):
                continue
            samples.append({"messages": messages})
    return samples


def encode_text(tokenizer: Any, text: str):
    return tokenizer(text, add_special_tokens=False).input_ids


def main():
    # 配置8-bit量化
    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct",  # 替换为你的模型ID，如 "Qwen/Qwen2.5-7B-Instruct"
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model = prepare_model_for_kbit_training(model)
    tokenizer: Any = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct",
        trust_remote_code=True,
    )

    # 确保设置了pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 读取 ShareGPT 格式 JSONL 数据并转为训练样本
    # 我们把每个 assistant 回复作为一次监督信号 (prompt -> assistant_reply)
    raw = load_sharegpt_jsonl("./dataset-shareGPT-3-noana.jsonl")

    pairs = []
    for item in raw:
        messages = item.get("messages", [])
        # 为每个 assistant 消息构造一条训练样本，prompt = 之前的所有消息，response = 本条 assistant
        for i, m in enumerate(messages):
            if not isinstance(m, dict):
                continue
            if m.get("role") != "assistant":
                continue
            prompt_messages = messages[:i]
            response = m.get("content", "")
            # 使用 tokenizer.apply_chat_template 构造 prompt（含生成提示），保证模板与推理一致
            try:
                prompt_text = tokenizer.apply_chat_template(
                    prompt_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                # 如果 tokenizer 没有 apply_chat_template 接口，退回到简单拼接
                prompt_parts = []
                for pm in prompt_messages:
                    role = pm.get("role", "")
                    content = pm.get("content", "")
                    prompt_parts.append(f"{role}: {content}")
                prompt_text = "\n".join(prompt_parts) + "\nassistant: "

            pairs.append({"prompt": prompt_text, "response": response})

    # 把 pairs 转为 Dataset
    dataset = Dataset.from_list(pairs)

    max_length = 4096

    def tokenize_pair(batch):
        input_ids_list = []
        attention_mask_list = []
        labels_list = []
        for prompt, response in zip(batch["prompt"], batch["response"]):
            # 不使用 add_special_tokens 以便精确控制 padding/labels
            prompt_ids = encode_text(tokenizer, prompt)
            response_ids = encode_text(tokenizer, response)

            # 构造 input = prompt + response + eos
            eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
            input_ids = prompt_ids + response_ids + eos

            # labels: -100 对应 prompt 部分，response 部分为真实 token id，eos 也要预测
            labels = [-100] * len(prompt_ids) + response_ids + (eos if eos else [])

            # 如果超长，从左侧截断，尽量保留 response 结尾
            if len(input_ids) > max_length:
                overflow = len(input_ids) - max_length
                input_ids = input_ids[overflow:]
                labels = labels[overflow:]

            attention_mask = [1] * len(input_ids)

            # padding 到 max_length
            pad_len = max_length - len(input_ids)
            if pad_len > 0:
                input_ids = input_ids + [tokenizer.pad_token_id] * pad_len
                attention_mask = attention_mask + [0] * pad_len
                labels = labels + [-100] * pad_len

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)
            labels_list.append(labels)

        return {"input_ids": input_ids_list, "attention_mask": attention_mask_list, "labels": labels_list}

    tokenized_dataset = dataset.map(tokenize_pair, batched=True, remove_columns=dataset.column_names)

    # 3. 配置LoRA
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=2,               # 低秩矩阵的维度，典型值为4, 8, 16
        lora_alpha=16,     # LoRA的缩放参数
        lora_dropout=0.1,  # Dropout比例，防止过拟合
        target_modules=["q_proj", "v_proj"]  # 作用于模型的哪些模块
    )
    model = get_peft_model(model, peft_config)

    # 4. 配置训练参数
    training_args = TrainingArguments(

        output_dir="./qwen-finetuned",  # 保存目录
        per_device_train_batch_size=1, # 根据你的GPU显存调整
        gradient_accumulation_steps=1,   # 梯度累积，相当于以更大的批次进行训练
        num_train_epochs=3,              # 训练轮数
        learning_rate=5e-5,              # 学习率，LoRA通常比全参数微调高一些
        fp16=False,                      # 如果GPU支持，设置为True可加速
        bf16=True,                       # 如果GPU支持BF16，优先使用
        use_cpu=False, 
        dataloader_num_workers=1,
        optim="adamw_torch",
        logging_steps=5,                # 打印日志的频率
        save_steps=100,                  # 保存检查点的频率
        report_to="none",                # 不上报结果到外部服务
    )
    data_collator = default_data_collator
    # 5. 创建Trainer并开始训练
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )



    trainer.train()

    # 6. 保存最终模型
    model.save_pretrained("./qwen-finetuned-final")
    tokenizer.save_pretrained("./qwen-finetuned-final")



if __name__ == "__main__":
    main()