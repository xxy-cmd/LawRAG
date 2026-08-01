import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig,get_peft_model,TaskType
from trl import SFTTrainer
from datasets import load_dataset

MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
OUTPUT_PATH="./law_finetuned"

print("==============开始训练===================")


#加载模型
tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME,trust_remote_code=True)
tokenizer.pad_token=tokenizer.eos_token

model=AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    device_map="auto",
    trust_remote_code=True
    
)

#LoRA配置

lora_config=LoraConfig(
    r=16,
    lora_alpha=32,
    target_models=["q_proj","v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM

)
model=get_peft_model(model,lora_config)
model.print_trainable_parameters()


#加载数据
dataset=load_dataset("json",data_files="law_train,json",split="train")


def format_sample(example):
    text=f"<|im_start|>user\n{example['instruction']}<|im_end|\n<im_start|assistant\n{example['output']}<im_end|>"
    return {"text":text}
dataset=dataset.map(format_sample)

#训练
training_args=TrainingArguments(
    output_dir=OUTPUT_PATH,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
    warmup_ratio=0.1,
)
trainer=SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer,model=model),
    max_seq_length=512,
)
trainer.train()
trainer.save_model()
print("训练完成！！")