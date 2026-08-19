from unsloth import FastLanguageModel
from datasets import *
from trl import SFTConfig, SFTTrainer
import torch
max_seq_length = 4096
dtype = None
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-7B",
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",

    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
)

qa_prompt = "{}\n\nОтвет: {}"

EOS_TOKEN = tokenizer.eos_token
def formatting_prompts_func(examples):
    inputs       = examples["input"]
    outputs      = examples["output"]
    texts = []
    for input, output in zip(inputs, outputs):

        text = qa_prompt.format(input, output) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }

dataset = load_dataset("json", data_files="222_ds_new.json")
dataset = dataset.shuffle(seed=42)
train_split = dataset['train'].train_test_split(test_size=0.2, seed=42)
dataset = DatasetDict({
    'train': train_split['train'],
    'valid': train_split['test']
})
original_eval_data = dataset["valid"]
dataset["train"] = dataset["train"].map(formatting_prompts_func, batched = True)
dataset["valid"] = dataset["valid"].map(formatting_prompts_func, batched = True)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["valid"],
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    packing=False,
    args=SFTConfig(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,

        warmup_steps=10,
        num_train_epochs=2,
        learning_rate=2e-4,

        logging_steps=10,
        eval_strategy="steps",
        eval_steps=10,
        save_strategy="steps",
        save_steps=10,
        save_total_limit=2,

        weight_decay=0.001,
        lr_scheduler_type="linear",
        seed=3407,

        output_dir="outputs",
        report_to="none",
        optim="adamw_8bit",

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False
    )
)

print("Начинаем обучение...")
trainer.train()