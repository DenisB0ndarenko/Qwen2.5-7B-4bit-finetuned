import numpy as np
from rouge import Rouge
from bert_score import score
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import evaluate
import torch
from datasets import *

def final_evaluation(model, tokenizer, eval_data):
    model.eval()
    rouge = Rouge()

    all_predictions = []
    all_references = []

    for example in eval_data:
        prompt = f"{example['input']}\n\nОтвет:"

        inputs = tokenizer(prompt, return_tensors="pt",
                          truncation=True, max_length=4096).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=500,
                do_sample=False,
                early_stopping=True
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "Ответ:" in generated:
            pred = generated.split("Ответ:")[-1].strip()
        else:
            pred = generated.replace(prompt, "").strip()

        all_predictions.append(pred)
        all_references.append(example['output'])

    scores = rouge.get_scores(all_predictions, all_references, avg=True)

    print(f"\nРезультаты на {len(eval_data)} примерах:")
    print(f"\nROUGE-1 F1:  {scores['rouge-1']['f']*100:.2f}%")
    print(f"ROUGE-2 F1:  {scores['rouge-2']['f']*100:.2f}%")
    print(f"ROUGE-L F1:  {scores['rouge-l']['f']*100:.2f}%")

    bleu_metric = evaluate.load("bleu")
    meteor_metric = evaluate.load("meteor")

    bleu_score = bleu_metric.compute(
        predictions=all_predictions,
        references=[[ref] for ref in all_references]
    )

    meteor_score = meteor_metric.compute(
        predictions=all_predictions,
        references=all_references
    )

    print(f"\nBLEU score: {bleu_score['bleu']*100:.2f}%")
    print(f"\nMETEOR score: {meteor_score['meteor']*100:.2f}%")

    P, R, F1 = score(
        cands=all_predictions,
        refs=all_references,
        model_type="xlm-roberta-large",
        lang="en",
        verbose=True,
        idf=False,
        rescale_with_baseline=True,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    bertscore_scores = {
        "avg_p": float(np.mean(P.numpy())),
        "avg_r": float(np.mean(R.numpy())),
        "avg_f1": float(np.mean(F1.numpy()))
    }

    print(f"\nBERTScore precision: {bertscore_scores['avg_p']*100:.2f}%")
    print(f"BERTScore recall: {bertscore_scores['avg_r']*100:.2f}%")
    print(f"BERTScore f1: {bertscore_scores['avg_f1']*100:.2f}%")

    print(f"\nПримеры предсказаний:")
    for i in range(3):
        print(f"\n{i+1}. Input: {eval_data[i]['input'][:80]}...")
        print(f"   Prediction: {all_predictions[i]}")
        print(f"   Reference:  {all_references[i]}")

    return {
        "rouge": scores,
        "bleu": bleu_score,
        "meteor": meteor_score,
        "bertscore": bertscore_scores
    }

# Сразу после обучения
# final_scores = final_evaluation(trainer.model, tokenizer, original_eval_data)

# После загрузки
from unsloth import FastLanguageModel

base_model_name = "unsloth/Qwen2.5-7B"
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype = torch.float16,
    device_map='cpu'
)
tokenizer = AutoTokenizer.from_pretrained(base_model_name)

model = PeftModel.from_pretrained(
    base_model,
    "DenBond2002/lora_qwen2.5-7B_model"
)

model = model.merge_and_unload()

FastLanguageModel.for_inference(model)

dataset = load_dataset("json", data_files="222_ds_new.json")
dataset = dataset.shuffle(seed=42)
train_split = dataset['train'].train_test_split(test_size=0.2, seed=42)
dataset = DatasetDict({
    'train': train_split['train'],
    'valid': train_split['test']
})
original_eval_data = dataset["valid"]

final_scores = final_evaluation(model, tokenizer, original_eval_data)
print("final_scores: ", final_scores)