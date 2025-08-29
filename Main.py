#pip install evaluate

import pandas as pd
import numpy as np
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
from transformers import DataCollatorWithPadding, EarlyStoppingCallback
import evaluate

# Caminhos dos datasets
train_path = "/content/train.jsonl"
test_path = "/content/test.csv"
submission_path = "/content/sample_submission.csv"

# Carregar datasets
train_df = pd.read_json(train_path, lines=True)
test_df = pd.read_csv(test_path)

# Configuração
model_name = "neuralmind/bert-base-portuguese-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Tokenização
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=256)

# Cross-validation (5 folds)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_preds = np.zeros(len(train_df))
test_preds = np.zeros((len(test_df), 5, 2))  # salvar probabilidades

for fold, (train_idx, val_idx) in enumerate(skf.split(train_df["text"], train_df["label"])):
    print(f"==== Fold {fold+1} ====")

    train_split = Dataset.from_pandas(train_df.iloc[train_idx])
    val_split = Dataset.from_pandas(train_df.iloc[val_idx])

    train_split = train_split.map(tokenize, batched=True)
    val_split = val_split.map(tokenize, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, hidden_dropout_prob=0.3,
    attention_probs_dropout_prob=0.3)

    training_args = TrainingArguments(
        output_dir=f"./results_fold_{fold}",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_dir=f"./logs_fold_{fold}",
        logging_steps=50,
        save_total_limit=1,
        report_to="none",
        label_smoothing_factor=0.1
    )

    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        acc = accuracy.compute(predictions=predictions, references=labels)
        f1_score = f1.compute(predictions=predictions, references=labels, average="weighted")
        return {"accuracy": acc["accuracy"], "f1": f1_score["f1"]}


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_split,
        eval_dataset=val_split,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    trainer.train()

    # Predições no conjunto de validação

    val_preds = trainer.predict(val_split).predictions
    oof_preds[val_idx] = np.argmax(val_preds, axis=1)

    # Predições no conjunto de teste (com probabilidades)


    test_dataset = Dataset.from_pandas(test_df)
    test_dataset = test_dataset.map(tokenize, batched=True)
    fold_test_preds = trainer.predict(test_dataset).predictions
    fold_test_probs = torch.nn.functional.softmax(torch.tensor(fold_test_preds), dim=-1).numpy()
    test_preds[:, fold, :] = fold_test_probs

# Faz média das probabilidades no teste



final_test_preds = np.argmax(test_preds.mean(axis=1), axis=1)

# Criar submission



submission = pd.read_csv(submission_path)
submission["label"] = final_test_preds
submission.to_csv("submission.csv", index=False)

print("✅ Submission pronta: submission.csv")
