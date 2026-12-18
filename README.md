# LLM fine-tuning lab

Fine-tuning transformer models end to end with PyTorch and Hugging Face, on free GPUs (Google Colab and Kaggle).

Projects in this repo:
1. DistilBERT for sentiment classification (SST-2), trained with a custom PyTorch training loop (no Trainer)
2. Qwen2.5-0.5B instruction tuning with LoRA (Hugging Face PEFT)
3. Multi-GPU training on 2x T4 with FSDP / DeepSpeed, compared against single-GPU training

Each folder will have its own code, results and steps to run.