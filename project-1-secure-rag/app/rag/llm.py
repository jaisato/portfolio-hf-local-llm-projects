from __future__ import annotations

from functools import cached_property



class LocalLLM:
    def __init__(
        self,
        model_name: str,
        *,
        max_new_tokens: int = 384,
        enable_4bit: bool = True,
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.enable_4bit = enable_4bit
        self.local_files_only = local_files_only

    @cached_property
    def tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.model_name, local_files_only=self.local_files_only)

    @cached_property
    def model(self):
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        kwargs = {
            "device_map": "auto",
            "torch_dtype": "auto",
            "local_files_only": self.local_files_only,
        }
        if self.enable_4bit and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        return AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

    def generate(self, messages: list[dict[str, str]]) -> str:
        import torch

        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=0.2,
                top_p=0.9,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
