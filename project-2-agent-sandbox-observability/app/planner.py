from __future__ import annotations

import json
import re
from functools import cached_property


from app.models import Plan
from app.skill_registry import Skill


class RulePlanner:
    def plan(self, task: str, skills: list[Skill], explicit_inputs: dict[str, str] | None = None) -> Plan:
        lowered = task.lower()
        explicit_inputs = explicit_inputs or {}
        if "sentimiento" in lowered or "sentiment" in lowered or "encanta" in lowered:
            text = explicit_inputs.get("text") or _extract_after_colon(task)
            return Plan(skill_name="sentiment_es", inputs={"text": text}, rationale="Detectada tarea de sentimiento")
        if "cuenta" in lowered or "palabras" in lowered or "word" in lowered:
            text = explicit_inputs.get("text") or _extract_after_colon(task)
            return Plan(skill_name="word_count", inputs={"text": text}, rationale="Detectada tarea de conteo")
        return Plan(skill_name="safe_echo", inputs={"text": explicit_inputs.get("text", task)}, rationale="Fallback seguro")


def _extract_after_colon(text: str) -> str:
    return text.split(":", 1)[1].strip() if ":" in text else text


class HFPlanner:
    def __init__(self, model_name: str, *, local_files_only: bool, enable_4bit: bool) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self.enable_4bit = enable_4bit
        self.fallback = RulePlanner()

    @cached_property
    def tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.model_name, local_files_only=self.local_files_only)

    @cached_property
    def model(self):
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        kwargs = {"device_map": "auto", "torch_dtype": "auto", "local_files_only": self.local_files_only}
        if self.enable_4bit and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        return AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

    def plan(self, task: str, skills: list[Skill], explicit_inputs: dict[str, str] | None = None) -> Plan:
        import torch

        skill_desc = "\n".join(f"- {s.name}: {s.description}" for s in skills)
        prompt = f"""Elige una skill para la tarea. Devuelve solo JSON con skill_name, inputs y rationale.
Skills disponibles:\n{skill_desc}\n\nTarea: {task}\n"""
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=180, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        decoded = self.tokenizer.decode(output[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        match = re.search(r"\{.*\}", decoded, re.S)
        if not match:
            return self.fallback.plan(task, skills, explicit_inputs)
        try:
            data = json.loads(match.group(0))
            return Plan(**data)
        except Exception:
            return self.fallback.plan(task, skills, explicit_inputs)
