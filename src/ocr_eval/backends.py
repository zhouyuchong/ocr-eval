from __future__ import annotations

from pathlib import Path
import base64


class MockBackend:
    def transcribe(self, image_path: Path, page_number: int) -> str:
        return f"<!-- mock backend; page {page_number}; source={image_path.name} -->\n"


class LocalOlmOCRBackend:
    def __init__(self, model_name: str, force_local: bool = False):
        from .hardware import collect_hardware

        report = collect_hardware()
        if not force_local and not report.local_model_load_allowed:
            raise RuntimeError(f"Local model loading blocked by hardware preflight: {report.reason}. Use --force-local to override.")
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, device_map="auto").eval()
        self.device = next(self.model.parameters()).device

    def transcribe(self, image_path: Path, page_number: int) -> str:
        from PIL import Image
        from olmocr.prompts import build_no_anchoring_v4_yaml_prompt
        import base64

        image = Image.open(image_path).convert("RGB")
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        messages = [{"role": "user", "content": [
            {"type": "text", "text": build_no_anchoring_v4_yaml_prompt()},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        output = self.model.generate(**inputs, temperature=0.1, max_new_tokens=4096, do_sample=True)
        prompt_length = inputs["input_ids"].shape[1]
        return self.processor.tokenizer.batch_decode(output[:, prompt_length:], skip_special_tokens=True)[0]


class OpenAICompatibleBackend:
    def __init__(self, model_name: str, base_url: str, api_key: str = "EMPTY"):
        from openai import OpenAI

        self.model_name = model_name
        normalized_url = base_url.rstrip("/")
        if not normalized_url.endswith("/v1"):
            normalized_url += "/v1"
        self.client = OpenAI(base_url=normalized_url, api_key=api_key)

    def transcribe(self, image_path: Path, page_number: int) -> str:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        response = self.client.chat.completions.create(
            model=self.model_name,
            temperature=0.1,
            max_tokens=4096,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": self._prompt()},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            ]}],
        )
        return response.choices[0].message.content or ""

    @staticmethod
    def _prompt() -> str:
        from olmocr.prompts import build_no_anchoring_v4_yaml_prompt

        return build_no_anchoring_v4_yaml_prompt()
