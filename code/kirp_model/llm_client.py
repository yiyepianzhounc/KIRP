

import json
import os
import urllib.request
from typing import Dict, List, Optional


class OpenAICompatClient:
    

    def __init__(self, model: str = "gpt-4o",
                 temperature: float = 0.7,
                 max_tokens: int = 1024,
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL")
                         or "https://api.openai.com/v1")
        if not self.api_key:
            raise ValueError(
                "LLM_API_KEY environment variable is required; "
                "no credentials are stored in the repository")

    def __call__(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.api_key,
            })
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]
