"""Talks to the per-model vLLM services defined in docker/docker-compose.yml:
starting/stopping containers, and sending a single image+question request."""

import base64
import subprocess
import time
from io import BytesIO
from pathlib import Path

import requests as _req
from openai import OpenAI
from PIL import Image

from common.prompts import DIRECT_PROMPT_TEMPLATE, THINKING_PROMPT_TEMPLATE
from common.text_extract import extract_answer, extract_thinking
from config import COMPOSE_DIR, IMG_QUAL, MAX_EDGE, MODELS, TEMPERATURE


def container_up(model_name: str, timeout: int = 600) -> None:
    service = MODELS[model_name]["service"]
    port = MODELS[model_name]["port"]
    print(f"Starting {service}...")
    subprocess.run(["docker", "compose", "up", "-d", service], cwd=COMPOSE_DIR, check=True)

    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if _req.get(health_url, timeout=3).status_code == 200:
                print(f"{service} is ready.")
                return
        except Exception:
            pass
        print("  waiting...", end="\r")
        time.sleep(5)
    raise TimeoutError(f"{service} did not become ready within {timeout}s")


def container_down(model_name: str) -> None:
    service = MODELS[model_name]["service"]
    print(f"Stopping {service}...")
    subprocess.run(["docker", "compose", "stop", service], cwd=COMPOSE_DIR, check=True)
    print(f"{service} stopped.")


def load_image_bytes(path: Path, max_edge: int = MAX_EDGE) -> bytes:
    with Image.open(path) as img:
        img = img.convert("RGB")
        if max(img.size) > max_edge:
            img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=IMG_QUAL)
        return buf.getvalue()


def query_vlm(img_bytes: bytes, question: str, model_name: str, use_thinking: bool) -> tuple[str, str]:
    """Query one model with one image + question. Returns (answer, thinking).
    """
    b64 = base64.standard_b64encode(img_bytes).decode()

    prompt = (THINKING_PROMPT_TEMPLATE if use_thinking else DIRECT_PROMPT_TEMPLATE).format(question=question)

    user_content = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": prompt},
    ]

    cfg = MODELS[model_name]
    client = OpenAI(base_url=f"http://127.0.0.1:{cfg['port']}/v1", api_key="vllm-placeholder")

    try:
        resp = client.chat.completions.create(
            model=model_name, temperature=TEMPERATURE, max_tokens=1024,
            messages=[{"role": "user", "content": user_content}],
            extra_body={"chat_template_kwargs": {"enable_thinking": use_thinking}},
        )
    except Exception as e:
        print(f"  !! request failed, treating as empty answer: {e!r}")
        return "", ""

    choice = resp.choices[0]
    raw = (choice.message.content or "").strip()
    thinking = extract_thinking(raw) if use_thinking else ""

    cut_off = choice.finish_reason == "length" or (use_thinking and "</think>" not in raw)
    answer = "" if cut_off else extract_answer(raw)

    return answer, thinking
