"""Minimal single-request local Transformers server; never fetch input URLs."""
import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def serve(path, name, port):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda:0").eval()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, value):
            raw = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw))); self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply(200, {"data": [{"id": name}]}) if self.path == "/v1/models" else self.reply(404, {})

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if self.path != "/v1/chat/completions" or not 0 < size <= 32 * 1024 * 1024:
                    raise ValueError("request_scope_invalid")
                body = json.loads(self.rfile.read(size))
                if body["model"] != name:
                    raise ValueError("model_mismatch")
                messages, count = [], 0
                for msg in body["messages"]:
                    content = msg["content"]
                    if isinstance(content, list):
                        items = []
                        for part in content:
                            if part["type"] == "text":
                                items.append(part)
                            elif part["type"] == "image_url":
                                url = part["image_url"]["url"]
                                if not url.startswith("data:image/jpeg;base64,"):
                                    raise ValueError("remote_image_forbidden")
                                im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))).convert("RGB")
                                items.append({"type": "image", "image": im}); count += 1
                            else:
                                raise ValueError("unsupported_content")
                        content = items
                    messages.append({"role": msg["role"], "content": content})
                if count > 24:
                    raise ValueError("too_many_frames")
                start = time.monotonic()
                inputs = processor.apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False).to(model.device)
                if inputs["input_ids"].shape[1] > 15000:
                    raise ValueError("input_context_limit")
                with torch.inference_mode():
                    result = model.generate(**inputs, max_new_tokens=min(int(body.get("max_tokens", 1200)), 1600), do_sample=False)
                generated = result[0][inputs["input_ids"].shape[1]:]
                text = processor.decode(generated, skip_special_tokens=True)
                self.reply(200, {"model": name, "choices": [{"message": {"role": "assistant", "content": text},
                    "finish_reason": "length" if len(generated) == min(int(body.get("max_tokens", 1200)), 1600) else "stop"}],
                    "usage": {"prompt_tokens": inputs["input_ids"].shape[1], "completion_tokens": len(generated)},
                    "seconds": time.monotonic()-start, "backend": "transformers_local", "images": count})
            except Exception as error:
                # Local error logs contain no auth headers, input media or private prompts.
                print(type(error).__name__, str(error)[:500], flush=True)
                self.reply(500, {"error": type(error).__name__})
                torch.cuda.empty_cache()
    print("Qwen local worker ready", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--path", required=True)
    p.add_argument("--name", default="Qwen/Qwen3.5-9B"); p.add_argument("--port", type=int, default=18114)
    args = p.parse_args(); serve(args.path, args.name, args.port)
