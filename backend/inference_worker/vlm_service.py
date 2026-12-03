"""Local VLM service for production CapRL Q6 captions and verification.

Heavy dependencies are imported inside ``load`` so the API and Fast profile
can start even when the optional lab environment or a gated checkpoint is not
installed yet.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import time
import base64
import mimetypes
from typing import Any, Dict, List

from app.core.config import settings
from app.inference.contracts import AnswerRequest, AnswerResponse, CaptionRequest, CaptionResponse, VerifyRequest, VerifyResponse
from app.inference.vlm_registry import VLMVariant, get_variant


class VLMBackendError(RuntimeError):
    pass


class VariantVLMService:
    def __init__(self, backend: str = "caprl_qwen3vl_4b_q6") -> None:
        self.variant: VLMVariant = get_variant(backend)
        self.model: Any = None
        self.processor: Any = None
        self.adapter: Any = None
        self.server_process: Any = None
        self.server_port: int = 0
        self._server_log_handle: Any = None
        self._server_log_path: str = ""
        self.loaded = False

    @property
    def backend(self) -> str:
        return self.variant.backend

    def metadata(self) -> Dict[str, str]:
        return {
            "vlm_backend": self.variant.backend,
            "model_id": self.variant.model_id,
            "model_revision": self.variant.revision,
            "quantization": self.variant.quantization,
            "input_mode": self.variant.input_mode,
            "artifact_version": settings.VLM_ARTIFACT_VERSION,
        }

    def load(self) -> None:
        if self.loaded:
            return
        if self.variant.runtime == "llama_cpp":
            self._load_llama_server()
            self.loaded = True
            return

        try:
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        except Exception as exc:  # pragma: no cover - exercised on optional lab envs
            raise VLMBackendError(f"transformers VLM dependencies unavailable: {exc}") from exc

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        token = settings.HF_TOKEN
        kwargs = {
            "revision": self.variant.revision,
            "torch_dtype": torch.bfloat16,
            "quantization_config": quant,
            "device_map": "auto",
            "token": token,
        }
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(self.variant.model_id, **kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(
            self.variant.model_id,
            revision=self.variant.revision,
            token=token,
        )
        if self.variant.adapter_id:
            try:
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(
                    self.model,
                    self.variant.adapter_id,
                    revision=self.variant.adapter_revision,
                    token=token,
                ).eval()
                self.adapter = self.variant.adapter_id
            except Exception as exc:
                self.unload()
                raise VLMBackendError(f"VISE adapter could not be loaded: {exc}") from exc
        self.loaded = True

    def _resolve_gguf_path(self, filename: str) -> str:
        """Resolve a GGUF/mmproj file from VLM_GGUF_DIR, local models/, or HuggingFace cache."""
        if not filename:
            raise VLMBackendError(f"Empty GGUF filename configured for {self.variant.backend}")
        candidates = []
        if settings.VLM_GGUF_DIR:
            candidates.append(os.path.join(settings.VLM_GGUF_DIR, filename))
        candidates.extend([
            str(settings.BASE_DIR.parent / "models" / self.variant.backend / filename),
            str(settings.BASE_DIR / "models" / self.variant.backend / filename),
        ])
        for candidate in candidates:
            if candidate and os.path.exists(candidate):
                return candidate
        try:
            from huggingface_hub import hf_hub_download
            token = settings.HF_TOKEN or None
            try:
                return hf_hub_download(
                    repo_id=self.variant.model_id,
                    filename=filename,
                    revision=self.variant.revision or None,
                    local_files_only=True,
                    token=token,
                )
            except Exception:
                return hf_hub_download(
                    repo_id=self.variant.model_id,
                    filename=filename,
                    revision=self.variant.revision or None,
                    local_files_only=False,
                    token=token,
                )
        except Exception as exc:
            raise VLMBackendError(
                f"GGUF/mmproj file '{filename}' could not be located for {self.variant.backend}: {exc}"
            ) from exc

    def _tail_server_log(self, max_chars: int = 800) -> str:
        if not self._server_log_path or not os.path.exists(self._server_log_path):
            return ""
        try:
            with open(self._server_log_path, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read()
            return content[-max_chars:].strip()
        except Exception:
            return ""

    def _load_llama_server(self) -> None:
        executable = settings.LLAMA_CPP_PATH
        if not executable or not os.path.exists(executable):
            # Support llama-server.exe sitting beside configured llama.exe if present
            if executable and os.path.basename(executable).lower() in {"llama.exe", "llama"}:
                alt = os.path.join(os.path.dirname(executable), "llama-server.exe")
                if os.path.exists(alt):
                    executable = alt
        if not executable or not os.path.exists(executable):
            raise VLMBackendError(
                f"llama.cpp executable not found at LLAMA_CPP_PATH='{settings.LLAMA_CPP_PATH}'"
            )
        model_path = self._resolve_gguf_path(self.variant.model_file)
        mmproj_path = self._resolve_gguf_path(self.variant.mmproj_file)
        port = int(getattr(self.variant, "server_port", 18100))
        self.server_port = port
        ctx_size = int(getattr(settings, "VLM_LLAMA_CTX_SIZE", getattr(self.variant, "ctx_size", 6144)))
        # llama.cpp 0.4.x ships a single ``llama.exe`` dispatcher whose HTTP
        # server is the ``serve`` subcommand.  Older builds expose a separate
        # ``llama-server.exe`` binary.  Support both forms so a local Windows
        # release can be configured directly without a wrapper script.
        executable_name = os.path.basename(executable).lower()
        command = [executable]
        if executable_name in {"llama.exe", "llama"}:
            command.append("serve")
        command.extend([
            "--model", model_path,
            "--mmproj", mmproj_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--n-gpu-layers", "99",
            "--ctx-size", str(ctx_size),
            "--parallel", "1",
        ])
        log_dir = settings.DATA_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._server_log_path = str(log_dir / f"llama_{self.variant.backend}.log")
        self._server_log_handle = open(self._server_log_path, "w", encoding="utf-8", errors="replace")
        self.server_process = subprocess.Popen(
            command,
            cwd=os.path.dirname(executable) or None,
            stdout=self._server_log_handle,
            stderr=self._server_log_handle,
        )
        # GGUF weights are memory-mapped and uploaded to the 5070 before the
        # health endpoint changes from 503 to 200.  Thirty seconds is too short
        # on a cold Windows start, especially for large GGUF files.
        deadline = time.perf_counter() + float(settings.Q6_STARTUP_TIMEOUT_SEC)
        last_error = ""
        try:
            import httpx
            while time.perf_counter() < deadline:
                if self.server_process.poll() is not None:
                    tail = self._tail_server_log()
                    raise VLMBackendError(
                        f"llama.cpp server exited during startup (rc={self.server_process.returncode}): {tail}"
                    )
                try:
                    response = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
                    if response.status_code == 200:
                        return
                    last_error = f"HTTP {response.status_code}"
                except Exception as exc:
                    last_error = str(exc)
                time.sleep(0.25)
        except VLMBackendError:
            self.unload()
            raise
        except Exception as exc:
            tail = self._tail_server_log()
            self.unload()
            raise VLMBackendError(f"llama.cpp server did not become ready: {last_error or exc} | {tail}") from exc
        tail = self._tail_server_log()
        self.unload()
        raise VLMBackendError(f"llama.cpp server did not become ready: {last_error or 'timeout'} | {tail}")

    def unload(self) -> None:
        process = self.server_process
        self.server_process = None
        if process is not None:
            try:
                process.terminate()
                process.wait(timeout=5)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
        if self._server_log_handle is not None:
            try:
                self._server_log_handle.close()
            except Exception:
                pass
            self._server_log_handle = None
        self.model = None
        self.processor = None
        self.adapter = None
        self.loaded = False
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        decoder = json.JSONDecoder()
        source = (text or "").strip()
        candidates = [source]
        candidates.extend(match.group(1).strip() for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", source, flags=re.IGNORECASE))
        for candidate in list(candidates):
            trimmed = candidate.strip().rstrip(",")
            open_braces = trimmed.count("{") - trimmed.count("}")
            open_brackets = trimmed.count("[") - trimmed.count("]")
            if open_braces > 0 or open_brackets > 0:
                candidates.append(trimmed + ("]" * max(0, open_brackets)) + ("}" * max(0, open_braces)))
        for candidate in candidates:
            for match in re.finditer(r"\{", candidate):
                try:
                    value, _ = decoder.raw_decode(candidate[match.start():])
                    if isinstance(value, dict):
                        return value
                except json.JSONDecodeError:
                    continue
        return {}

    @staticmethod
    def _extract_partial_caption(text: str) -> Dict[str, Any]:
        """Recover useful fields when a model stops inside a JSON object.

        Small local VLMs occasionally emit a fenced or token-truncated object.
        We keep this conservative: only explicitly named schema fields are
        recovered, and the result is marked invalid by the caller.
        """
        source = re.sub(r"```(?:json)?|```", "", text or "", flags=re.IGNORECASE)
        data: Dict[str, Any] = {}
        summary = re.search(r'"summary"\s*:\s*"((?:\\.|[^"\\])*)', source, flags=re.IGNORECASE | re.DOTALL)
        if summary:
            try:
                data["summary"] = json.loads('"' + summary.group(1) + '"')
            except json.JSONDecodeError:
                data["summary"] = summary.group(1).strip()
        for key in ("objects", "attributes", "actions", "relations", "temporal_events", "uncertainty", "action_tags"):
            match = re.search(rf'"{key}"\s*:\s*\[([\s\S]*?)(?:\]|$)', source, flags=re.IGNORECASE)
            if not match:
                continue
            values: List[str] = []
            for item in re.finditer(r'"((?:\\.|[^"\\])*)"', match.group(1)):
                try:
                    values.append(str(json.loads('"' + item.group(1) + '"')))
                except json.JSONDecodeError:
                    values.append(item.group(1).strip())
            if values:
                data[key] = values
        conf_match = re.search(r'"confirmed_anomaly"\s*:\s*(true|false)', source, flags=re.IGNORECASE)
        if conf_match:
            data["confirmed_anomaly"] = conf_match.group(1).lower() == "true"
        reason_match = re.search(r'"confirmation_reason"\s*:\s*"((?:\\.|[^"\\])*)', source, flags=re.IGNORECASE | re.DOTALL)
        if reason_match:
            try:
                data["confirmation_reason"] = json.loads('"' + reason_match.group(1) + '"')
            except json.JSONDecodeError:
                data["confirmation_reason"] = reason_match.group(1).strip()
        return data

    @staticmethod
    def _extract_partial_verify(text: str) -> Dict[str, Any]:
        patterns = {
            "event_present": r'"event_present"\s*:\s*(true|false)',
            "start_frame_index": r'"start_frame_index"\s*:\s*(-?\d+)',
            "end_frame_index": r'"end_frame_index"\s*:\s*(-?\d+)',
            "confidence": r'"confidence"\s*:\s*(-?(?:\d+(?:\.\d*)?|\.\d+))',
        }
        data: Dict[str, Any] = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text or "", flags=re.IGNORECASE)
            if not match:
                return {}
            raw = match.group(1)
            data[key] = raw.lower() == "true" if key == "event_present" else float(raw) if key == "confidence" else int(raw)
        reason = re.search(r'"reason"\s*:\s*"([^"}]*)', text or "", flags=re.IGNORECASE)
        data["reason"] = reason.group(1).strip() if reason else ""
        return data

    @staticmethod
    def _encode_frame_b64(path: str, max_side: int = 672) -> tuple[str, str]:
        """Resize image to <= max_side px JPEG for llama.cpp to bound vision token usage."""
        try:
            from PIL import Image

            with Image.open(path) as img:
                rgb = img.convert("RGB")
                longest = max(rgb.width, rgb.height)
                if longest > max_side:
                    scale = max_side / float(longest)
                    new_w = max(64, int(round(rgb.width * scale)))
                    new_h = max(64, int(round(rgb.height * scale)))
                    rgb = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=85)
                return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            mime = mimetypes.guess_type(path)[0] or "image/jpeg"
            with open(path, "rb") as image_file:
                return mime, base64.b64encode(image_file.read()).decode("ascii")

    def _generate_frames(self, paths: List[str], prompt: str, max_new_tokens: int, frame_labels: Optional[List[str]] = None) -> str:
        if self.variant.runtime == "llama_cpp":
            if not self.server_process or self.server_process.poll() is not None:
                raise VLMBackendError("llama.cpp server is not running")
            try:
                import httpx
                content: List[Dict[str, Any]] = []
                request_timeout = float(getattr(settings, "LLAMA_SERVER_REQUEST_TIMEOUT_SEC", 120.0) or 120.0)
                for index, path in enumerate(paths):
                    if not path or not os.path.exists(path):
                        continue
                    mime, encoded = self._encode_frame_b64(path, max_side=672)
                    if frame_labels is not None and index < len(frame_labels):
                        content.append({"type": "text", "text": frame_labels[index]})
                    content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
                content.append({"type": "text", "text": prompt})
                response = None
                for attempt in range(3):
                    try:
                        response = httpx.post(
                            f"http://127.0.0.1:{self.server_port}/v1/chat/completions",
                            json={"messages": [{"role": "user", "content": content}], "max_tokens": max(16, int(max_new_tokens)), "temperature": 0},
                            timeout=request_timeout,
                        )
                        if response.status_code < 500:
                            break
                    except httpx.TimeoutException as exc:
                        raise VLMBackendError(f"llama.cpp completion timed out after {request_timeout}s") from exc
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(1.0)
                if response is None or response.status_code >= 400:
                    raise VLMBackendError(f"llama.cpp completion failed: {response.text if response is not None else 'no response'}")
                data = response.json()
                return str(data["choices"][0]["message"]["content"]).strip()
            except VLMBackendError:
                raise
            except Exception as exc:
                raise VLMBackendError(f"llama.cpp completion failed: {exc}") from exc
        import torch
        from PIL import Image

        images = [Image.open(path).convert("RGB") for path in paths if path and os.path.exists(path)]
        if not images:
            raise VLMBackendError("VLM request contains no readable frame paths")
        content = []
        for index, image in enumerate(images):
            if frame_labels is not None and index < len(frame_labels):
                content.append({"type": "text", "text": frame_labels[index]})
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        try:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            output = self.model.generate(**inputs, max_new_tokens=max(16, int(max_new_tokens)), do_sample=False)
        trimmed = [ids[len(input_ids):] for input_ids, ids in zip(inputs["input_ids"], output)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def _generate(self, request: Any, prompt: str, max_new_tokens: int) -> str:
        if getattr(request, "verification_mode", "legacy") in ("temporal-v1", "behavior-v2", "open-anomaly-v1"):
            import math
            paths, stamps = list(request.frame_paths), list(request.timestamps)
            if (len(paths) != len(stamps) or len(paths) < 2 or
                    not all(math.isfinite(value) for value in stamps) or
                    any(a >= b for a, b in zip(stamps, stamps[1:]))):
                raise VLMBackendError("Temporal verification needs aligned chronological frames")
            labels = [f"Frame index {i} (zero-based), timestamp {stamp:.3f} seconds:"
                      for i, stamp in enumerate(stamps)]
            if getattr(request, "verification_mode", "legacy") == "open-anomaly-v1":
                refs = getattr(request, "reference_frames", [])[:2]
                paths += [r["path"] for r in refs]
                labels += [f"Verified NORMAL reference {i}; separate recording, not part of event chronology:" for i in range(len(refs))]
            return self._generate_frames(paths, prompt, max_new_tokens, frame_labels=labels)
        # The ingestion/search pipeline samples local frames for all variants.
        # E keeps its video_chunk identity in the contract and can additionally
        # receive video_path; frame paths remain the deterministic fallback for
        # Windows builds where qwen-vl-utils cannot decode a container.
        if (settings.VLM_VIDEO_USE_CONTAINER and self.variant.input_mode == "video_chunk"
                and getattr(request, "video_path", "") and os.path.exists(request.video_path)):
            try:
                return self._generate_video(request.video_path, prompt, max_new_tokens, float(getattr(request, "sample_fps", 2.0) or 2.0))
            except Exception:
                # Windows decoders and older qwen-vl-utils versions differ in
                # their video backend. A sampled local-frame request is a
                # deterministic fallback, never a cloud call.
                pass
        paths = list(getattr(request, "frame_paths", []) or [])
        req_labels = list(getattr(request, "frame_labels", []) or [])
        labels = req_labels if req_labels and len(req_labels) == len(paths) else None
        return self._generate_frames(paths, prompt, max_new_tokens, frame_labels=labels)

    def _generate_video(self, video_path: str, prompt: str, max_new_tokens: int, fps: float) -> str:
        import torch
        from qwen_vl_utils import process_vision_info
        messages = [{"role": "user", "content": [
            {"type": "video", "video": video_path, "fps": max(0.1, fps)},
            {"type": "text", "text": prompt},
        ]}]
        try:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            output = self.model.generate(**inputs, max_new_tokens=max(16, int(max_new_tokens)), do_sample=False)
        trimmed = [ids[len(input_ids):] for input_ids, ids in zip(inputs["input_ids"], output)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def caption(self, request: CaptionRequest) -> CaptionResponse:
        expect_conf = bool(getattr(request, "expect_confirmation", False))
        suspected = [str(t) for t in (getattr(request, "suspected_tags", None) or []) if t]
        has_frame_labels = bool(getattr(request, "frame_labels", None))
        if request.prompt:
            prompt = request.prompt
        else:
            prompt = (
                "Analyze only visible visual content in these chronological frames. "
                "Return exactly one compact JSON object with keys summary, objects, attributes, actions, relations, temporal_events, uncertainty"
                + (", confirmed_anomaly, action_tags, confirmation_reason" if expect_conf else "")
                + ". Keep summary under 20 words and each array to at most 4 short items. Use empty arrays when absent. "
                + (
                    "Frames labeled 'Before scene' provide earlier context only; describe summary strictly for the 'Current scene' frames. "
                    if has_frame_labels
                    else ""
                )
                + "Do not use markdown, OCR, subtitles, audio, names, identities or face recognition."
            )
        if expect_conf and "confirmed_anomaly" not in prompt:
            tags_str = ", ".join(suspected) if suspected else "suspicious surveillance behavior"
            prompt += (
                f" Also visually confirm or refute suspected surveillance anomaly ({tags_str}): "
                "include boolean confirmed_anomaly (false only for clearly routine benign actions like normal walking, standing, chatting, shopping, or mopping), "
                "action_tags (array of matching snake_case tags such as falling_collapsed, unattended_bag_drop, fighting_or_vandalism, peering_or_tampering, object_drop_or_theft, evasive_behavior, fire_or_explosion, running_rushing, loitering_pacing, bending_picking_up), "
                "and concise confirmation_reason (under 20 words)."
            )
        started = time.perf_counter()
        target_tokens = int(request.max_new_tokens) if int(getattr(request, "max_new_tokens", 0) or 0) > 0 else settings.VLM_CAPTION_MAX_NEW_TOKENS
        raw = self._generate(request, prompt, target_tokens)
        data = self._extract_json(raw)
        json_repaired = False
        if not data:
            repair_keys = "summary, objects, attributes, actions, relations, temporal_events, uncertainty"
            if expect_conf:
                repair_keys += ", confirmed_anomaly, action_tags, confirmation_reason"
            repair_raw = self._generate(
                request,
                f"Return one compact valid JSON object only. Keys: {repair_keys}. "
                "Summary under 20 words, at most 4 short items per array, empty arrays when absent, no markdown or extra keys.",
                min(settings.VLM_JSON_REPAIR_MAX_NEW_TOKENS, max(64, int(request.max_new_tokens))),
            )
            data = self._extract_json(repair_raw)
            if data:
                raw = repair_raw
                json_repaired = True
            else:
                data = self._extract_partial_caption(repair_raw) or self._extract_partial_caption(raw)
        meta = self.metadata()
        raw_confirmed = data.get("confirmed_anomaly")
        confirmed_val: bool | None = raw_confirmed if isinstance(raw_confirmed, bool) else None
        raw_tags = data.get("action_tags")
        parsed_tags = [str(x).strip() for x in raw_tags if str(x).strip()] if isinstance(raw_tags, list) else []
        conf_reason = str(data.get("confirmation_reason") or data.get("reason") or "").strip()
        return CaptionResponse(
            text=raw,
            summary=str(data.get("summary", raw)),
            objects=[str(x) for x in data.get("objects", [])] if isinstance(data.get("objects", []), list) else [],
            attributes=[str(x) for x in data.get("attributes", [])] if isinstance(data.get("attributes", []), list) else [],
            actions=[str(x) for x in data.get("actions", [])] if isinstance(data.get("actions", []), list) else [],
            relations=[str(x) for x in data.get("relations", [])] if isinstance(data.get("relations", []), list) else [],
            temporal_events=[str(x) for x in data.get("temporal_events", [])] if isinstance(data.get("temporal_events", []), list) else [],
            uncertainty=[str(x) for x in data.get("uncertainty", [])] if isinstance(data.get("uncertainty", []), list) else [],
            people_count=data.get("people_count") if isinstance(data.get("people_count"), int) else None,
            confirmed_anomaly=confirmed_val,
            action_tags=parsed_tags,
            confirmation_reason=conf_reason,
            model_id=meta["model_id"], status="generated", **{k: meta[k] for k in ("vlm_backend", "model_revision", "quantization", "input_mode", "artifact_version")},
            inference_ms=round((time.perf_counter() - started) * 1000, 1),
            json_valid=bool(self._extract_json(raw) or data.get("summary")),
            json_repaired=json_repaired,
        )

    def verify(self, request: VerifyRequest) -> VerifyResponse:
        mapping = list(enumerate([round(float(value), 3) for value in request.timestamps]))
        prompt = (
            f"Determine whether this visible visual event is present: {request.query}. "
            f"Semantic requirements: {request.semantic_requirements}. Frame mapping: {mapping}. "
            "Return JSON only with event_present, start_frame_index, end_frame_index, confidence, reason. "
            "Use integer frame indices, not seconds. Do not identify people or use OCR."
        )
        if request.caption_hint:
            prompt += f" Caption hint to verify visually: {request.caption_hint}"
        if request.verification_mode in ("temporal-v1", "behavior-v2", "open-anomaly-v1"):
            prompt += (
                f" The images are in chronological order, numbered 0 through {len(mapping)-1}. "
                "Compare body and arm positions before, during and after the action. "
                "In reason, cite frame indices and describe the visible transition and any ambiguity. "
                "A positive requires two distinct evidence frames, start_frame_index < end_frame_index. "
                "Do not assume an event from proximity or a single pose. "
                "Apply all semantic requirements above; do not invent an unseen contact."
            )
        if request.verification_mode == "behavior-v2":
            prompt += (
                " Classify the observable action pattern, not intent, injury, hostility or whether it is staged/playful. "
                "A punch motion is a rapid directed arm/fist thrust or swing toward another person with a visible "
                "before/during/after transition. A push motion is directed arm/body extension into another person "
                "with visible transfer of movement or displacement. Proximity or one extended-arm pose alone is insufficient. "
                "Distinguish pointing, handshakes, hugs, helping, and striking an object. "
                "Contact and force are separate observations: do not require contact to last across multiple frames. "
                "Do not invent contact when occluded or between sampled frames. "
                "Also return action_motion (punch, push, none, uncertain), contact_observed (yes, no, unclear), "
                "receiver_response (brief visible reaction or 'not visible'), and uncertainty (brief string). "
                "event_present means an observed punch/push motion; set it false for none or uncertain. "
                "If the action cannot be distinguished, use uncertain, not a definitive normal judgment."
                " Keep reason under 30 words; receiver_response and uncertainty under 8 words each."
            )
        if request.verification_mode == "open-anomaly-v1":
            prompt = (
                f"Review the chronological surveillance event and its before/after context. Scene: {request.scene_context}. "
                "Separate NORMAL reference images, if provided, are comparisons, never evidence of the current event. "
                "Find any observable unusual activity or environmental disruption, without restricting action categories. "
                "Novel appearance alone is not dangerous; consider routine explanations and scene context. "
                "Do not infer sound, speech, identity, medical diagnosis or intent from these images. "
                "Return compact JSON: assessment (normal, suspicious, uncertain), event_present (true only for suspicious), "
                "start_frame_index, end_frame_index (indices of current event images only), confidence (0 to 1), "
                "reason, observations, deviation, alternative_explanation, uncertainty (all short strings). "
                "Use uncertain when occlusion, sparse frames or missing context prevent a decision; do not default to normal. "
                "A suspicious decision must cite at least two distinct current-event frames. Keep every string under 25 words."
            )
        raw = self._generate(request, prompt, request.max_new_tokens)
        data = self._extract_json(raw)
        required = {"event_present", "start_frame_index", "end_frame_index", "confidence"}
        if request.verification_mode == "open-anomaly-v1":
            required |= {"assessment", "reason", "observations", "deviation", "alternative_explanation", "uncertainty"}
        if request.verification_mode == "behavior-v2":
            required |= {"action_motion", "contact_observed", "receiver_response", "uncertainty"}
        if not required.issubset(data):
            data = self._extract_partial_verify(raw)
        if not required.issubset(data):
            repaired = self._generate(
                request,
                (prompt + " Return the complete compact JSON object only."
                 if request.verification_mode in ("temporal-v1", "behavior-v2", "open-anomaly-v1") else
                 "Return one compact JSON object only with event_present, start_frame_index, end_frame_index, confidence, reason."),
                max(64, min(512 if request.verification_mode == "open-anomaly-v1" else 256 if request.verification_mode == "behavior-v2" else 128, request.max_new_tokens)),
            )
            repaired_data = self._extract_json(repaired) or self._extract_partial_verify(repaired)
            if repaired_data:
                raw, data = repaired, repaired_data
        count = len(request.timestamps)
        start = int(data.get("start_frame_index", 0) or 0) if count else 0
        end = int(data.get("end_frame_index", max(0, count - 1)) or 0) if count else 0
        start = max(0, min(start, max(0, count - 1)))
        end = max(start, min(end, max(0, count - 1)))
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0) or 0.0)))
        meta = self.metadata()
        return VerifyResponse(
            event_present=bool(data.get("event_present", False)),
            start_frame_index=start,
            end_frame_index=end,
            confidence=confidence,
            reason=str(data.get("reason", "")), raw_text=raw,
            model_id=meta["model_id"], **{k: meta[k] for k in ("vlm_backend", "model_revision", "quantization", "input_mode", "artifact_version")},
        )

    def answer(self, request: AnswerRequest) -> AnswerResponse:
        prompt = (
            f"Answer only from visible visual evidence in the supplied frames: {request.question}. "
            "If evidence is insufficient, say so. Do not use OCR, subtitles, audio or identity. "
            f"Structured evidence: {json.dumps(request.evidence, ensure_ascii=False)}"
        )
        raw = self._generate(request, prompt, request.max_new_tokens)
        meta = self.metadata()
        return AnswerResponse(answer=raw, model_id=meta["model_id"], status="generated", **{k: meta[k] for k in ("vlm_backend", "model_revision", "quantization", "input_mode")})


class Qwen3VLService(VariantVLMService):
    """Compatibility wrapper for legacy imports; it now points to CapRL Q6."""

    def __init__(self) -> None:
        super().__init__("caprl_qwen3vl_4b_q6")
