"""Two interchangeable backends, chosen with VLM_MODE in docker/compose.yaml:

  local — a vision-language model running in this container (default Qwen2.5-VL-3B-Instruct, 4-bit)
  agy   — Google's Antigravity CLI in headless mode (`agy -p`), signed in either with
          GEMINI_API_KEY or with a Google account (`agy login --no-browser`, kept in a volume)
"""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from PIL import Image


class AdviceError(RuntimeError):
    """Error with a message safe to show to the user.

    Not 502 or 504: Cloudflare replaces those responses with its own page, and the message is lost.
    """

    def __init__(self, message: str, status: int = 500):
        super().__init__(message)
        self.status = status


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


class LocalBackend:
    mode = "local"

    def __init__(self):
        self.model_id = os.environ.get("VLM_LOCAL_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
        self.load_in_4bit = _env_bool("VLM_LOAD_IN_4BIT", True)
        self.device = os.environ.get("VLM_DEVICE", "cuda")
        self.max_new_tokens = int(os.environ.get("VLM_MAX_NEW_TOKENS", "700"))
        self.max_pixels = int(os.environ.get("VLM_MAX_PIXELS", str(640 * 640)))
        self.model = self.processor = None
        self.error: str | None = None
        self.loading = False
        self._load_lock = threading.Lock()
        self._gen_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self.model_id + (" (4-bit)" if self.load_in_4bit and self.device == "cuda" else "")

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        with self._load_lock:
            if self.model is not None:
                return
            self.loading, self.error = True, None
            try:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

                kwargs = {}
                if self.device == "cuda":
                    if not torch.cuda.is_available():
                        raise RuntimeError("找不到 GPU；可在 compose.yaml 設定 VLM_DEVICE=cpu（會很慢）")
                    kwargs["device_map"] = "cuda"
                    if self.load_in_4bit:
                        kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
                    else:
                        kwargs["torch_dtype"] = torch.float16
                else:
                    kwargs["torch_dtype"] = torch.float32
                self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kwargs).eval()
                try:  # Qwen-VL processors accept pixel bounds; others ignore / reject them
                    self.processor = AutoProcessor.from_pretrained(
                        self.model_id, min_pixels=256 * 28 * 28, max_pixels=self.max_pixels)
                except TypeError:
                    self.processor = AutoProcessor.from_pretrained(self.model_id)
            except Exception as e:  # noqa: BLE001 — surfaced through /health
                self.model = self.processor = None
                self.error = f"{type(e).__name__}: {e}"
                raise
            finally:
                self.loading = False

    def generate(self, image: Image.Image | None, system: str, user: str, max_tokens: int | None = None) -> str:
        if self.model is None:
            if self.loading:
                raise AdviceError("模型載入中，請稍候再試", 503)
            try:
                self.load()
            except Exception as e:  # noqa: BLE001
                raise AdviceError(f"本地模型無法載入：{e}", 503) from e
        import torch

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [*([{"type": "image"}] if image else []), {"type": "text", "text": user}]},
        ]
        with self._gen_lock:
            try:
                text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = self.processor(text=[text], images=[image] if image else None, return_tensors="pt").to(self.model.device)
                with torch.inference_mode():
                    out = self.model.generate(**inputs, max_new_tokens=max_tokens or self.max_new_tokens, do_sample=False)
                new_tokens = out[:, inputs["input_ids"].shape[1]:]
                return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
            except torch.cuda.OutOfMemoryError as e:
                raise AdviceError("GPU 記憶體不足，請稍後再試或改用較小的模型", 503) from e
            finally:
                if self.device == "cuda":  # the api container shares this GPU: don't sit on cached memory
                    inputs = out = None
                    torch.cuda.empty_cache()


class AgyBackend:
    """Runs `agy -p` in a throw-away workspace that contains only the photo.

    The photo and the context are untrusted input, so the agent is locked down in settings.json:
    deny rules for shell commands, file writes, URLs and MCP. agy has no inline image input in
    headless mode, so it must read the photo with `read_file`; `toolPermission: strict` would deny
    that, so the default mode is used, which allows reads inside the workspace only. Workspaces live
    under ~/agy-ws (not /tmp, which agy treats as readable), so one request cannot read another's
    photo; ~/.gemini (the sign-in token) is outside every workspace and agy protects it as well.
    (agy 1.5.30 cannot switch off its built-in web search; a query could only carry the prompt.)

    agy saves every conversation under ~/.gemini, including a copy of the photo and the full prompt,
    and `agy conversations clean` leaves the photo and transcript behind. So each request runs with
    its own throw-away HOME (a copy of the sign-in token and settings) that is deleted with the
    workspace afterwards: no photo or prompt outlives the request. History left by older versions
    is purged at startup.
    """
    mode = "agy"
    SETTINGS = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
    WORKSPACES = Path.home() / "agy-ws"
    # copied into each request's HOME: settings, sign-in token, and the onboarding flag
    CARRY = ("settings.json", "antigravity-oauth-token-unified*", "cache/onboarding.json")
    # conversation history agy writes (photos, transcripts, logs, summaries)
    HISTORY = ("brain", "conversations", "implicit", "presence", "log", "conversation_summaries.db",
               "jetbox_summaries_proto.pb", "cache/last_conversations.json")

    def __init__(self):
        self.bin = shutil.which(os.environ.get("AGY_BIN", "agy"))
        self.model = os.environ.get("AGY_MODEL", "").strip()
        self.timeout = int(os.environ.get("AGY_TIMEOUT", "120"))
        self.text_effort = os.environ.get("AGY_QA_EFFORT", "low").strip()
        self.api_key = bool(os.environ.get("GEMINI_API_KEY"))
        self.loading = False
        self._login: tuple[float, bool] | None = None  # (checked_at, signed_in)
        self._login_lock = threading.Lock()
        self._token_lock = threading.Lock()
        self._write_settings()
        self.purge_history()

    def purge_history(self) -> int:
        """Delete conversation history (photos, prompts) in the real agy folder and stale workspaces."""
        removed = 0
        base = self.SETTINGS.parent
        for rel in self.HISTORY:
            p = base / rel
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
                removed += 1
            elif p.exists():
                p.unlink(missing_ok=True)
                removed += 1
        if self.WORKSPACES.is_dir():
            for p in self.WORKSPACES.iterdir():
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
                removed += 1
        return removed

    def _prepare_home(self, home: Path) -> None:
        """A minimal agy HOME for one request: settings + sign-in token copied from the real one."""
        src, dst = self.SETTINGS.parent, home / ".gemini" / "antigravity-cli"
        dst.mkdir(parents=True)
        for pattern in self.CARRY:
            for f in src.glob(pattern):
                if f.is_file():
                    (dst / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst / f.relative_to(src))

    def _keep_refreshed_token(self, home: Path) -> None:
        """If agy refreshed the sign-in token during the request, keep the newer copy."""
        src, real = home / ".gemini" / "antigravity-cli", self.SETTINGS.parent
        with self._token_lock:
            for f in src.glob("antigravity-oauth-token-unified*"):
                target = real / f.name
                try:
                    if target.exists() and f.stat().st_mtime > target.stat().st_mtime \
                            and f.read_bytes() != target.read_bytes():
                        tmp = target.with_name(target.name + ".tmp")
                        shutil.copy2(f, tmp)
                        os.replace(tmp, target)
                except OSError:
                    pass

    @property
    def auth(self) -> str:
        """How agy authenticates: an API key wins over a Google account sign-in."""
        return "api_key" if self.api_key else "google_account"

    def _signed_in(self) -> bool:
        """`agy login --status` (exit 0 = signed in), cached briefly and re-checked so a new login is picked up."""
        with self._login_lock:
            now = time.time()
            if self._login and now - self._login[0] < (300 if self._login[1] else 10):
                return self._login[1]
            try:
                ok = subprocess.run([self.bin, "login", "--status"], capture_output=True, timeout=20).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ok = False
            self._login = (now, ok)
            return ok

    @property
    def error(self) -> str | None:
        if not self.bin:
            return "容器裡找不到 agy；請以 INSTALL_AGY=true 重新建置映像"
        if not self.api_key and not self._signed_in():
            return ("Antigravity CLI 尚未登入：請在 .env 設定 GEMINI_API_KEY，或執行 "
                    "docker compose -f docker/compose.yaml exec -it vlm agy login --no-browser 用 Google 帳號登入")
        return None

    def _write_settings(self) -> None:
        """Merge our lock-down into settings.json, keeping whatever else agy stored there."""
        try:
            settings = json.loads(self.SETTINGS.read_text())
            if not isinstance(settings, dict):
                settings = {}
        except (OSError, ValueError):
            settings = {}
        settings["toolPermission"] = "default"  # in-workspace reads only; headless auto-denies anything that would ask
        settings["permissions"] = {"deny": ["command(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"]}
        if self.api_key:
            settings["modelProvider"] = "gemini"  # required for GEMINI_API_KEY to take effect
        elif settings.get("modelProvider") == "gemini":
            del settings["modelProvider"]  # left from an API-key run; use the signed-in Google account
        self.SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        self.SETTINGS.write_text(json.dumps(settings, indent=2))

    @property
    def model_name(self) -> str:
        return f"Antigravity CLI ({self.model or 'default model'})"

    @property
    def ready(self) -> bool:
        return self.error is None

    def load(self) -> None:  # nothing to preload
        return None

    def generate(self, image: Image.Image | None, system: str, user: str, max_tokens: int | None = None) -> str:
        if err := self.error:
            raise AdviceError(err, 503)
        self.WORKSPACES.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="req-", dir=self.WORKSPACES) as req:
            home, ws = Path(req) / "home", Path(req) / "ws"
            self._prepare_home(home)
            ws.mkdir()
            prompt = f"{system}\n\n{user}\n\n"
            if image:
                image.save(ws / "room.jpg", quality=90)
                prompt += "房間照片是目前資料夾中的 @room.jpg，請先讀取並查看這張圖片，再依上面的格式只輸出 JSON。"
            else:
                prompt += "不要使用任何工具或網路搜尋，直接依上面的資料與格式只輸出 JSON。"
            cmd = [self.bin, "-p", prompt, "--output-format", "json", "--print-timeout", f"{self.timeout}s"]
            if self.model:
                cmd += ["--model", self.model]
            if image is None and self.text_effort:  # the passages are in the prompt: little left to reason about
                cmd += ["--effort", self.text_effort]
            started = time.time()
            try:
                proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=self.timeout + 20,
                                      env={**os.environ, "HOME": str(home)})
            except subprocess.TimeoutExpired as e:
                raise AdviceError(f"Antigravity CLI 超過 {self.timeout} 秒沒有回應", 503) from e
            finally:
                self._keep_refreshed_token(home)
        # leaving the block deletes the request's HOME and workspace: photo copy, transcript and logs
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-300:]
            if "RESOURCE_EXHAUSTED" in tail or "429" in tail:  # agy's text is about the account owner's plan: not for parents
                raise AdviceError("AI 的使用額度已經用完，請過幾天再試。其他功能不受影響。", 503)
            self._login = None  # a sign-in may have expired or been revoked: re-check next time
            raise AdviceError(f"Antigravity CLI 執行失敗（exit {proc.returncode}）：{tail}")
        try:
            env = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return proc.stdout  # older/odd output: let the parser try
        if env.get("status") not in (None, "SUCCESS"):
            raise AdviceError(f"Antigravity CLI 狀態 {env.get('status')}：{str(env.get('error'))[:300]}")
        if not env.get("response"):
            raise AdviceError(f"Antigravity CLI 沒有回傳內容（{time.time() - started:.0f} 秒）")
        return env["response"]


def make_backend():
    mode = os.environ.get("VLM_MODE", "local").strip().lower()
    if mode == "local":
        return LocalBackend()
    if mode == "agy":
        return AgyBackend()
    raise ValueError(f"VLM_MODE 必須是 local 或 agy，目前是 {mode!r}")
