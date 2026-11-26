import base64
import hashlib
import hmac
import json
import os
import random
import secrets
import smtplib
import sqlite3
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import List, Optional

import httpx
import numpy as np
import onnxruntime as ort
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from tokenizers import Tokenizer

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None
    dict_row = None

# ==========================================
# 1. LOAD .env FILE (ZERO EXTRA DEPENDENCIES)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent


def load_dotenv_file():
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


load_dotenv_file()

ONNX_DIR = BASE_DIR / "onnx_model"
STATIC_DIR = BASE_DIR / "static"
DB_PATH = Path(os.getenv("DB_PATH", str(BASE_DIR / "mindcheck.db")))
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
USE_POSTGRES = DATABASE_URL.startswith(("postgres://", "postgresql://"))
CHUNK_MAX_LEN = 512

app = FastAPI(title="MindCheck AI")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

ort_session = None
tokenizer = None
cls_id = 101
sep_id = 102
pad_id = 0
threshold = 0.5


# ==========================================
# 2. DATABASE LAYER (NEON POSTGRES OR SQLITE)
# ==========================================
class DBConnection:
    """Thin wrapper so the exact same queries work on Neon Postgres and local SQLite."""

    def __init__(self):
        if USE_POSTGRES:
            if psycopg is None:
                raise RuntimeError(
                    "DATABASE_URL is set to Postgres, but 'psycopg' is not installed. "
                    "Run: python -m pip install 'psycopg[binary]'"
                )
            self.conn = psycopg.connect(DATABASE_URL, row_factory=dict_row)
            self.is_pg = True
        else:
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(DB_PATH)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.is_pg = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type:
            self.conn.rollback()
        else:
            self.conn.commit()
        self.conn.close()

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self.is_pg else query

    def execute(self, query: str, params=()):
        cur = self.conn.cursor()
        cur.execute(self._sql(query), params)
        return cur

    def fetchone(self, query: str, params=()):
        cur = self.execute(query, params)
        row = cur.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self, query: str, params=()):
        cur = self.execute(query, params)
        return [dict(r) for r in cur.fetchall()]

    def insert_returning_id(self, query: str, params=()) -> int:
        if self.is_pg:
            cur = self.execute(query + " RETURNING id", params)
            return int(cur.fetchone()["id"])
        cur = self.execute(query, params)
        return int(cur.lastrowid)


def get_db() -> DBConnection:
    return DBConnection()


def init_db():
    if USE_POSTGRES:
        statements = [
            """
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS password_resets (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                code TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS messages (
                id SERIAL PRIMARY KEY,
                conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                dep_score DOUBLE PRECISION,
                anx_score DOUBLE PRECISION,
                created_at TEXT NOT NULL
            )
            """,
        ]
        with get_db() as db:
            for stmt in statements:
                db.execute(stmt)
    else:
        with get_db() as db:
            db.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS password_resets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    code TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    dep_score REAL,
                    anx_score REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                """
            )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected_hex = stored.split("$", 1)
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return hmac.compare_digest(dk.hex(), expected_hex)


def send_reset_email(to_email: str, code: str) -> bool:
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_from = os.getenv("SMTP_FROM", smtp_user).strip()

    if not (smtp_host and smtp_user and smtp_pass):
        return False

    msg = EmailMessage()
    msg["Subject"] = "MindCheck AI — Password Reset Code"
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg.set_content(
        f"Your MindCheck AI password reset code is: {code}\n\n"
        "This code expires in 15 minutes. If you didn't request this, you can ignore this email."
    )

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True
    except Exception as exc:
        print(f"[SMTP Error] {exc}")
        return False


def load_onnx_distilbert():
    global ort_session, tokenizer, cls_id, sep_id, pad_id, threshold
    model_path = ONNX_DIR / "model_int8.onnx"
    if not model_path.exists():
        model_path = ONNX_DIR / "model_fp32.onnx"
    if not model_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found in '{ONNX_DIR}'. "
            "Run 'python export_onnx.py' first to generate onnx_model/."
        )

    tok_path = ONNX_DIR / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer file '{tok_path}' not found.")

    tokenizer = Tokenizer.from_file(str(tok_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    cls_id = tokenizer.token_to_id("[CLS]") or 101
    sep_id = tokenizer.token_to_id("[SEP]") or 102
    pad_id = tokenizer.token_to_id("[PAD]") or 0

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    ort_session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    meta_path = ONNX_DIR / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        threshold = float(meta.get("threshold", 0.5))


@app.on_event("startup")
def startup_event():
    init_db()
    load_onnx_distilbert()
    db_mode = "Neon/Cloud Postgres" if USE_POSTGRES else f"Local SQLite ({DB_PATH.name})"
    llm_mode = (
        "Groq" if os.getenv("GROQ_API_KEY", "").strip()
        else ("Gemini" if os.getenv("GEMINI_API_KEY", "").strip() else "NONE (using fallback!)")
    )
    print(f"[MindCheck AI] Model: ONNX | DB: {db_mode} | LLM: {llm_mode}")


# ==========================================
# 3. AUTH DEPENDENCY
# ==========================================
def get_current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated.")
    token = authorization.split(" ", 1)[1].strip()
    with get_db() as db:
        row = db.fetchone(
            """
            SELECT u.id, u.name, u.email
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        )
    if not row:
        raise HTTPException(status_code=401, detail="Invalid or expired session.")
    return {"id": row["id"], "name": row["name"], "email": row["email"], "token": token}


# ==========================================
# 4. 512-TOKEN SLIDING-WINDOW INFERENCE (ONNX)
# ==========================================
def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def predict_long_text(text: str, chunk_max_len: int = CHUNK_MAX_LEN):
    token_ids = tokenizer.encode(text, add_special_tokens=False).ids
    content_len = chunk_max_len - 2
    stride = content_len // 2

    if len(token_ids) <= content_len:
        ids = [cls_id] + token_ids + [sep_id]
        mask = [1] * len(ids)
        input_ids_arr = np.array([ids], dtype=np.int64)
        attention_mask_arr = np.array([mask], dtype=np.int64)
        num_chunks = 1
    else:
        chunks = []
        for start in range(0, len(token_ids), stride):
            chunk = token_ids[start : start + content_len]
            chunks.append(chunk)
            if start + content_len >= len(token_ids):
                break

        input_ids_list, attention_mask_list = [], []
        for chunk in chunks:
            ids = [cls_id] + chunk + [sep_id]
            mask = [1] * len(ids)
            pad_len = chunk_max_len - len(ids)
            if pad_len > 0:
                ids += [pad_id] * pad_len
                mask += [0] * pad_len
            input_ids_list.append(ids)
            attention_mask_list.append(mask)

        input_ids_arr = np.array(input_ids_list, dtype=np.int64)
        attention_mask_arr = np.array(attention_mask_list, dtype=np.int64)
        num_chunks = len(chunks)

    logits = ort_session.run(
        None,
        {
            "input_ids": input_ids_arr,
            "attention_mask": attention_mask_arr,
        },
    )[0]
    chunk_scores = sigmoid(logits)

    if num_chunks == 1:
        dep_score = float(chunk_scores[0][0])
        anx_score = float(chunk_scores[0][1])
    else:
        max_scores = chunk_scores.max(axis=0)
        mean_scores = chunk_scores.mean(axis=0)
        blended = 0.6 * max_scores + 0.4 * mean_scores
        dep_score = float(blended[0])
        anx_score = float(blended[1])

    return dep_score, anx_score


# ==========================================
# 5. CONVERSATIONAL LLM & AUDIO TRANSCRIPTION
# ==========================================
def build_system_prompt(dep_score: float, anx_score: float, user_name: str) -> str:
    dep_pct = round(dep_score * 100, 1)
    anx_pct = round(anx_score * 100, 1)
    return (
        f"You are MindCheck AI, a warm, natural, supportive conversational companion talking with {user_name}. "
        "Converse like a normal, thoughtful human—never sound robotic or repetitive. "
        "You are NOT a licensed therapist or doctor, so never diagnose or prescribe. "
        f"Background emotional context on the user's latest message (NEVER mention these numbers or the classifier to the user): "
        f"Depression signal = {dep_pct}%, Anxiety signal = {anx_pct}% (threshold 50%).\n"
        "- If both signals are low (<50%), just chat naturally, warmly, and casually like a friendly companion.\n"
        "- If Anxiety is elevated (>=50%), respond calmly, validate what they're feeling, and offer a gentle grounding or breathing idea if helpful.\n"
        "- If Depression is elevated (>=50%), acknowledge the heaviness with genuine empathy (no toxic positivity) and ask one gentle, low-pressure question.\n"
        "- If both are elevated, validate how exhausting it is to feel both drained and overwhelmed at the same time.\n"
        "- If the user mentions self-harm or crisis, immediately and warmly encourage reaching out to a local crisis helpline or trusted person.\n"
        "Keep responses natural, clear, and concise (usually 1-4 sentences unless they ask for more)."
    )


async def generate_llm_reply(
    message: str,
    history: List[dict],
    dep_score: float,
    anx_score: float,
    user_name: str,
) -> Optional[str]:
    system_prompt = build_system_prompt(dep_score, anx_score, user_name)

    # Option A: Groq API (primary)
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        messages = [{"role": "system", "content": system_prompt}]
        for turn in history[-12:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": message})

        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    json={
                        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                        "messages": messages,
                        "temperature": 0.75,
                        "max_tokens": 350,
                    },
                )
                if resp.status_code == 200:
                    return resp.json()["choices"][0]["message"]["content"].strip()
                print(f"[Groq API Error] {resp.status_code}: {resp.text[:300]}")
        except Exception as exc:
            print(f"[Groq API Exception] {exc}")

    # Option B: Gemini API (backup)
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip()
        contents = []
        for turn in history[-12:]:
            role = "model" if turn["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": turn["content"]}]})
        contents.append({"role": "user", "parts": [{"text": message}]})

        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent",
                    headers={
                        "x-goog-api-key": gemini_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": contents,
                        "generationConfig": {"temperature": 0.75, "maxOutputTokens": 350},
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return data["candidates"][0]["content"]["parts"][0]["text"].strip()
                print(f"[Gemini API Error] {resp.status_code}: {resp.text[:300]}")
        except Exception as exc:
            print(f"[Gemini API Exception] {exc}")

    return None


async def transcribe_audio_bytes(audio_bytes: bytes, mime_type: str, filename: str) -> str:
    clean_mime = (mime_type or "audio/webm").split(";")[0].strip()

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    data={"model": "whisper-large-v3-turbo"},
                    files={"file": (filename or "recording.webm", audio_bytes, clean_mime)},
                )
                if resp.status_code == 200:
                    return resp.json().get("text", "").strip()
                print(f"[Groq Whisper Error] {resp.status_code}: {resp.text[:300]}")
        except Exception as exc:
            print(f"[Groq Whisper Exception] {exc}")

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip()
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent",
                    headers={
                        "x-goog-api-key": gemini_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "contents": [
                            {
                                "role": "user",
                                "parts": [
                                    {
                                        "text": (
                                            "Transcribe this audio recording accurately. "
                                            "Return ONLY the spoken words with natural punctuation "
                                            "and no extra commentary. If no speech is audible, return an empty string."
                                        )
                                    },
                                    {
                                        "inline_data": {
                                            "mime_type": clean_mime,
                                            "data": audio_b64,
                                        }
                                    },
                                ],
                            }
                        ],
                        "generationConfig": {"temperature": 0.0},
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    return "".join(p.get("text", "") for p in parts).strip()
                print(f"[Gemini Audio Error] {resp.status_code}: {resp.text[:300]}")
        except Exception as exc:
            print(f"[Gemini Audio Exception] {exc}")

    raise HTTPException(
        status_code=503,
        detail="Voice transcription unavailable. Configure GROQ_API_KEY or GEMINI_API_KEY.",
    )


def fallback_reply(dep_score: float, anx_score: float) -> str:
    dep_high = dep_score >= threshold
    anx_high = anx_score >= threshold

    if dep_high and anx_high:
        return "It sounds like you're carrying a really heavy mix right now—feeling drained while your mind still won't slow down. What's been weighing on you the most today?"
    if anx_high:
        return "It sounds like your mind is running at full speed right now. Try taking one slow breath in for 4 seconds and out for 6. What's been sitting at the front of your mind?"
    if dep_high:
        return "Thank you for sharing that—it sounds like things have been feeling heavy lately. You don't have to put on a brave face here. How long have you been feeling this way?"
    return random.choice(
        [
            "Hey! I'm here and listening—what's been going on with you today?",
            "Good to hear from you! What's on your mind right now?",
        ]
    )


# ==========================================
# 6. SCHEMAS
# ==========================================
class SignupRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    email: str
    code: str
    new_password: str


class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[int] = None


# ==========================================
# 7. ROUTES — FRONTEND & HEALTH
# ==========================================
@app.get("/")
def serve_home():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": ort_session is not None,
        "engine": "onnx",
        "database": "postgres" if USE_POSTGRES else "sqlite",
        "llm_configured": bool(os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY")),
    }


# ==========================================
# 8. ROUTES — AUTHENTICATION & PASSWORD RESET
# ==========================================
@app.post("/api/auth/signup")
def signup(req: SignupRequest):
    name = req.name.strip()
    email = req.email.strip().lower()
    password = req.password

    if not name or not email or len(password) < 6:
        raise HTTPException(
            status_code=400,
            detail="Please provide a name, valid email, and a password of at least 6 characters.",
        )

    pw_hash = hash_password(password)
    created = now_iso()

    try:
        with get_db() as db:
            user_id = db.insert_returning_id(
                "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (name, email, pw_hash, created),
            )
            token = secrets.token_urlsafe(32)
            db.execute(
                "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_id, created),
            )
    except Exception as exc:
        if "unique" in str(exc).lower() or "integrity" in str(exc).lower():
            raise HTTPException(status_code=409, detail="An account with that email already exists.")
        raise

    return {"token": token, "user": {"id": user_id, "name": name, "email": email}}


@app.post("/api/auth/login")
def login(req: LoginRequest):
    email = req.email.strip().lower()
    with get_db() as db:
        user = db.fetchone(
            "SELECT id, name, email, password_hash FROM users WHERE email = ?", (email,)
        )
        if not user or not verify_password(req.password, user["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        token = secrets.token_urlsafe(32)
        db.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, user["id"], now_iso()),
        )

    return {
        "token": token,
        "user": {"id": user["id"], "name": user["name"], "email": user["email"]},
    }


@app.post("/api/auth/forgot-password")
def forgot_password(req: ForgotPasswordRequest):
    email = req.email.strip().lower()
    if not email:
        raise HTTPException(status_code=400, detail="Please enter your email address.")

    with get_db() as db:
        user = db.fetchone("SELECT id FROM users WHERE email = ?", (email,))
        if not user:
            return {
                "message": "If an account exists for that email, a 6-digit reset code has been generated."
            }

        code = f"{secrets.randbelow(1_000_000):06d}"
        now = datetime.now(timezone.utc)
        expires = (now + timedelta(minutes=15)).isoformat()

        db.execute("UPDATE password_resets SET used = 1 WHERE user_id = ?", (user["id"],))
        db.execute(
            "INSERT INTO password_resets (user_id, code, expires_at, used, created_at) VALUES (?, ?, ?, 0, ?)",
            (user["id"], code, expires, now.isoformat()),
        )

    if send_reset_email(email, code):
        return {"message": "A 6-digit reset code has been sent to your email."}

    print(f"[Password Reset] Email: {email} | Code: {code} (valid 15 min)")
    return {
        "message": "Reset code generated (email delivery not configured yet—use the code below).",
        "dev_code": code,
    }


@app.post("/api/auth/reset-password")
def reset_password(req: ResetPasswordRequest):
    email = req.email.strip().lower()
    code = req.code.strip()
    new_password = req.new_password

    if len(new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters.")

    with get_db() as db:
        user = db.fetchone("SELECT id FROM users WHERE email = ?", (email,))
        if not user:
            raise HTTPException(status_code=400, detail="Invalid email or reset code.")

        reset_row = db.fetchone(
            """
            SELECT id, code, expires_at, used
            FROM password_resets
            WHERE user_id = ? AND used = 0
            ORDER BY id DESC
            LIMIT 1
            """,
            (user["id"],),
        )

        if not reset_row or not hmac.compare_digest(reset_row["code"], code):
            raise HTTPException(status_code=400, detail="Invalid or expired reset code.")

        expires_at = datetime.fromisoformat(reset_row["expires_at"])
        if datetime.now(timezone.utc) > expires_at:
            raise HTTPException(status_code=400, detail="Reset code has expired. Please request a new one.")

        new_hash = hash_password(new_password)
        db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user["id"]))
        db.execute("UPDATE password_resets SET used = 1 WHERE id = ?", (reset_row["id"],))
        db.execute("DELETE FROM sessions WHERE user_id = ?", (user["id"],))

    return {"message": "Password updated! You can now log in with your new password."}


@app.get("/api/auth/me")
def get_me(user=Depends(get_current_user)):
    return {"user": {"id": user["id"], "name": user["name"], "email": user["email"]}}


@app.post("/api/auth/logout")
def logout(user=Depends(get_current_user)):
    with get_db() as db:
        db.execute("DELETE FROM sessions WHERE token = ?", (user["token"],))
    return {"status": "logged_out"}


# ==========================================
# 9. ROUTES — TRANSCRIPTION, CONVERSATIONS & CHAT
# ==========================================
@app.post("/api/transcribe")
async def transcribe_endpoint(
    audio: UploadFile = File(...),
    user=Depends(get_current_user),
):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio recording.")
    if len(audio_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio recording is too large (max 15 MB).")

    transcript = await transcribe_audio_bytes(
        audio_bytes=audio_bytes,
        mime_type=audio.content_type or "audio/webm",
        filename=audio.filename or "recording.webm",
    )
    return {"text": transcript}


@app.get("/api/conversations")
def list_conversations(user=Depends(get_current_user)):
    with get_db() as db:
        rows = db.fetchall(
            """
            SELECT id, title, updated_at
            FROM conversations
            WHERE user_id = ?
            ORDER BY updated_at DESC
            """,
            (user["id"],),
        )
    return {"conversations": rows}


@app.get("/api/conversations/{conv_id}/messages")
def get_messages(conv_id: int, user=Depends(get_current_user)):
    with get_db() as db:
        conv = db.fetchone(
            "SELECT id, title FROM conversations WHERE id = ? AND user_id = ?",
            (conv_id, user["id"]),
        )
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")

        rows = db.fetchall(
            """
            SELECT id, role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conv_id,),
        )

    return {"conversation": conv, "messages": rows}


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: int, user=Depends(get_current_user)):
    with get_db() as db:
        cur = db.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conv_id, user["id"]),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "deleted"}


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest, user=Depends(get_current_user)):
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    ts = now_iso()
    conv_id = req.conversation_id

    with get_db() as db:
        if conv_id is None:
            title = (text[:42] + "...") if len(text) > 42 else text
            conv_id = db.insert_returning_id(
                "INSERT INTO conversations (user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (user["id"], title, ts, ts),
            )
            history = []
        else:
            conv = db.fetchone(
                "SELECT id, title FROM conversations WHERE id = ? AND user_id = ?",
                (conv_id, user["id"]),
            )
            if not conv:
                raise HTTPException(status_code=404, detail="Conversation not found.")
            title = conv["title"]
            rows = db.fetchall(
                "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conv_id,),
            )
            history = [{"role": r["role"], "content": r["content"]} for r in rows]

    dep_score, anx_score = predict_long_text(text)

    reply = await generate_llm_reply(text, history, dep_score, anx_score, user["name"])
    if not reply:
        reply = fallback_reply(dep_score, anx_score)

    reply_ts = now_iso()
    with get_db() as db:
        db.execute(
            "INSERT INTO messages (conversation_id, role, content, dep_score, anx_score, created_at) VALUES (?, 'user', ?, ?, ?, ?)",
            (conv_id, text, dep_score, anx_score, ts),
        )
        db.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
            (conv_id, reply, reply_ts),
        )
        db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (reply_ts, conv_id),
        )

    return {
        "conversation_id": conv_id,
        "title": title,
        "reply": reply,
    }
