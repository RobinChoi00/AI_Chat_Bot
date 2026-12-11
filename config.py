# config.py
import os
from dotenv import load_dotenv

load_dotenv(override=True)

# ==========================================
# 1. Business Logic & UI Strings (비즈니스 설정)
# ==========================================
SUPPORT_BUSINESS_HOURS = "Mon-Fri, 9:30 AM - 6:30 PM / Sat, 10:00 AM - 4:00 PM CST"

SALES_PHONE = "+1-888-848-2630 ext. 2"
WARRANTY_PHONE = "+1-888-848-2630 ext. 3"
WARRANTY_BUSINESS_HOURS = "Mon-Fri, 10:00 AM - 6:00 PM CST"


def department_phone_directory() -> str:
    """Customer-facing Sales vs Warranty numbers on the shared main line."""
    return (
        f"**Sales (delivery & orders):** {SALES_PHONE}\n"
        f"**Warranty (setup & defects):** {WARRANTY_PHONE}"
    )


# Shown on after-hours IVR when sales may still answer on weekends (configure per ops).
SALES_BUSINESS_HOURS = os.environ.get(
    "SALES_BUSINESS_HOURS",
    "Sales may be available on Saturdays — warranty phone support is weekdays only.",
)

SALES_PHONE_BY_DOMAIN = {
    "osakiusa":          "+1-888-501-5988",
    "titanchair":        "+1-888-848-2630 ext. 2",
    "osakimassagechair": "+1-214-613-1630",
}

SALES_EMAIL_BY_DOMAIN = {
    "titanchair": "info@osakititan.com",
    "osakiusa": "osakiusa@osakititan.com",
    "osakimassagechair": "oskmc@osakititan.com",
}

# Address printed in warranty chat, customer receipts, and customer Reply-To.
# Staff notification mail uses WARRANTY_TEAM_EMAIL and may point at a different inbox.
WARRANTY_PUBLIC_EMAIL = "service@osakititan.com"
WARRANTY_TEAM_EMAIL = os.environ.get("WARRANTY_TEAM_EMAIL", WARRANTY_PUBLIC_EMAIL)

# Warranty evidence uploads — notify these team inboxes (additive; customer still sees service@).
WARRANTY_EVIDENCE_NOTIFY_RECIPIENTS: list[tuple[str, str]] = [
    ("Cong Huynh-Tran", "cong.t@osakititan.com"),
    ("Jose Alfonzo", "jose.a@osakititan.com"),
    ("Alfonso Cardenas", "alfonso.c@osakititan.com"),
    ("Roman Medrano", "roman.m@osakititan.com"),
    ("Fred Dominguez", "fred.d@osakititan.com"),
    ("Ryan Harp", "ryan.h@osakititan.com"),
]

EMAIL_SENDER = os.environ.get("EMAIL_SENDER")
EMAIL_PASSWORD = os.environ.get("EMAIL_PASSWORD")
SMTP_SERVER = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", 587))

# Sender shown on warranty mail to customers, e.g.
# "Osaki & Titan Warranty <service@osakititan.com>". SMTP still logs in as
# EMAIL_SENDER, so that account must be allowed to send as this address (Gmail:
# "Send mail as"); otherwise Gmail rewrites From back to EMAIL_SENDER. Staff
# notices keep EMAIL_SENDER: mail from service@ to the Freshdesk inbox behind it
# can be dropped or loop. Unset, customers keep seeing EMAIL_SENDER.
WARRANTY_CUSTOMER_FROM = os.environ.get("WARRANTY_CUSTOMER_FROM", "").strip()

SUPPORT_CONTACT_MSG = f"If you need further assistance, please contact our support team at {WARRANTY_PHONE}. Our business hours are {SUPPORT_BUSINESS_HOURS}."

# 본사/쇼룸 주소 — 고객이 showroom / location / visit / address 질문 시 사용
COMPANY_ADDRESS = "1001 W Crosby Rd, Carrollton, TX 75006"
SHOWROOM_LOCATION = COMPANY_ADDRESS

# Prior notice for chat recording/storage (Florida FSCA-style disclosure).
CHAT_RECORDING_NOTICE = (
    "By continuing this chat, you agree to our Privacy Policy and Terms of Service. "
    "This conversation may be recorded, stored, and reviewed to provide support "
    "and improve our service. "
    "Messages, email addresses, and photos or videos you share may also be stored "
    "for warranty support. "
    f"If you do not agree, please close this chat and contact us by phone at {WARRANTY_PHONE} instead."
)

CHAT_WELCOME_MESSAGE = (
    "Hello! Welcome to Osaki & Titan support. 👋\n\n"
    "Which massage chair model do you have? "
    "You can find it on the serial-number sticker on your chair "
    "(for example, OS-4000T, Solo Flex, or Hypnos 4D).\n\n"
    "Tell me your model, or ask about specs, pricing, orders, delivery, warranty, "
    "or troubleshooting.\n\n"
    f"{department_phone_directory()}\n\n"
    "---\n\n"
    f"{CHAT_RECORDING_NOTICE}"
)

WARRANTY_WELCOME_MESSAGE = (
    "Hello! Welcome to Osaki & Titan warranty support. 👋\n\n"
    "First, which massage chair model do you have? "
    "You can find it on the serial-number sticker on your chair "
    "(for example, OS-4000T, Solo Flex, or Hypnos 4D).\n\n"
    "Please type your model below. Once we confirm it, we'll guide you through "
    "setup or a defect. For delivery and tracking, call sales.\n\n"
    f"{department_phone_directory()}\n\n"
    "---\n\n"
    f"{CHAT_RECORDING_NOTICE}"
)


def get_contact_msg(routing: str, target_domain: str, language: str = "en") -> str:
    """Return the correct footer based on intent (Sales vs Warranty) and domain."""
    is_sales = "PRODUCTS" in routing.upper()

    if is_sales:
        domain_lower = (target_domain or "").lower()
        phone = WARRANTY_PHONE
        for key, number in SALES_PHONE_BY_DOMAIN.items():
            if key in domain_lower:
                phone = number
                break
        directory = department_phone_directory()
        if language == "es":
            return (
                f"Para consultas de ventas, llame al {phone}. Horario: {SUPPORT_BUSINESS_HOURS}.\n"
                f"{directory}"
            )
        if language == "ko":
            return (
                f"구매 상담은 {phone}으로 연락해 주세요. 운영 시간: {SUPPORT_BUSINESS_HOURS}.\n"
                f"{directory}"
            )
        return (
            f"For sales inquiries, please contact us at {phone}. "
            f"Our business hours are {SUPPORT_BUSINESS_HOURS}.\n"
            f"{directory}"
        )

    directory = department_phone_directory()
    if language == "es":
        return (
            f"Si necesita más ayuda, llame al equipo de garantía al {WARRANTY_PHONE}. "
            f"Horario de garantía: {WARRANTY_BUSINESS_HOURS}.\n"
            f"{directory}"
        )
    if language == "ko":
        return (
            f"추가 도움이 필요하면 보증팀 {WARRANTY_PHONE}으로 연락해 주세요. "
            f"보증팀 운영 시간: {WARRANTY_BUSINESS_HOURS}.\n"
            f"{directory}"
        )
    return (
        f"If you need further assistance, please contact our warranty team at "
        f"{WARRANTY_PHONE}. Our warranty hours are {WARRANTY_BUSINESS_HOURS}.\n"
        f"{directory}"
    )

# 프론트엔드에서 도메인을 넘겨주지 않았을 때 사용할 기본 폴백(Fallback) 도메인
DEFAULT_TARGET_DOMAIN = "https://titanchair.com"

# 수리 매뉴얼 링크 중앙 관리
REPAIR_MANUAL_URL = "https://www.otasupport.com"


# ==========================================
# 2. AI Engine & System Settings (시스템 튜닝 설정)
# ==========================================
MAX_RETRIES = 3

# LLM model settings — override via env without code changes.
_DEFAULT_AGENT_MODEL = "gpt-6.1-sol"
_DEFAULT_ROUTER_MODEL = "gpt-6-luna"
AGENT_MODEL = os.environ.get("OPENAI_AGENT_MODEL", "").strip() or _DEFAULT_AGENT_MODEL
ROUTER_MODEL = os.environ.get("OPENAI_ROUTER_MODEL", "").strip() or _DEFAULT_ROUTER_MODEL
MODEL_CONFIGURATION = {
    "agent": {"effective_model": AGENT_MODEL, "default_model": _DEFAULT_AGENT_MODEL,
              "source": "env" if os.environ.get("OPENAI_AGENT_MODEL", "").strip() else "default"},
    "router": {"effective_model": ROUTER_MODEL, "default_model": _DEFAULT_ROUTER_MODEL,
               "source": "env" if os.environ.get("OPENAI_ROUTER_MODEL", "").strip() else "default"},
}

# 💰 [Cost Optimization] Embedding model:
# - text-embedding-3-small : 5x cheaper than ada-002 AND higher quality.
# - Switching requires rebuilding the FAISS index (`python script/master_ingester.py`)
#   because vector dimensions differ from ada-002.
# - Set to "text-embedding-ada-002" if you can't rebuild yet.
EMBEDDING_MODEL = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# OpenAI client behavior (applied via the OpenAI SDK).
# - timeout: per-call hard ceiling. Tool-calling rounds rarely exceed 30s.
# - max_retries: SDK handles 429/5xx with exponential backoff automatically.
OPENAI_REQUEST_TIMEOUT = float(os.environ.get("OPENAI_REQUEST_TIMEOUT", 45))
OPENAI_MAX_RETRIES = int(os.environ.get("OPENAI_MAX_RETRIES", 3))

# LLM 창의성 통제 (0.0 = 극강의 팩트 위주, 1.0 = 창의적 지어내기)
# (참고: main.py에서 스트리밍 응답 시 0.1을 쓰고 있으므로 일치시킴)
LLM_TEMPERATURE = 0.1 

# RAG(FAISS) 검색 설정
FAISS_SEARCH_K = 5 # 사용자 질문 시 Vector DB에서 가져올 최대 문서(Chunk) 개수


# ==========================================
# 3. Cost Observability — token pricing per 1M tokens (USD)
# ==========================================
# Used by the usage logger to estimate per-request cost. Update if OpenAI
# changes prices. Cached input is billed at 50% of the regular input rate
# (OpenAI prompt caching).
MODEL_PRICING_USD_PER_1M = {
    "gpt-5.6":            {"input": 5.00, "cached_input": 0.50, "output": 30.00},
    "gpt-5.6-sol":        {"input": 5.00, "cached_input": 0.50, "output": 30.00},
    "gpt-5.6-terra":      {"input": 2.50, "cached_input": 0.25, "output": 15.00},
    "gpt-5.6-luna":       {"input": 1.00, "cached_input": 0.10, "output": 6.00},
    "gpt-4o":              {"input": 2.50, "cached_input": 1.25, "output": 10.00},
    "gpt-4o-mini":         {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "gpt-4.1":             {"input": 2.00, "cached_input": 0.50, "output": 8.00},
    "gpt-4.1-mini":        {"input": 0.40, "cached_input": 0.10, "output": 1.60},
    "text-embedding-3-small": {"input": 0.02, "cached_input": 0.02, "output": 0.0},
    "text-embedding-3-large": {"input": 0.13, "cached_input": 0.13, "output": 0.0},
    "text-embedding-ada-002": {"input": 0.10, "cached_input": 0.10, "output": 0.0},
}


# ==========================================
# 4. Rate Limiting (slowapi)
# ==========================================
# Per-IP rate limits to protect against accidental loops / abuse / cost bombs.
# Override via env if you need to scale up.
RATE_LIMIT_PER_MINUTE = os.environ.get("RATE_LIMIT_PER_MINUTE", "30/minute")
RATE_LIMIT_PER_HOUR = os.environ.get("RATE_LIMIT_PER_HOUR", "200/hour")


# ==========================================
# 5. Response cache for repeat FAQ queries
# ==========================================
# Common questions ("what's your warranty?", "business hours?") repeat
# constantly. Caching their answers for a short TTL bypasses the full
# agent-loop cost. PII-tinted queries (email/order id) bypass the cache.
CHAT_CACHE_ENABLED = os.environ.get("CHAT_CACHE_ENABLED", "1") == "1"
CHAT_CACHE_TTL_SECONDS = int(os.environ.get("CHAT_CACHE_TTL_SECONDS", 600))  # 10 min
CHAT_CACHE_MAX_ENTRIES = int(os.environ.get("CHAT_CACHE_MAX_ENTRIES", 512))

# Pre-LLM scope gate (blocks off-topic before the agent loop).
SCOPE_CLASSIFIER_ENABLED = os.environ.get("SCOPE_CLASSIFIER_ENABLED", "1") == "1"
SCOPE_CLASSIFIER_LLM = os.environ.get("SCOPE_CLASSIFIER_LLM", "1") == "1"


# ==========================================
# 6. CORS — restrict allowed origins in production
# ==========================================
# Comma-separated list, or "*" to allow all (dev only).
_DEFAULT_PRODUCTION_CORS = (
    "https://www.osakiusa.com,https://osakiusa.com,"
    "https://www.titanchair.com,https://titanchair.com,"
    "https://www.osakimassagechair.com,https://osakimassagechair.com,"
    "https://help.osakichair.com"
)
_cors_default = (
    _DEFAULT_PRODUCTION_CORS
    if os.environ.get("APP_ENV", "").strip().lower() == "production"
    else "*"
)
CORS_ALLOWED_ORIGINS = os.environ.get("CORS_ALLOWED_ORIGINS", _cors_default).split(",")
