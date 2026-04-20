import os
from typing import List
from pydantic_settings import BaseSettings
import platform

class Settings(BaseSettings):
    """
    Environment-aware configuration for HARA Backend

    Automatically detects:
    - PRODUCTION: When RAILWAY_ENVIRONMENT=production or ENVIRONMENT=production
    - PREVIEW: When RAILWAY_ENVIRONMENT=preview or ENVIRONMENT=preview
    - LOCAL: When running locally (no Railway env vars)
    """

    # ==========================================================================
    # ENVIRONMENT DETECTION
    # ==========================================================================
    ENVIRONMENT:         str = os.getenv("ENVIRONMENT", "local")
    RAILWAY_ENVIRONMENT: str = os.getenv("RAILWAY_ENVIRONMENT", "")

    # ==========================================================================
    # MONGODB CONFIGURATION
    # ==========================================================================
    MONGODB_URL: str = os.getenv(
        "MONGODB_URL",
        os.getenv("MONGO_URL", "mongodb://localhost:27017")
    )
    DATABASE_NAME:     str = os.getenv("DATABASE_NAME",     "fmea_db")
    MONGODB_DATABASE:  str = os.getenv("MONGODB_DATABASE",  "fmea_db")

    # ==========================================================================
    # SUPABASE CONFIGURATION
    # ==========================================================================
    SUPABASE_URL: str = os.getenv(
        "SUPABASE_URL",
        "https://vtrfekobfljbubletozj.supabase.co"
    )
    SUPABASE_ANON_KEY: str = os.getenv(
        "SUPABASE_ANON_KEY",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InZ0cmZla29iZmxqYnVibGV0b3pqIiwicm9sZSI6ImFub24iLCJpYXQiOjE3Njc3MjM5OTcsImV4cCI6MjA4MzI5OTk5N30.DNwHFVvNP_RNfhedE8PtZYlrIHA_L4rG9ELby9cwjys"
    )
    SUPABASE_JWT_SECRET: str = os.getenv(
        "SUPABASE_JWT_SECRET",
        "p8AufPuxhyhrFImptlAq/wlW7O9YgA7GqhMV95InOPjqLu2VN3uhXbVaz0ueHZBV6cJay2Tk7VKM7NYX/fQsXQ=="
    )

    # ==========================================================================
    # API CONFIGURATION
    # ==========================================================================
    API_V1_PREFIX: str = "/api/v1"
    SERVICE_PORT:  int = int(os.getenv("PORT", "5004"))

    # ==========================================================================
    # CORS ORIGINS
    # ==========================================================================
    @property
    def allowed_origins(self) -> List[str]:
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT

        origins = [
            "http://localhost:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:3001",
        ]

        if env == "production":
            origins.extend([
                "https://slikworks.app",
                "https://www.slikworks.app",
                "https://striking-vision-production-d219.up.railway.app",
            ])
        elif env == "preview":
            origins.extend([
                "https://slikworks-frontend.vercel.app",
                "https://slikworks-frontend-git-develop-*.vercel.app",
                "https://*.vercel.app",
                "https://slikworks-frontend-lyetoz9qe-safe-link-innovations.vercel.app",
                "https://slikworks-frontend-encyxagr1-safe-link-innovations.vercel.app",
            ])

        custom_origins = os.getenv("ALLOWED_ORIGINS", "")
        if custom_origins:
            origins.extend([o.strip() for o in custom_origins.split(",")])

        return origins

    ALLOWED_ORIGINS: List[str] = []

    # ==========================================================================
    # COLLABORATION SERVICE URLS
    # ==========================================================================
    @property
    def collaboration_service_url(self) -> str:
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        if env == "local":
            return "http://127.0.0.1:5001"
        elif env == "preview":
            return "https://slikworks-collaboration-service-preview.up.railway.app"
        elif env == "production":
            return "https://slikworks-collaboration-service-production.up.railway.app"
        return "http://127.0.0.1:5001"

    @property
    def collaboration_backend_url(self) -> str:
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        if env == "local":
            return "http://127.0.0.1:5002"
        elif env == "preview":
            return "https://slikworks-projectlevel-backend-preview.up.railway.app"
        elif env == "production":
            return "https://slikworks-projectlevel-backend-production.up.railway.app"
        return "http://127.0.0.1:5002"

    COLLABORATION_SERVICE_URL:    str = ""
    COLLABORATION_BACKEND_URL:    str = ""
    COLLABORATION_WEBHOOK_SECRET: str = os.getenv("COLLABORATION_WEBHOOK_SECRET", "")

    # ==========================================================================
    # RAG SERVICE
    # URL is overridable via RAG_SERVICE_URL env var (set this on Railway once
    # the RAG service is deployed and you have its public URL).
    # Falls back to environment-aware defaults for local dev.
    # ==========================================================================
    @property
    def rag_service_url(self) -> str:
        # Explicit override always wins (set on Railway after deploying RAG service)
        override = os.getenv("RAG_SERVICE_URL", "")
        if override:
            return override.rstrip("/")

        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        if env == "local":
            return "http://127.0.0.1:5006"
        elif env == "preview":
            return "https://slikworks-rag-service-preview.up.railway.app"
        elif env == "production":
            return "https://slikworks-rag-service-production.up.railway.app"
        return "http://127.0.0.1:5006"

    RAG_SERVICE_URL: str = ""

    # Shared secret for backend-to-backend auth with the RAG service.
    # Must match INTERNAL_SECRET set in slikworks-rag-service Railway env vars.
    # Generate with: python -c "import secrets; print(secrets.token_hex(32))"
    INTERNAL_SECRET: str = os.getenv("INTERNAL_SECRET", "")

    # Feature flag — set RAG_ENABLED=false to bypass RAG without code changes.
    RAG_ENABLED: bool = os.getenv("RAG_ENABLED", "true").lower() == "true"

    # ==========================================================================
    # OCR CONFIGURATION
    # ==========================================================================
    TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "")

    def get_tesseract_path(self) -> str:
        if self.TESSERACT_CMD:
            return self.TESSERACT_CMD
        if platform.system() == "Windows":
            return r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        return "tesseract"

    # ==========================================================================
    # LLM CONFIGURATION
    # ==========================================================================
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    LLM_MODEL:         str = os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")

    class Config:
        env_file       = ".env"
        case_sensitive = True
        extra          = "allow"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ALLOWED_ORIGINS           = self.allowed_origins
        self.COLLABORATION_SERVICE_URL = self.collaboration_service_url
        self.COLLABORATION_BACKEND_URL = self.collaboration_backend_url
        self.RAG_SERVICE_URL           = self.rag_service_url

        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        print(f"🔧 HARA Backend Configuration:")
        print(f"   Environment:           {env}")
        print(f"   MongoDB URI:           {self._mask_uri(self.MONGODB_URL)}")
        print(f"   Database:              {self.DATABASE_NAME}")
        print(f"   Service Port:          {self.SERVICE_PORT}")
        print(f"   CORS Origins:          {len(self.ALLOWED_ORIGINS)} configured")
        print(f"   Collaboration Service: {self.COLLABORATION_SERVICE_URL}")
        print(f"   Collaboration Backend: {self.COLLABORATION_BACKEND_URL}")
        print(f"   RAG Service URL:       {self.RAG_SERVICE_URL}")
        print(f"   RAG Enabled:           {self.RAG_ENABLED}")
        print(f"   Internal Secret:       {'set' if self.INTERNAL_SECRET else '⚠️  NOT SET'}")

    @staticmethod
    def _mask_uri(uri: str) -> str:
        if "mongodb://" not in uri:
            return uri
        parts = uri.split("@")
        if len(parts) > 1:
            return f"mongodb://***@{parts[1]}"
        return "mongodb://localhost:27017"


settings = Settings()