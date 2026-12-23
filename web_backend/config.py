"""
Production Configuration for CloudSim-DRL Backend Gateway.
Loads environment variables for Render, Railway, AWS, GCP, and local environments.
"""

import os
from typing import List
from pydantic import BaseModel


class Settings(BaseModel):
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    MODEL_PATH: str = os.getenv(
        "MODEL_PATH",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "ppo_vm_scheduler", "ppo_vm_final.zip"),
    )

    SERVER_ENDPOINT: str = os.getenv("SERVER_ENDPOINT", "tcp://127.0.0.1:5555")
    USE_JAVA_IPC: bool = os.getenv("USE_JAVA_IPC", "false").lower() in ("1", "true", "yes")

    RAW_ALLOWED_ORIGINS: str = os.getenv(
        "ALLOWED_ORIGINS",
        "https://deep-reinforcement-learning-based-d.vercel.app,http://localhost:3000,http://localhost:5173,http://localhost:8000,http://127.0.0.1:3000,http://127.0.0.1:5173,http://127.0.0.1:8000",
    )

    @property
    def ALLOWED_ORIGINS(self) -> List[str]:
        if self.RAW_ALLOWED_ORIGINS.strip() == "*":
            return ["*"]
        origins = [o.strip().rstrip("/") for o in self.RAW_ALLOWED_ORIGINS.split(",") if o.strip()]
        vercel_origin = "https://deep-reinforcement-learning-based-d.vercel.app"
        if vercel_origin not in origins:
            origins.insert(0, vercel_origin)
        return origins


settings = Settings()
