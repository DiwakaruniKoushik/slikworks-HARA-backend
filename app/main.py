from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.config import settings
from app.db import connect_to_mongo, close_mongo_connection
from app.api.v1 import hara, vehicle_info, hara_data, hara_mapping, risk_assessment_router, acceptance_criteria, machine_info, machine_limits


@asynccontextmanager
async def lifespan(app: FastAPI):
    # import subprocess
    # import shutil
    # if not shutil.which("tesseract"):
    #     print("Installing tesseract")
    #     try:
    #         subprocess.run(["apt-get", "update", "-qq"], check=True)
    #         subprocess.run(["apt-get", "install", "-y", "-q", "tesseract-ocr", "tesseract-ocr-eng"], check=True)
    #         print("Tesseract Installed")
    #     except Exception as e:
    #         print(f"Tesseract installation failed: {e}")  # ✅ fixed: was missing f-string

    await connect_to_mongo()
    yield
    await close_mongo_connection()  # ✅ fixed: was missing ()


app = FastAPI(
    title="HARA Backend",
    description="Hazard Analysis and Risk Assessment",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(hara.router, prefix="/api/v1", tags=["hara"])
app.include_router(vehicle_info.router, prefix="/api/v1/vehicle-info", tags=["vehicle-info"])
app.include_router(hara_data.router, prefix="/api/v1/hara", tags=["hara-data"])
app.include_router(hara_mapping.router, prefix="/api/v1/hara", tags=["hara-mapping"])
app.include_router(
    risk_assessment_router.router,
    prefix="/api/v1/hara",
    tags=["Risk Assessments"],
)
app.include_router(acceptance_criteria.router,      prefix="/api/v1",      tags=["statistics"])
app.include_router(acceptance_criteria.hara_router, prefix="/api/v1/hara", tags=["acceptance-criteria"])
app.include_router(machine_info.router,   prefix="/api/v1/machine-info",   tags=["machine-info"])
app.include_router(machine_limits.router, prefix="/api/v1/machine-limits", tags=["machine-limits"])

@app.get("/")
async def root():
    return {"message": "HARA Backend is running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "HARA"}

# @app.get("/debug/tesseract")
# async def debug_tesseract():
#     import os
#     import pytesseract
#     paths_checked = {
#         path: os.path.exists(path)
#         for path in ["/usr/bin/tesseract", "/usr/local/bin/tesseract", "/app/.venv/bin/tesseract"]
#     }
#     try:
#         version = str(pytesseract.get_tesseract_version())
#     except Exception as e:
#         version = f"Error: {str(e)}"
#     return {"version": version, "paths": paths_checked}

# @app.get("/debug/system")
# async def debug_system():
#     import subprocess
#     import shutil

#     results = {}
#     results["apt"] = shutil.which("apt-get") is not None
#     results["apk"] = shutil.which("apk") is not None
#     results["yum"] = shutil.which("yum") is not None

#     try:
#         os_info = subprocess.run(["cat", "/etc/os-release"], capture_output=True, text=True)
#         results["os"] = os_info.stdout
#     except:
#         results["os"] = "unknown"

#     return results