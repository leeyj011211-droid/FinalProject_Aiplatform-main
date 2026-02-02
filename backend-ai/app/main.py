import os
import shutil
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse
from starlette.middleware.sessions import SessionMiddleware 
from fastapi.middleware.cors import CORSMiddleware 

# 기존 라우터 임포트 (로그인, 대시보드)
from app.routers import traffic, auth 

# 서비스 모듈 안전하게 임포트
try:
    from app.services.s3_service import s3_manager
    from app.services.ai_service import ai_manager
except ImportError:
    s3_manager = None
    ai_manager = None
    print("❌ [오류] 서비스 모듈(s3_service, ai_service)을 찾을 수 없습니다.")

app = FastAPI(title="AI 교통관제 시스템")

# 1. 세션 미들웨어 (카카오 로그인용)
app.add_middleware(SessionMiddleware, secret_key="your-secret-key-here")

# 2. CORS 설정 (프론트엔드 연동용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080", 
        "http://127.0.0.1:8080",
        "http://localhost:3000",   
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. 라우터 등록
app.include_router(traffic.router) 
app.include_router(auth.router)    

# 임시 파일 저장소
TEMP_DIR = "temp_videos"
os.makedirs(TEMP_DIR, exist_ok=True)

# 헬스 체크 엔드포인트
@app.get("/")
def read_root():
    ocr_status = "✅ 로드됨" if (ai_manager and ai_manager.lpr_system) else "❌ 로드 안됨"
    return {
        "status": "running", 
        "message": "AI 관제 시스템 가동 중", 
        "ocr_module": ocr_status
    }

# ★ 백그라운드 작업 함수 (리액트에 응답을 보낸 뒤에 실행됨)
def background_s3_upload(local_path: str, filename: str):
    if s3_manager:
        try:
            # 사용자가 원하던 'raspberrypi_video/' 폴더로 고정
            s3_key = f"raspberrypi_video/{filename}"
            print(f"☁️ [Background] S3 업로드 시작: {s3_key}")
            
            s3_manager.upload_file(local_path, s3_key)
            print(f"✅ [Background] S3 업로드 완료")
            
        except Exception as e:
            print(f"❌ [Background] S3 업로드 실패: {e}")
    
    # 업로드가 끝나면 로컬 파일 삭제 (서버 용량 관리)
    if os.path.exists(local_path):
        try:
            os.remove(local_path)
            print(f"🗑️ [Background] 임시 파일 삭제 완료: {filename}")
        except:
            pass

# ★ 분석 엔드포인트 (파일명 수정됨 & 백그라운드 적용됨)
# 파일 상단에 import 추가 (경로가 app/services/llm_service.py 라면)
from app.services.llm_service import get_llm_manager

@app.post("/api/analyze-video")
async def analyze_video_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    if ai_manager is None:
        return JSONResponse(content={"result": "AI 모듈 로드 실패", "plate": "Error"}, status_code=500)

    try:
        filename = file.filename
        file_path = os.path.join(TEMP_DIR, filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        print(f"📥 [Main] 영상 수신: {filename}")

        # 3. AI 분석 실행 (YOLO + TF)
        # result에는 'plate', 'result', 'time' 등의 정보가 들어있다고 가정합니다.
        print("🔄 AI 분석 엔진 가동 (YOLO + TF)...")
        result = ai_manager.analyze_local_video(file_path)
        
        # --- 🚀 [추가항목] LLM을 통한 진짜 신고 초안 생성 시작 ---
        print("🤖 LLM 신고 초안 생성 중...")
        try:
            llm = get_llm_manager()
            # AI에게 분석 결과를 넘겨 초안 작성을 시킵니다.
            ai_draft = llm.get_report_draft(f"위반항목: {result.get('result')}, 번호: {result.get('plate')}")
            
            # 중요: 터미널에만 찍지 말고, 반환할 딕셔너리에 담아야 합니다.
            result["ai_report"] = ai_draft 
            print(f"✅ 초안 생성 완료: {ai_draft[:20]}...") 
        except Exception as e:
            print(f"❌ LLM 초안 생성 실패: {e}")
            result["ai_report"] = "AI 초안 생성에 실패했습니다."
        # --- [추가항목 끝] ---

        # 4. S3 URL 생성
        if s3_manager:
            s3_key = f"raspberrypi_video/{filename}"
            result["video_url"] = s3_manager.get_presigned_url(s3_key)
        
        print(f"✅ [Main] 분석 완료, 결과 반환: {result}")

        background_tasks.add_task(background_s3_upload, file_path, filename)

        # 6. 결과 반환 (이제 result 안에 ai_report가 포함됨)
        return JSONResponse(content=result)

    except Exception as e:
        # (생략) 기존 에러 처리 로직 동일
        print(f"❌ [Main] 서버 에러: {str(e)}")
        # 에러 나면 파일 지우기
        if os.path.exists(file_path):
            os.remove(file_path)
            
        return JSONResponse(content={
            "result": "서버 오류",
            "plate": "Error",
            "description": str(e)
        }, status_code=500)