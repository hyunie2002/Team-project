# Sunnybrook Cardiac MRI PACS

Sunnybrook Cardiac Data를 활용한 교육용 웹 PACS 프로젝트입니다.

## 목표

- cine MRI 프레임 조회
- 영상처리 알고리즘 3종 이상 적용
- AI segmentation 모델 추론 결과 표시
- 좌심실 ROI 분석 및 Dice 평가
- 검토 메모와 분석 이력 저장
- Firebase Authentication, Cloud Firestore, JCloud 배포

## 실행 준비

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
uv run streamlit run app.py
```

## 폴더 구조

```text
sunnybrook_pacs/
├─ app.py
├─ requirements.txt
├─ .env.example
├─ data/
├─ models/
├─ src/
│  ├─ __init__.py
│  ├─ dicom_service.py
│  ├─ image_processing.py
│  ├─ ai_service.py
│  └─ firebase_service.py
└─ README.md
```

## 개발 순서

1. DICOM 한 장 읽기와 메타데이터 표시
2. cine 프레임 선택·재생
3. 영상처리 알고리즘 3종
4. AI 모델 추론과 마스크 오버레이
5. ROI 통계와 Dice 계산
6. Firebase 로그인·Firestore 저장
7. 테스트와 JCloud 배포

현재 `ai_service.py`와 `firebase_service.py`는 연결 지점만 준비되어 있습니다. 실제 모델과 Firebase 설정값을 확정한 뒤 구현합니다.

