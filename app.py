from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.dicom_service import load_dicom, normalize_for_display
from src.image_processing import apply_processing


st.set_page_config(page_title="Sunnybrook Cardiac PACS", layout="wide")
st.title("Sunnybrook Cardiac MRI PACS")
st.caption("교육용 cine MRI 조회·영상처리·AI segmentation 프로젝트")

with st.sidebar:
    st.header("케이스 입력")
    uploaded = st.file_uploader("DICOM 파일", type=["dcm", "dicom"])
    processing_method = st.selectbox(
        "영상처리 알고리즘",
        ["원본", "Median Filter", "Gaussian Filter", "CLAHE", "Canny Edge", "Otsu Threshold"],
    )

if uploaded is None:
    st.info("먼저 Sunnybrook DICOM 파일을 업로드하세요.")
    st.markdown("현재 준비된 기능: DICOM 로딩, 메타데이터 표시, 기본 영상처리 선택")
    st.stop()

temp_path = Path(st.session_state.get("uploaded_path", "data/uploaded.dcm"))
temp_path.parent.mkdir(parents=True, exist_ok=True)
temp_path.write_bytes(uploaded.getbuffer())

try:
    pixels, metadata = load_dicom(temp_path)
except Exception as exc:
    st.error(f"DICOM을 읽지 못했습니다: {exc}")
    st.stop()

display_image = normalize_for_display(pixels)
processed_image = apply_processing(display_image, processing_method)

st.subheader("DICOM 정보")
st.json(metadata)

left, right = st.columns(2)
with left:
    st.subheader("원본 프레임")
    st.image(display_image, clamp=True, use_container_width=True)
with right:
    st.subheader("처리 결과")
    st.image(processed_image, clamp=True, use_container_width=True)

st.caption("다음 단계: cine 프레임 선택, AI segmentation, ROI 분석, Firebase 연결")

