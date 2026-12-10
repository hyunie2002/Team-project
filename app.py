from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

from src.contour_service import contour_to_mask, parse_contour_text
from src.dicom_service import load_dicom_bytes, normalize_for_display
from src.ai_service import class_mask, predict_segmentation
from src.firebase_auth import FirebaseAuthError, is_auth_configured, sign_in, sign_up
from src.firebase_service import is_configured, load_reviews, save_review
from src.image_processing import (
    apply_processing,
    dice_score,
    make_otsu_roi,
    mask_area_mm2,
    overlay_mask,
    roi_statistics,
)


st.set_page_config(page_title="Sunnybrook Cardiac PACS", layout="wide")


def render_login() -> None:
    st.title("Sunnybrook Cardiac MRI PACS")
    st.subheader("로그인")
    st.caption("Firebase Authentication으로 로그인하세요.")

    if not is_auth_configured():
        st.error("Firebase Web 설정이 없습니다.")
        st.code("FIREBASE_API_KEY=Firebase Console의 Web API 키")
        st.info(".env.local에 Firebase Web 설정을 저장한 뒤 앱을 다시 실행하세요.")
        st.stop()

    login_tab, signup_tab = st.tabs(["로그인", "회원가입"])
    with login_tab:
        with st.form("login_form"):
            email = st.text_input("이메일", key="login_email")
            password = st.text_input("비밀번호", type="password", key="login_password")
            submitted = st.form_submit_button("로그인", type="primary")
        if submitted:
            try:
                st.session_state["auth_user"] = sign_in(email, password)
                st.rerun()
            except FirebaseAuthError as exc:
                st.error(str(exc))

    with signup_tab:
        with st.form("signup_form"):
            new_email = st.text_input("이메일", key="signup_email")
            new_password = st.text_input("비밀번호(6자 이상)", type="password", key="signup_password")
            confirm_password = st.text_input("비밀번호 확인", type="password")
            submitted = st.form_submit_button("회원가입")
        if submitted:
            if new_password != confirm_password:
                st.error("비밀번호가 서로 다릅니다.")
            elif len(new_password) < 6:
                st.error("비밀번호는 6자 이상이어야 합니다.")
            else:
                try:
                    st.session_state["auth_user"] = sign_up(new_email, new_password)
                    st.success("회원가입이 완료되었습니다.")
                    st.rerun()
                except FirebaseAuthError as exc:
                    st.error(str(exc))


if "auth_user" not in st.session_state:
    render_login()
    st.stop()

st.title("Sunnybrook Cardiac MRI PACS")
st.caption("교육용 cine MRI 조회·영상처리·AI segmentation 프로젝트")

with st.sidebar:
    auth_user = st.session_state["auth_user"]
    st.caption(f"로그인: {auth_user.get('email', '사용자')}")
    if st.button("로그아웃"):
        st.session_state.pop("auth_user", None)
        st.rerun()
    st.header("케이스 입력")
    uploaded_files = st.file_uploader(
        "DICOM 파일(여러 프레임 선택 가능)",
        type=["dcm", "dicom"],
        accept_multiple_files=True,
        help="Sunnybrook의 TrainingDataDICOM 폴더에서 같은 케이스의 파일을 여러 개 선택하세요.",
    )
    processing_method = st.selectbox(
        "영상처리 알고리즘",
        ["원본", "Median Filter", "Gaussian Filter", "CLAHE", "Canny Edge", "Otsu Threshold"],
    )
    contour_file = st.file_uploader(
        "수동 윤곽선(선택)",
        type=["txt"],
        help="DICOM 파일과 이름이 맞는 Sunnybrook icontour/ocontour txt 파일을 선택하세요.",
    )
    run_ai = st.checkbox("AI segmentation 실행", help="처음 실행할 때 공개 모델 약 6.5MB를 다운로드합니다.")
    ai_class = st.selectbox(
        "AI 관심 구조",
        [(1, "좌심실 혈액풀"), (2, "좌심실 심근"), (3, "우심실 혈액풀")],
        format_func=lambda item: item[1],
    )

if not uploaded_files:
    st.info("먼저 Sunnybrook DICOM 파일을 업로드하세요.")
    st.markdown("같은 케이스의 DICOM 파일을 여러 개 올리면 프레임을 선택할 수 있습니다.")
    st.stop()

records: list[dict] = []
failed_files: list[str] = []
for uploaded in uploaded_files:
    try:
        pixels, metadata = load_dicom_bytes(uploaded.getvalue())
        metadata["filename"] = uploaded.name
        records.append({"pixels": pixels, "metadata": metadata})
    except Exception:
        failed_files.append(uploaded.name)

if not records:
    st.error("선택한 파일에서 읽을 수 있는 DICOM 영상을 찾지 못했습니다.")
    st.stop()

if failed_files:
    st.warning(f"읽지 못한 파일 {len(failed_files)}개: {', '.join(failed_files[:3])}")

records.sort(key=lambda item: (item["metadata"].get("instance_number", 0), item["metadata"]["filename"]))
if len(records) > 1:
    frame_index = st.sidebar.slider("cine 프레임", 1, len(records), 1) - 1
else:
    frame_index = 0

record = records[frame_index]
pixels = record["pixels"]
metadata = record["metadata"]

display_image = normalize_for_display(pixels)
processed_image = apply_processing(display_image, processing_method)

st.subheader("DICOM 정보")
info_left, info_mid, info_right = st.columns(3)
info_left.metric("선택 프레임", f"{frame_index + 1} / {len(records)}")
info_mid.metric("해상도", f"{display_image.shape[1]} × {display_image.shape[0]}")
info_right.metric("Modality", metadata.get("modality") or "-" )

left, right = st.columns(2)
with left:
    st.subheader("원본 프레임")
    st.image(display_image, clamp=True, use_container_width=True)
with right:
    st.subheader("처리 결과")
    st.image(processed_image, clamp=True, use_container_width=True)

with st.expander("DICOM 상세 정보"):
    st.json(metadata)

st.divider()
st.subheader("ROI 분석")
st.caption("현재 자동 ROI는 영상처리 기반 후보입니다. AI segmentation 연결 후 모델 결과로 교체합니다.")

if contour_file is not None:
    try:
        points = parse_contour_text(contour_file.getvalue())
        reference_mask = contour_to_mask(points, display_image.shape)
        roi_mask = reference_mask
        roi_source = "업로드한 Sunnybrook 수동 윤곽선"
    except Exception as exc:
        st.error(f"윤곽선을 읽지 못했습니다: {exc}")
        reference_mask = None
        roi_mask = make_otsu_roi(display_image)
        roi_source = "Otsu 기반 자동 후보"
else:
    reference_mask = None
    roi_mask = make_otsu_roi(display_image)
    roi_source = "Otsu 기반 자동 후보"

ai_prediction = None
if run_ai:
    with st.spinner("공개 심장 MRI segmentation 모델로 추론 중입니다..."):
        try:
            ai_prediction = predict_segmentation(display_image)
            roi_mask = class_mask(ai_prediction, ai_class[0])
            roi_source = f"AI 모델 · {ai_class[1]}"
        except Exception as exc:
            st.error(f"AI 추론에 실패했습니다: {exc}")
            st.info("모델 다운로드와 monai 설치가 필요합니다. 영상처리 ROI는 계속 사용할 수 있습니다.")

overlay = overlay_mask(display_image, roi_mask)
roi_col, stats_col = st.columns([1.7, 1])
with roi_col:
    st.image(overlay, caption=f"ROI 오버레이 · {roi_source}", use_container_width=True)
with stats_col:
    stats = roi_statistics(display_image, roi_mask)
    area = mask_area_mm2(roi_mask, metadata.get("pixel_spacing", []))
    st.metric("ROI 픽셀 수", f"{int(stats['pixel_count']):,}")
    st.metric("ROI 평균 밝기", f"{stats['mean']:.2f}")
    st.metric("ROI 표준편차", f"{stats['std']:.2f}")
    st.metric("ROI 면적", f"{area:.2f} mm²" if area is not None else "PixelSpacing 없음")

if ai_prediction is not None and reference_mask is not None:
    ai_mask = class_mask(ai_prediction, ai_class[0])
    score = dice_score(ai_mask, reference_mask)
    st.metric("AI와 수동 윤곽선 Dice", f"{score:.3f}")
    if score >= 0.7:
        st.success("현재 프레임에서 AI 결과와 수동 윤곽선의 겹침이 양호합니다.")
    else:
        st.warning("현재 프레임의 AI 결과와 수동 윤곽선 차이가 큽니다. 모델의 한계 사례로 기록할 수 있습니다.")

st.divider()
st.subheader("검토 기록")
case_id = metadata.get("study_uid") or metadata.get("patient_id") or metadata.get("filename", "unknown-case")
reviewer = st.text_input("검토자 ID", value=st.session_state["auth_user"].get("email", "student"))
note = st.text_area("검토 메모", placeholder="예: 좌심실 혈액풀 경계가 비교적 잘 검출됨")
if st.button("검토 기록 저장"):
    review = {
        "case_id": str(case_id),
        "filename": metadata.get("filename", ""),
        "frame": int(frame_index + 1),
        "reviewer": reviewer.strip() or "anonymous",
        "user_id": st.session_state["auth_user"].get("localId", ""),
        "note": note.strip(),
        "ai_structure": ai_class[1] if ai_prediction is not None else "AI 미실행",
        "dice": float(score) if ai_prediction is not None and reference_mask is not None else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    st.session_state.setdefault("local_reviews", []).insert(0, review)
    if save_review(review):
        st.success("Firestore에 검토 기록을 저장했습니다.")
    else:
        st.info("Firebase 설정 전이라 현재 화면 세션에만 저장했습니다. 배포 전에 Firebase 환경변수를 설정하세요.")

stored_reviews = []
if is_configured():
    try:
        stored_reviews = load_reviews(str(case_id))
    except Exception as exc:
        st.warning(f"Firestore 이력을 읽지 못했습니다: {exc}")
stored_reviews.extend(
    review for review in st.session_state.get("local_reviews", []) if review.get("case_id") == str(case_id)
)
if stored_reviews:
    st.dataframe(
        [
            {
                "시간": item.get("created_at", ""),
                "검토자": item.get("reviewer", ""),
                "프레임": item.get("frame", ""),
                "Dice": item.get("dice", ""),
                "메모": item.get("note", ""),
            }
            for item in stored_reviews
        ],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.caption("아직 저장된 검토 기록이 없습니다.")

st.caption("다음 단계: Firebase Authentication 설정과 JCloud 배포")

