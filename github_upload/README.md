# EP-Assist

EP-Assist는 SPEP, UPEP 및 ISUB 곡선과 연관검사를 한 화면에서 확인하는 전기영동 판독지원 프로토타입이다. 제출용 저장소에는 실제 환자자료가 포함되어 있지 않으며, 내장 시연자료와 업로드 예제는 모두 가상으로 생성하였다.

현재 결과는 synthetic 내부 기술검증과 공개 SPEP 자료를 이용한 탐색평가로서 실제 임상 성능을 의미하지 않는다. 진단, 결과보고 또는 LIS 자동 전송에 사용할 수 없다.

## 빠른 실행

Python 3.11 이상 환경에서 압축을 푼 폴더의 실제 경로를 지정해 실행한다.

```bash
PROJECT_ROOT="/Users/<사용자명>/Downloads/github_upload"
python3 -m venv "$PROJECT_ROOT/.venv"
"$PROJECT_ROOT/.venv/bin/python" -m pip install -r "$PROJECT_ROOT/requirements.txt"
"$PROJECT_ROOT/.venv/bin/python" -m streamlit run "$PROJECT_ROOT/app/app.py" \
  --server.address 127.0.0.1 \
  --server.port 8501 \
  --server.headless true
```

브라우저에서 `http://127.0.0.1:8501`로 접속한다. 서버 상태는 `http://127.0.0.1:8501/_stcore/health`에서 확인할 수 있다.

## 예제 업로드

앱은 파일 업로드 화면으로 시작한다. 왼쪽 `데이터 소스`에서 `내장 시연 데이터`를 선택하면 가상환자 1,000명, 4,028회 검사의 환자 목록·필터·종적 비교·SPEP/UPEP/ISUB·판독지원 화면을 바로 확인할 수 있다.

다음 두 파일을 함께 업로드하면 가상환자 100명, 403회 검사의 업로드 분석과 종적 비교를 확인할 수 있다. 기존 대표 5개 증례도 이 자료에 포함되어 있다.

업로드가 완료되면 별도 간이 화면이 아니라 내장 시연 데이터와 동일한 환자 목록, 필터, 판독 워크스테이션과 LIS 상태 기록 화면으로 전환된다.

- `examples/upload_demo/virtual_patients_demo.csv`
- `examples/upload_demo/virtual_curves_demo.npz`

내장 시연 데이터의 검사정보와 곡선 파일은 각각 `data/episodes.csv`, `data/curves.npz`이며, CSV와 NPZ 업로드 시험에도 사용할 수 있다.

CSV만 업로드하면 기준값 기반 규칙 결과를 확인할 수 있다. NPZ만 업로드하면 곡선 중심 분석을 수행하며 환자정보와 연관검사는 미입력으로 처리한다.

## 저장소 구성

- `app/`: Streamlit 애플리케이션
- `scripts/`: 데이터 생성, ISUB 검증, 학습 및 평가 코드
- `models/`: 업로드 분석 실행에 필요한 제출용 모델
- `data/`: 가상환자 1,000명, 4,028회 검사의 내장 시연자료
- `examples/`: 가상환자 100명, 403회 검사의 업로드 예제
- `tests/`: ISUB 감산 정량 단위검사
- `results/`: 선별된 성능·안전성·업무영향 결과
- `docs/`: 실행법과 업로드 튜토리얼

전체 개발자료 5,000명 중 제출 시연용 1,000명의 환자 단위 부분집합만 포함한다. 공개 Harvard 원본 이미지는 포함하지 않는다. 전체 가상자료는 `scripts/generate_submission_dataset.py`로 재생성할 수 있으며 공개자료의 출처와 제한은 `DATA_SOURCES.md`에 기록하였다.

## 주요 제한

- ISUB 필요성, 혈청–요 불일치 및 daratumumab 완전 중첩을 자동 확정하지 않는다.
- 공개자료에는 UPEP, ISUB, daratumumab 및 longitudinal label이 없어 해당 기능의 공개자료 평가는 불가능하다.
- 실제 임상 적용 전 모델 고정 후 비식별 후향적 검증, shadow mode와 다기관 검증이 필요하다.

자세한 사용법은 `docs/EP_ASSIST_TUTORIAL.md`를 참조한다.
