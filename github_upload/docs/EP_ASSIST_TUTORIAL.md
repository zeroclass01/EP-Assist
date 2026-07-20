# EP-Assist 실행 및 사용 안내

## 1. 실행

### 실행 전 확인

- Python 3.11 이상이 설치되어 있어야 한다: `python3 --version`
- `PROJECT_ROOT`는 `requirements.txt`, `app`, `models`, `examples`가 들어 있는 폴더이다.
- 제출용 ZIP을 그대로 풀었다면 `github_upload` 폴더가 `PROJECT_ROOT`이다.

### 가상환경 생성 및 패키지 설치

macOS/Linux:

```bash
PROJECT_ROOT="/Users/<사용자명>/Downloads/github_upload"
cd "$PROJECT_ROOT"
python3 -m venv "$PROJECT_ROOT/.venv"
"$PROJECT_ROOT/.venv/bin/python" -m pip install --upgrade pip
"$PROJECT_ROOT/.venv/bin/python" -m pip install -r "$PROJECT_ROOT/requirements.txt"
```

Windows PowerShell:

```powershell
$PROJECT_ROOT = "C:\Users\<사용자명>\Downloads\github_upload"
Set-Location $PROJECT_ROOT
py -3.11 -m venv "$PROJECT_ROOT\.venv"
& "$PROJECT_ROOT\.venv\Scripts\python.exe" -m pip install --upgrade pip
& "$PROJECT_ROOT\.venv\Scripts\python.exe" -m pip install -r "$PROJECT_ROOT\requirements.txt"
```

### 앱 시작

위에서 지정한 `PROJECT_ROOT` 값을 그대로 사용한다.

macOS/Linux:

```bash
"$PROJECT_ROOT/.venv/bin/python" -m streamlit run "$PROJECT_ROOT/app/app.py" \
  --server.address 127.0.0.1 \
  --server.port 8501 \
  --server.headless true
```

Windows PowerShell:

```powershell
& "$PROJECT_ROOT\.venv\Scripts\python.exe" -m streamlit run "$PROJECT_ROOT\app\app.py" `
  --server.address 127.0.0.1 `
  --server.port 8501 `
  --server.headless true
```

정상 실행 시 터미널에 `URL: http://127.0.0.1:8501`이 표시된다.

### 실행 확인

| 확인 | 방법 |
|---|---|
| 앱 접속 | 브라우저에서 `http://127.0.0.1:8501` 접속 |
| 서버 상태 | `http://127.0.0.1:8501/_stcore/health`에서 `ok` 확인 |
| 종료 | 실행한 터미널에서 `Ctrl+C` |
| 재실행 | `PROJECT_ROOT`를 지정한 후 앱 시작 명령만 다시 실행 |

예시 경로는 실제 압축 해제 위치로 바꿔야 한다. 포트가 사용 중이면 `--server.port 8502`로 변경한다. `ModuleNotFoundError`가 발생하면 해당 운영체제의 패키지 설치 명령을 다시 실행한다.

## 2. 파일 업로드

1. 왼쪽 `데이터 소스`에서 `파일 업로드`를 선택한다.
2. `검사정보 CSV`와 `곡선 데이터 NPZ`를 업로드한다.
3. 내장 시연 데이터와 동일한 환자 목록·필터에서 검사 회차를 선택한다.
4. 동일한 판독 워크스테이션에서 AI 결과, 기준값 판정, 현재·과거 SPEP, UPEP와 ISUB를 확인한다.

예제 파일:

```text
examples/upload_demo/virtual_patients_demo.csv
examples/upload_demo/virtual_curves_demo.npz
```

두 파일에는 가상환자 100명, 403회 검사의 종적 자료와 대표 5개 증례가 포함되어 있다.

## 2-1. 내장 시연 데이터

왼쪽 `데이터 소스`에서 `내장 시연 데이터`를 선택하면 가상환자 1,000명, 4,028회 검사의 환자 목록, 필터, 과거 검사 비교와 SPEP·UPEP·ISUB 화면을 바로 확인할 수 있다. 내장 시연자료의 원본 입력 파일은 `data/episodes.csv`와 `data/curves.npz`이며 업로드 시험에도 사용할 수 있다.

## 3. 입력 파일

| 업로드 | 표시 결과 |
|---|---|
| CSV만 | 저감마글로불린혈증, 단일뇨·24시간뇨 단백 증가, 선택성 단백뇨 |
| CSV + NPZ | 환자정보, 연관검사, AI 결과, SPEP·UPEP·ISUB |
| NPZ만 | 곡선 기반 결과; 환자정보와 연관검사는 미입력 처리 |

CSV 행과 NPZ 배열의 첫 번째 차원은 같은 검사 회차를 같은 순서로 나타내야 한다.

## 4. NPZ 규격

확장자는 `.npz`이며 `.ntz`가 아니다.

| 배열 | 형태 | 필수 여부 |
|---|---:|---|
| `spep` | `N × 300` | 필수 |
| `upep` | `N × 300` | 선택 |
| `serum_isub` | `N × 6 × 300` | 선택 |
| `urine_isub` | `N × 6 × 300` | 선택 |
| `urine_24h_isub` | `N × 6 × 300` | 선택 |
| `x` | `300` | 선택 |

ISUB 채널 순서: `ELP, IgG, IgA, IgM, Kappa, Lambda`

## 5. 결과 확인

1. 선택한 환자와 검사 회차가 맞는지 확인한다.
2. SPEP와 UPEP의 peak 위치 및 분획 변화를 확인한다.
3. ISUB에서 ELP와 각 면역 채널의 동일 위치 감산을 비교한다.
4. AI 예측확률과 기준값 기반 판정을 구분하여 확인한다.
5. 불확실성·저품질 곡선·ISUB 유효성 실패가 표시되면 자동 확정하지 않는다.

## 6. 주의사항

- 현재 결과는 가상환자 내부평가와 공개 SPEP 탐색평가이며 실제 임상 성능을 의미하지 않는다.
- ISUB 필요성, 혈청–요 불일치 및 daratumumab 완전 중첩은 자동 확정에 사용하지 않는다.
- 최종 추가검사 결정과 판독은 담당 전문가가 확정한다.
- 업로드 자료는 현재 Streamlit 세션에서 처리하며 프로젝트 데이터에 자동 저장하지 않는다.
