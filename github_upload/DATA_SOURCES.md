# Data sources and permitted use

## Synthetic data

이 저장소의 예제 환자명, 환자정보, 검사값과 전기영동 곡선은 모두 프로그램으로 생성한 가상자료다. 실제 기관 환자자료는 포함하지 않는다. 전체 synthetic 데이터는 용량과 공개 저장소의 명확성을 위해 포함하지 않으며 생성 코드만 제공한다.

## Public SPEP data

곡선 추출과 domain-shift 탐색에는 다음 공개자료를 사용하였다.

- Lee Nuri, *Dataset of deep learning based protein electrophoresis classification*, Harvard Dataverse, DOI: https://doi.org/10.7910/DVN/FG9NXZ
- Lee et al., *Deep learning-based classification of protein electrophoresis*, PLOS ONE, DOI: https://doi.org/10.1371/journal.pone.0273284

Harvard 원본 ZIP, densitogram과 gel 이미지는 이 저장소에 재배포하지 않는다. 다운로드 및 이용 전 Harvard Dataverse의 현재 메타데이터와 이용조건을 직접 확인해야 한다.

공개자료는 synthetic training dataset과 혼합하지 않고 실제와 synthetic 곡선 사이의 분포 차이와 broad SPEP class 성능을 탐색하는 데 사용하였다. 공개자료 전체의 집단분포를 개발 과정에서 확인했으므로 결과를 독립적인 임상 외부검증으로 표현하지 않는다.
