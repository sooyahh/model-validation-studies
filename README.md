# Model Validation Studies

**How much does a result depend on the validation design?** Three studies in Python and R explore grouped cross-validation, paired errors on emergency calls, and sensitivity to the train/test split. The analyses grew out of my Big Data Analysis coursework at Ajou University.

**검증 자료를 어떻게 나누느냐에 따라 더 좋은 모형이 달라질까?** 보스턴 자료에서 행을 무작위로 나누면 스플라인이 20번 모두 앞섰다. 지역 특성 세 가지가 같은 행을 한꺼번에 검증하자 20번 중 2번만 앞섰다.

[![보스턴 자료의 20회 교차검증. 행 단위에서는 스플라인이 20회, 그룹 단위에서는 2회 더 낮은 평균제곱오차를 냈다.](extrapolation/split-comparison.png)](extrapolation/README.md)

같은 줄의 두 점은 같은 분할에서 얻은 평균제곱오차다. 왼쪽에 있는 점이 더 정확하다. 오른쪽 그림에서는 최대 132개 관측치가 한 그룹에 묶여 학습 범위도 바뀐다. 이 결과를 새로운 지역에서의 성능으로 일반화하기는 어렵다. [시드별 수치 보기](extrapolation/results/by_seed.csv)

## 세 가지 사례

| 분석 | 확인한 결과 | 해석할 때 주의할 점 |
|---|---|---|
| [01 · 회귀곡선과 외삽](extrapolation/README.md) · R | 행 단위 검증에서 9차 다항식의 제곱오차 중 **77.0%**가 거리 최댓값 한 점에 몰렸다(20회 중앙값). | 3차 다항식에서는 같은 점의 비중이 0.27%였다. 차수에 따라 외삽 오차가 크게 달라졌다. |
| [02 · 119 신고 음성의 역할 분류](speech/README.md) · Python | 발화 상한을 15초에서 3초로 줄이자 오분류가 **58건에서 85건**으로 늘었다. 같은 400통화의 두 역할을 짝지어 비교했다. | 미리 분리된 역할별 음성을 사용했다. 통화 시작 직후의 실시간 인식 성능은 알 수 없다. |
| [03 · 대학 지원자 수와 분할 민감도](college/README.md) · Python | 최소제곱 회귀의 시험 RMSE가 분할에 따라 **802~1,478명**이었다. 시험 대학 234곳 중 10곳이 제곱오차의 65.3%를 차지했다(20회 중앙값). | 같은 해의 합격·등록 인원을 포함해 원서 접수 전 예측에는 제약이 있다. |

아주대학교 2026년 2학기 빅데이터해석 개인 과제에서 출발했다. 음성 탐색과 분류 과제는 기말 프로젝트의 질문으로 묶었다. 결과를 다시 계산하면서 보스턴 자료의 그룹 기준에서 예측 대상을 뺐고, 대학 자료에서는 확장한 규제 강도 후보가 실제 평가에 반영되게 고쳤다. 각 사례에 원 분석과의 차이를 기록했다.

## 바로 확인하기

저장소 루트에서 Python 3.11 표준 라이브러리만으로 실행할 수 있다. 첫 명령은 119 통화 집계표에서 오분류율 차이와 95% 구간을 계산한다. 두 번째 명령은 세 사례의 공개 수치와 선택 기준을 검사한다.

```sh
python speech/compare.py
python -m unittest discover -s tests -v
```

### 자료부터 다시 분석하기

- **Boston** · R 4.5.1과 `MASS`, `splines`에서 확인했다. [분석 설명](extrapolation/README.md)
- **College** · Python 3.11 가상환경에서 아래 명령을 사용한다. `ISLP`는 데이터 로더만 필요해 추가 의존성 설치를 생략한다. [모형과 튜닝 기준](college/README.md)
- **119** · [원자료 재현 절차](speech/README.md#재현)는 AI-Hub 이용 권한이 있을 때 실행할 수 있다. 저장소에는 음성·전사·통화 식별자·개별 특징·개별 예측값을 포함하지 않았다.

```sh
Rscript --vanilla extrapolation/analysis.R
```

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps ISLP==0.6.0
python college/analysis.py
```

첫 그림은 [시드별 결과](extrapolation/results/by_seed.csv)와 [그림 생성 코드](extrapolation/plot.py)로 다시 그릴 수 있다. Matplotlib 3.11.0을 설치한 뒤 `python extrapolation/plot.py`를 실행한다.

## 이어서 검증할 질문

1. **어떤 그룹에서 회귀곡선의 순위가 바뀌었나?** 가장 큰 그룹을 검증한 폴드와 나머지 폴드에서 학습 거리 범위 안팎의 오차를 분리한다.
2. **녹음 조건을 맞춰도 역할 분류가 유지되나?** 별도 통화 표본에서 대역폭과 발화 길이를 맞춘 전후를 비교한다.
3. **지원 시점에 알 수 있는 변수만 쓰면 어떻게 달라지나?** 같은 분할에서 합격·등록 등 사후 변수를 빼고 평균절대오차와 RMSE를 함께 비교한다.
