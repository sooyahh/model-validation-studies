# Model Validation Studies

**How much does a result depend on the validation design?** Three studies in Python and R examine grouped cross-validation, changes in audio processing, and the information available at prediction time. The analyses grew out of my Big Data Analysis coursework at Ajou University.

**검증 자료를 어떻게 나누느냐에 따라 더 좋은 모형이 달라질까?** 보스턴 자료에서 행을 무작위로 나누면 B-스플라인이 20번 모두 3차 다항식을 이겼다. 지역 특성이 같은 행을 한꺼번에 검증하자 [20번 중 2번만 앞섰다](extrapolation/baseline.md). 그 두 번에는 가장 큰 두 그룹이 같은 검증 폴드에 들어갔다.

[![같은 132행을 예측할 때 학습 자료에서 30행 그룹을 제외하면 짧은 거리에서 스플라인의 과대 예측이 줄어든다.](extrapolation/training-group.png)](extrapolation/README.md)

검은 점은 같은 132행의 거리 구간별 평균 농도다. 왼쪽에서는 두 번째로 큰 30행 그룹을 학습한 스플라인이 짧은 거리에서 농도를 크게 과대 예측한다. 오른쪽처럼 이 그룹을 빼면 스플라인의 평균제곱오차가 0.02078에서 0.01017로 줄었다. 같은 수의 행을 무작위로 뺀 999번에는 순위가 한 번도 바뀌지 않았다. [두 그룹의 영향을 분리한 실험과 중첩 교차검증](extrapolation/README.md)

## 세 가지 사례

| 분석 | 확인한 결과 | 해석할 때 주의할 점 |
|---|---|---|
| [01 · 비선형 회귀와 모형 순위 역전](extrapolation/README.md) · R | 추가 200회 분할에서 두 그룹을 함께 검증하면 **17회 모두 B-스플라인**, 따로 검증하면 **183회 모두 3차 다항식**이 앞섰다. | 같은 506행을 다시 나눴다. 세 가지 속성으로 묶은 그룹이 실제 행정구역과 일치하는지는 알 수 없다. |
| [02 · 119 원음에서 화자를 나누고 역할 판정하기](speech/diarization.md) · Python | 새 400통화에서 사전학습 모형으로 화자를 나누고 두 점수를 비교하자 발화 시간 기준 오류가 **37.66%에서 34.49%**로 줄었다. 음향 특징만으로 두 화자를 묶으면 45.71%에서 47.46%로 늘었다. | 대원과 신고자가 한 명씩이라고 가정했다. [정답 구간 실험](speech/README.md)과 달리 검출하지 못한 발화도 오류에 포함했다. |
| [03 · 대학 지원자 수와 정보 시점](college/README.md) · Python | 같은 해 합격·등록 인원을 빼면 20개 분할 모두 오차가 늘었다. 평균절대오차는 **650명에서 1,070명**, 평균 RMSE는 1,134명에서 1,820명으로 커졌다. | 원서 접수 전에 쓸 수 있는 정보를 가정해 6가지 조건을 비교했다. 변수별 공시일이 없어 실제 다음 연도의 예측력은 확인할 수 없다. |

아주대학교 2026년 2학기 빅데이터해석 개인 과제에서 출발했다. 음성 탐색과 분류 과제는 기말 프로젝트의 질문으로 묶었다. 결과를 다시 계산하면서 보스턴 자료의 그룹 기준에서 예측 대상을 뺐고, 대학 자료에서는 확장한 규제 강도 후보가 실제 평가에 반영되게 고쳤다. 각 사례에 원 분석과의 차이를 기록했다.

## 바로 확인하기

저장소 루트에서 Python 3.11 표준 라이브러리만으로 실행할 수 있다. 첫 명령은 기존 400통화의 집계표에서 오분류율 차이와 95% 구간을 계산한다. 두 번째 명령은 추가 실험을 포함한 세 사례의 공개 수치와 선택 기준을 검사한다.

```sh
python speech/compare.py
python -m unittest discover -s tests -v
```

### 자료부터 다시 분석하기

- **Boston** · R 4.5.1과 `MASS`, `splines`에서 확인했다. [분석 설명](extrapolation/README.md)
- **College** · Python 3.11 가상환경에서 아래 명령을 사용한다. `ISLP`는 데이터 로더만 필요해 추가 의존성 설치를 생략한다. [모형과 튜닝 기준](college/README.md)
- **119** · AI-Hub 이용 권한이 있으면 [자동 화자 분할](speech/diarization-methods.md#재현)과 [정답 구간을 사용한 비교](speech/README.md#재현)를 재현할 수 있다. 저장소에는 음성·전사·통화 식별자·개별 특징·개별 예측값을 포함하지 않았다.

```sh
Rscript --vanilla extrapolation/analysis.R
Rscript --vanilla extrapolation/mechanism.R
Rscript --vanilla extrapolation/nested.R
```

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps ISLP==0.6.0
python college/analysis.py
```

그림은 공개 집계표와 Matplotlib 3.11.0으로 생성했다. 회귀 그림은 [기초 분석](extrapolation/plot.py)과 [모형 선택](extrapolation/plot_study.py), 음성 그림은 [기초 비교](speech/plot.py), [점수 이동 및 입력 변화](speech/plot_study.py), [자동 화자 분할](speech/plot_diarization.py)에서 다시 그릴 수 있다.
