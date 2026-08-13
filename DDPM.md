## 1. 확산이란?

> **핵심: 원본 이미지에 노이즈를 단계적으로 추가하는 과정**

### 전체 흐름

```text
원본 이미지
→ 소량의 노이즈
→ 반복적인 노이즈 추가
→ 원본 정보 감소
→ 가우시안 노이즈
```

### 주요 상태

| 기호 | 의미 |
|---|---|
| $x_0$ | 깨끗한 원본 이미지 |
| $x_t$ | $t$단계의 노이즈 이미지 |
| $x_T$ | 거의 순수한 가우시안 노이즈 |

### 두 가지 과정

| 과정 | 방향 | 역할 | 학습 여부 |
|---|---|---|---|
| 정방향 과정 $q$ | $x_0\rightarrow x_T$ | 노이즈 추가 | 학습하지 않음 |
| 역방향 과정 $p_\theta$ | $x_T\rightarrow x_0$ | 노이즈 제거 | 신경망 학습 |

![논문 Figure 2의 정방향·역방향 과정](https://ar5iv.labs.arxiv.org/html/2006.11239/assets/pgm_diagram_xarrow_small.png)

**논문 Figure 2 — DDPM의 방향 그래프**

### Figure 2 읽는 방법

- 아래쪽 화살표: $q(x_t\mid x_{t-1})$
- 역할: 가우시안 노이즈 추가
- 위쪽 화살표: $p_\theta(x_{t-1}\mid x_t)$
- 역할: 가우시안 노이즈 제거
- 시작 상태: $x_0$
- 마지막 상태: $x_T$
- 학습 대상: $p_\theta$

### 마르코프 체인

- 현재 상태와 바로 이전 상태 사이의 관계
- 전체 과거 상태에 대한 직접 의존 없음
- 정방향: $x_{t-1}\rightarrow x_t$
- 역방향: $x_t\rightarrow x_{t-1}$

---

## 2. 정방향 과정

> **핵심: 기존 이미지 신호 감소 + 가우시안 노이즈 추가**

### 정방향 분포

$$q(x_t\mid x_{t-1})=\mathcal{N}\left(x_t;\sqrt{1-\beta_t}x_{t-1},\beta_t I\right)$$

### 실제 샘플링 식

$$x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I)$$

### 수식 구성

| 항 | 의미 |
|---|---|
| $x_{t-1}$ | 이전 단계 이미지 |
| $x_t$ | 현재 단계 이미지 |
| $\beta_t$ | 현재 단계의 노이즈 크기 |
| $\sqrt{1-\beta_t}x_{t-1}$ | 남아 있는 기존 신호 |
| $\sqrt{\beta_t}\epsilon$ | 새로 추가된 노이즈 |
| $\epsilon$ | 표준 가우시안 노이즈 |

### 한 단계의 동작

```text
이전 이미지 신호 감소
+
무작위 가우시안 노이즈 추가
=
다음 단계 이미지
```

### Variance schedule

> **노이즈 크기에 대한 사전 설정**

- 전체 단계: $T=1000$
- 시작값: $\beta_1=10^{-4}$
- 마지막 값: $\beta_T=0.02$
- 중간값: 선형 증가
- 학습 파라미터: 없음
- 설정 주체: 연구자

### 누적 신호 비율

$$\alpha_t=1-\beta_t,\qquad \bar{\alpha}_t=\prod_{s=1}^{t}\alpha_s$$

| 기호 | 의미 |
|---|---|
| $\alpha_t$ | 한 단계 후 남는 신호 비율 |
| $\bar{\alpha}_t$ | $x_0$부터 $x_t$까지 누적된 신호 비율 |
| $1-\bar{\alpha}_t$ | 누적된 노이즈 비율 |

### 임의 시점 직접 생성

$$\boxed{x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\epsilon}$$

### 수식 구성

| 항 | 의미 |
|---|---|
| $\sqrt{\bar{\alpha}_t}x_0$ | 남아 있는 원본 이미지 |
| $\sqrt{1-\bar{\alpha}_t}\epsilon$ | 누적된 가우시안 노이즈 |

### 시간에 따른 변화

| 시간 | 원본 신호 | 노이즈 |
|---|---:|---:|
| 작은 $t$ | 많음 | 적음 |
| 중간 $t$ | 감소 | 증가 |
| 큰 $t$ | 거의 없음 | 매우 많음 |
| $T$ | 거의 없음 | 거의 순수 노이즈 |

### 직접 생성의 장점

- $x_1,\ldots,x_{t-1}$ 계산 생략
- 1,000번의 순차 연산 생략
- 무작위 $t$의 학습 데이터 즉시 생성
- 학습 비용 감소
- 다양한 노이즈 수준 학습

---

## 3. 역방향 과정

> **핵심: 노이즈 이미지 $x_t$에서 더 깨끗한 $x_{t-1}$ 생성**

### 역방향 분포

$$p_\theta(x_{t-1}\mid x_t)=\mathcal{N}\left(x_{t-1};\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)\right)$$

### 모델 입력과 출력

| 구분 | 내용 |
|---|---|
| 입력 1 | 노이즈 이미지 $x_t$ |
| 입력 2 | 시간 단계 $t$ |
| 모델 | U-Net |
| 출력 | 노이즈 예측값 $\epsilon_\theta(x_t,t)$ |
| 최종 계산 | $x_{t-1}$의 확률분포 |

### 시간 $t$의 역할

| 시간 | 노이즈 수준 | 주요 복원 대상 |
|---|---|---|
| 작은 $t$ | 낮음 | 미세한 색과 질감 |
| 중간 $t$ | 중간 | 물체 형태와 부분 구조 |
| 큰 $t$ | 높음 | 전체 구도와 큰 윤곽 |

### 시간 정보 전달

- Sinusoidal position embedding
- Transformer 위치 임베딩과 유사한 방식
- U-Net에 시간 단계 제공
- 모든 시간 단계에서 동일한 모델 파라미터 사용

### 노이즈 예측

> **모델의 핵심 작업: 이미지 예측이 아닌 노이즈 예측**

| 값 | 의미 |
|---|---|
| $\epsilon$ | 실제로 추가된 노이즈 |
| $\epsilon_\theta(x_t,t)$ | 신경망이 예측한 노이즈 |
| $\theta$ | 학습 가능한 신경망 파라미터 |

### 역방향 평균

$$\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t,t)\right)$$

### 직관적 구조

```text
현재 노이즈 이미지
- 예측한 노이즈
+ 단계별 크기 보정
= 한 단계 더 깨끗한 이미지
```

### 역방향 샘플링

$$x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t,t)\right)+\sigma_t z$$

### 샘플링 구성

| 항 | 역할 |
|---|---|
| $x_t$ | 현재 노이즈 이미지 |
| $\epsilon_\theta(x_t,t)$ | 예측된 노이즈 |
| $\alpha_t,\beta_t,\bar{\alpha}_t$ | 단계별 크기 보정 |
| $\sigma_t$ | 무작위성의 크기 |
| $z$ | 새롭게 추가되는 가우시안 노이즈 |

### $z$의 설정

- $t>1$: $z\sim\mathcal{N}(0,I)$
- $t=1$: $z=0$
- 목적: 다양한 이미지 생성
- 마지막 단계: 추가 노이즈 없이 최종 이미지 출력

### 역방향 과정의 세 요소

1. 예측 노이즈 제거
2. 단계별 크기 보정
3. 확률적 노이즈 추가

---

## 4. 학습 방식

> **핵심: 실제 노이즈와 예측 노이즈 사이의 MSE 최소화**

### 학습 흐름

```text
원본 이미지 선택
→ 시간 단계 선택
→ 가우시안 노이즈 생성
→ 노이즈 이미지 생성
→ U-Net 노이즈 예측
→ MSE 계산
→ 모델 파라미터 업데이트
```

### 단계별 구성

| 단계 | 작업 |
|---:|---|
| 1 | 데이터셋에서 $x_0$ 선택 |
| 2 | $t\sim\mathrm{Uniform}(\{1,\ldots,T\})$ |
| 3 | $\epsilon\sim\mathcal{N}(0,I)$ |
| 4 | 정방향 공식으로 $x_t$ 생성 |
| 5 | U-Net에 $x_t,t$ 입력 |
| 6 | $\epsilon_\theta(x_t,t)$ 예측 |
| 7 | 실제 노이즈와 예측 노이즈의 MSE 계산 |
| 8 | 경사하강법으로 $\theta$ 업데이트 |

### 단순화된 목적함수

$$\boxed{L_{\mathrm{simple}}(\theta)=\mathbb{E}_{t,x_0,\epsilon}\left[\left\|\epsilon-\epsilon_\theta\left(\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon,t\right)\right\|^2\right]}$$

### 목적함수 구성

| 요소 | 의미 |
|---|---|
| $x_0$ | 원본 이미지 |
| $t$ | 무작위 시간 단계 |
| $\epsilon$ | 실제 가우시안 노이즈 |
| $x_t$ | 노이즈가 추가된 이미지 |
| $\epsilon_\theta(x_t,t)$ | 예측한 노이즈 |
| $\|\epsilon-\epsilon_\theta\|^2$ | 노이즈 예측 오차 |

### 의사코드

```python
x0 = sample_image()
t = sample_uniform(1, T)
epsilon = sample_gaussian_noise()

xt = (
    sqrt(alpha_bar[t]) * x0
    + sqrt(1 - alpha_bar[t]) * epsilon
)

predicted_noise = model(xt, t)
loss = mse(epsilon, predicted_noise)
```

### MSE 사용의 장점

- 명확한 정답 $\epsilon$
- 단순한 목적함수
- 쉬운 구현
- 안정적인 학습
- 다양한 노이즈 수준 학습
- 높은 생성 품질

### 이론적 배경

- 변분 추론
- 변분 하한
- 가중된 노이즈 예측 오차
- Denoising score matching
- 가중치 제거: $L_{\mathrm{simple}}$
- 논문 실험 결과: 생성 품질 향상

---

## 5. 이미지 생성 방식

> **핵심: 순수한 노이즈에서 시작하는 반복적 디노이징**

### 생성 흐름

```text
순수한 가우시안 노이즈
→ 전체 색과 구도
→ 거친 물체 형태
→ 세부 구조
→ 완성 이미지
```

### 생성 단계

| 단계 | 작업 |
|---:|---|
| 1 | $x_T\sim\mathcal{N}(0,I)$ 생성 |
| 2 | 현재 노이즈 $\epsilon_\theta(x_t,t)$ 예측 |
| 3 | 역방향 공식으로 $x_{t-1}$ 샘플링 |
| 4 | $t=T,T-1,\ldots,1$ 반복 |
| 5 | 최종 이미지 $x_0$ 출력 |

### 학습과 생성 비교

| 구분 | 학습 | 생성 |
|---|---|---|
| 시작점 | 원본 이미지 $x_0$ | 순수 노이즈 $x_T$ |
| 시간 방향 | 임의의 $t$ | $T\rightarrow1$ |
| 원본 이미지 | 필요 | 불필요 |
| 모델 역할 | 노이즈 예측 학습 | 노이즈 반복 제거 |
| 결과 | 학습된 파라미터 | 새로운 이미지 |

![논문 Figure 6의 점진적 생성](https://ar5iv.labs.arxiv.org/html/2006.11239/assets/images/cifar10_eps-fixedlarge-mse_20_progressive.jpg)

**논문 Figure 6 — CIFAR-10의 점진적 생성 과정**

### 그림의 진행 방향

- 왼쪽: 생성 초기
- 오른쪽: 생성 후기

### 단계별 시각 정보

| 생성 시점 | 주요 정보 |
|---|---|
| 초기 | 넓은 색 영역, 전체 구도 |
| 중기 | 물체 위치, 거친 윤곽 |
| 후기 | 경계, 부분 구조 |
| 마지막 | 질감, 작은 세부 정보 |

### 핵심 관찰

- 큰 규모의 특징 우선 생성
- 세부 정보 후반 생성
- 이미지 전체의 동시 수정
- 한 번에 완성 이미지 생성 아님
- 반복적 디노이징

---

## 6. Score matching과의 관계

> **핵심: 실제 데이터가 많은 방향에 대한 학습**

### Score 정의

$$\nabla_x\log p(x)$$

### Score의 의미

- 로그 확률밀도의 기울기
- 데이터 확률이 증가하는 방향
- 현재 위치에서 자연스러운 데이터로 향하는 방향
- 데이터 분포의 구조에 대한 정보

### 노이즈 예측과 Score 예측

| 노이즈 예측 | Score 예측 |
|---|---|
| 이미지에 포함된 노이즈 추정 | 확률밀도가 증가하는 방향 추정 |
| $\epsilon_\theta(x_t,t)$ | $\nabla_x\log p_t(x)$ |
| 노이즈 제거 방향 제공 | 데이터 영역으로 이동하는 방향 제공 |
| 시간별 크기 보정 필요 | 노이즈 수준별 크기 차이 존재 |

### DDPM과의 연결

- 여러 시간 단계 $t$
- 여러 노이즈 수준
- 각 수준의 노이즈 예측
- 각 수준의 Score 학습과 대응
- 학습: Denoising score matching
- 생성: Annealed Langevin dynamics와 유사

### 전체 연결 구조

```text
가우시안 노이즈 추가
→ 노이즈 예측 학습
→ Score와 대응
→ 데이터 확률이 높은 방향 추정
→ 반복적 역방향 샘플링
→ 새로운 이미지 생성
```

---
