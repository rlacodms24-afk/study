## 1. 확산이란?

확산은 본래 입자나 물질이 시간이 지나면서 퍼지는 현상을 가리킨다. DDPM은 이 아이디어를 이미지에 적용한다.

1. 깨끗한 원본 이미지 $x_0$에서 시작한다.
2. 여러 단계에 걸쳐 작은 가우시안 노이즈를 계속 더한다.
3. 마지막 $x_T$에서는 원본 정보를 거의 찾을 수 없는 표준 가우시안 노이즈가 된다.

정방향 확산은 이미지 정보를 단계적으로 버리는 과정이고, 역방향 과정은 그 정보를 단계적으로 복원하는 생성 과정이다.

![논문 Figure 2의 정방향·역방향 과정](https://ar5iv.labs.arxiv.org/html/2006.11239/assets/pgm_diagram_xarrow_small.png)

**논문 Figure 2 — DDPM의 방향 그래프**

- 아래쪽 화살표 $q(x_t\mid x_{t-1})$는 원본에 노이즈를 더하는 **정방향 과정**이다.
- 위쪽 화살표 $p_\theta(x_{t-1}\mid x_t)$는 노이즈를 제거하는 **역방향 과정**이다.
- $x_0$는 깨끗한 데이터이고 $x_T$는 거의 순수한 노이즈다.
- 정방향 과정 $q$는 사람이 고정한다. 학습되는 것은 역방향 과정 $p_\theta$다.

Figure 2에는 실제 이미지가 아니라 확률변수 사이의 관계가 표시되어 있다. 각 상태는 바로 이전 상태에만 의존하므로 두 과정 모두 **마르코프 체인**이다.

---

## 2. 정방향 과정: 이미지를 망가뜨리기

각 단계에서 이전 이미지에 소량의 가우시안 노이즈를 더한다.

$$
q(x_t\mid x_{t-1})
=
\mathcal N\!\left(x_t;\sqrt{1-\beta_t}x_{t-1},\beta_t I\right)
$$

이를 실제 샘플링 형태로 쓰면 다음과 같다.

$$
x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I)
$$

$\beta_t$는 $t$번째 단계에서 추가하는 노이즈의 양이다. 기존 신호를 조금 줄이고 그 자리를 무작위 노이즈로 채운다고 이해하면 된다.

### 정방향 과정은 학습하지 않는다

노이즈를 얼마나 넣을지는 사람이 정한 **variance schedule** $\beta_1,\ldots,\beta_T$가 결정한다. 논문의 실험에서는 다음 설정을 사용했다.

- 전체 단계: $T=1000$
- $\beta_1=10^{-4}$
- $\beta_T=0.02$
- 그 사이의 값은 선형적으로 증가

### 원하는 시점의 이미지를 한 번에 만들 수 있다

다음과 같이 정의하자.

$$
\alpha_t=1-\beta_t,
\qquad
\bar\alpha_t=\prod_{s=1}^{t}\alpha_s
$$

그러면 $x_0\rightarrow x_1\rightarrow\cdots\rightarrow x_t$를 모두 계산하지 않아도 원본에서 임의 시점의 $x_t$를 바로 만들 수 있다.

$$
\boxed{
x_t=\sqrt{\bar\alpha_t}\,x_0+
\sqrt{1-\bar\alpha_t}\,\epsilon
}
$$

이 식에서

- $\sqrt{\bar\alpha_t}x_0$는 남아 있는 원본 신호,
- $\sqrt{1-\bar\alpha_t}\epsilon$은 추가된 노이즈다.

$t$가 커질수록 첫 번째 항은 작아지고 두 번째 항은 커진다. 이 공식 덕분에 학습할 때 1,000단계를 전부 실행할 필요 없이 무작위 시점 하나를 곧바로 만들 수 있다.

---

## 3. 역방향 과정: 노이즈에서 이미지 만들기

모델이 학습해야 하는 분포는 다음과 같다.

$$
p_\theta(x_{t-1}\mid x_t)
=
\mathcal N\!\left(
x_{t-1};\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)
\right)
$$

모델은 노이즈가 섞인 이미지 $x_t$와 현재 시간 $t$를 입력받아 한 단계 전 상태 $x_{t-1}$로 가기 위한 분포를 계산한다.

### 왜 시간 $t$도 입력하는가?

노이즈가 조금 들어간 이미지를 다듬는 일과 거의 순수한 노이즈에서 전체 구조를 찾는 일은 서로 다르다.

- 작은 $t$: 미세한 색과 질감을 복원한다.
- 중간 $t$: 물체의 형태와 부분 구조를 복원한다.
- 큰 $t$: 전체 구도와 큰 윤곽을 찾아야 한다.

논문은 Transformer의 sinusoidal position embedding과 같은 방식으로 시간 정보를 U-Net에 전달한다.

### 모델은 이미지를 직접 예측하지 않고 노이즈를 예측한다

역방향 평균 $\mu_\theta$나 깨끗한 이미지 $x_0$를 직접 예측할 수도 있다. 하지만 저자들은 신경망 $\epsilon_\theta(x_t,t)$가 실제로 추가한 노이즈 $\epsilon$을 예측하도록 매개변수화했다.

$$
\mu_\theta(x_t,t)
=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t-
\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
\epsilon_\theta(x_t,t)
\right)
$$

직관적으로는 현재 이미지에서 예측한 노이즈를 빼는 식이다. 다만 실제 식에는 각 시점의 신호 대 잡음 비율을 맞추기 위한 계수가 들어간다.

샘플링할 때는 다음과 같이 작은 무작위성도 추가한다.

$$
x_{t-1}
=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t-
\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
\epsilon_\theta(x_t,t)
\right)
+\sigma_t z
$$

여기서 $z\sim\mathcal N(0,I)$이며 마지막 단계에서는 $z=0$으로 둔다. 따라서 “예측한 노이즈를 뺀다”는 설명은 좋은 직관이지만, 정확한 알고리즘에는 단계별 크기 보정과 확률적 샘플링이 포함된다.

---

## 4. 학습 방식

한 번의 학습은 다음 순서로 진행된다.

1. 데이터셋에서 원본 이미지 $x_0$를 고른다.
2. $1$부터 $T$ 사이에서 시간 $t$를 균등하게 고른다.
3. 가우시안 노이즈 $\epsilon$을 샘플링한다.
4. 닫힌 형태의 정방향 공식으로 $x_t$를 바로 만든다.
5. U-Net에 $x_t$와 $t$를 입력한다.
6. U-Net이 노이즈 $\epsilon_\theta(x_t,t)$를 예측한다.
7. 실제 노이즈와 예측 노이즈의 평균제곱오차를 줄인다.

논문의 단순화된 목적함수는 다음과 같다.

$$
\boxed{
L_{\mathrm{simple}}(\theta)
=
\mathbb E_{t,x_0,\epsilon}
\left[
\left\|
\epsilon-
\epsilon_\theta\!\left(
\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\epsilon,
t
\right)
\right\|^2
\right]
}
$$

의사코드로 줄이면 다음과 같다.

```python
x0 = sample_image()
t = sample_uniform(1, T)
epsilon = sample_gaussian_noise()

xt = sqrt(alpha_bar[t]) * x0 \
   + sqrt(1 - alpha_bar[t]) * epsilon

predicted_noise = model(xt, t)
loss = mse(epsilon, predicted_noise)
```

### 왜 단순한 MSE가 중요한가?

원래 확산 모델은 데이터의 로그 가능도에 대한 변분 상한을 최소화하는 확률 모델이다. 논문은 이 목적함수를 전개하면 가중된 노이즈 예측 오차가 된다는 사실을 보인다. 그런데 저자들은 그 가중치를 제거한 $L_{\mathrm{simple}}$이 구현하기도 쉽고 생성 품질도 더 좋다는 것을 실험으로 확인했다.

즉, 이 손실은 근거 없이 선택한 요령이 아니라 **변분 추론과 denoising score matching의 연결에서 나온 단순화**다.

---

## 5. 이미지 생성 방식

학습이 끝난 뒤에는 원본 이미지가 필요 없다.

1. 표준 가우시안 노이즈 $x_T\sim\mathcal N(0,I)$를 만든다.
2. 모델이 $x_T$에 포함된 노이즈를 예측한다.
3. 역방향 공식으로 $x_{T-1}$을 샘플링한다.
4. $t=T,T-1,\ldots,1$ 순서로 반복한다.
5. 최종 이미지 $x_0$를 얻는다.

![논문 Figure 6의 점진적 생성](https://ar5iv.labs.arxiv.org/html/2006.11239/assets/images/cifar10_eps-fixedlarge-mse_20_progressive.jpg)

**논문 Figure 6 — CIFAR-10의 점진적 생성 과정. 시간은 왼쪽에서 오른쪽으로 흐른다.**

그림을 보면 처음부터 완성된 사물이 등장하는 것이 아니다. 먼저 넓은 색 영역과 전체 윤곽이 정해지고, 뒤로 갈수록 물체의 경계와 작은 질감이 생긴다. 논문은 이를 **큰 규모의 특징이 먼저 나타나고 세부 정보가 나중에 나타난다**고 설명한다.

따라서 생성 흐름은 다음처럼 이해할 수 있다.

> 노이즈 → 전체 구도와 색 → 거친 물체 형태 → 세부 구조 → 완성 이미지

---

## 6. Score matching과의 관계

여기서 score는 평가 점수가 아니라 데이터 로그 확률밀도의 기울기다.

$$
\nabla_x\log p(x)
$$

이는 현재 위치에서 **어느 방향으로 움직여야 실제 데이터가 많이 존재하는 영역으로 갈 수 있는지** 알려주는 벡터라고 생각할 수 있다.

가우시안 노이즈가 섞인 데이터에서는 노이즈 $\epsilon$을 예측하는 일과 score를 예측하는 일이 시점별 스케일 차이를 제외하면 서로 대응한다. 그래서 DDPM의 학습은 여러 노이즈 크기에서 수행하는 denoising score matching으로 해석할 수 있고, 역방향 샘플링은 annealed Langevin dynamics와 유사하게 볼 수 있다.

---
