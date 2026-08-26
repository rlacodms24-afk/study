# DDPM 식 (4), 식 (5)

# 식 (4)

식 (4)는 원본 데이터 $x_0$에서 원하는 시점의 $x_t$를 한 번에 만드는 공식이다.

## 정방향 한 단계

정방향 한 단계의 분포는 다음과 같다.

$$q(x_t\mid x_{t-1})=\mathcal N\!\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_tI\right)$$

실제 샘플링 식은 다음과 같다.

$$x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon_t$$

$x_t$를 만들려면 기존 신호를 조금 줄이고 새로운 노이즈를 추가해야 한다.

## $\alpha_t$의 정의

식 (4)에서는 이 과정을 간단하게 표현하기 위해 다음을 정의한다.

$$\boxed{\alpha_t:=1-\beta_t}$$

이를 샘플링 식에 대입하면 다음과 같다.

$$x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t$$

- $\alpha_t$: 기존 신호를 얼마나 유지할지
- $1-\alpha_t=\beta_t$: 새로운 노이즈를 얼마나 넣을지

## $\bar\alpha_t$의 정의

논문에서는 다음 식도 정의한다.

$$\boxed{\bar\alpha_t:=\prod_{s=1}^{t}\alpha_s}$$

이를 풀어 쓰면 다음과 같다.

$$\bar\alpha_t=\alpha_1\alpha_2\cdots\alpha_t$$

$\bar\alpha_t$의 bar는 1단계부터 $t$단계까지 누적된 값이라는 뜻이다.

## 식 (4)

$$\boxed{q(x_t\mid x_0)=\mathcal N\!\left(x_t;\sqrt{\bar\alpha_t}\,x_0,(1-\bar\alpha_t)I\right)}$$

원본 $x_0$가 주어졌을 때 $x_t$는 평균이 $\sqrt{\bar\alpha_t}x_0$이고, 공분산이 $(1-\bar\alpha_t)I$인 가우시안 분포를 따른다.

실제 샘플링 식으로 바꾸면 다음과 같다.

$$\boxed{x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon}$$

## $\bar\alpha_t$가 누적된 값이 되는 이유

1단계 샘플링 식은 다음과 같다.

$$x_1=\sqrt{\alpha_1}x_0+\sqrt{1-\alpha_1}\,\epsilon_1$$

여기서 원본 신호는 $\sqrt{\alpha_1}x_0$이다.

2단계 식은 다음과 같다.

$$x_2=\sqrt{\alpha_2}x_1+\sqrt{1-\alpha_2}\,\epsilon_2$$

여기에 $x_1$을 대입하면 다음과 같다.

$$x_2=\sqrt{\alpha_2}\left(\sqrt{\alpha_1}x_0+\sqrt{1-\alpha_1}\,\epsilon_1\right)+\sqrt{1-\alpha_2}\,\epsilon_2$$

괄호를 풀면 다음과 같다.

$$x_2=\sqrt{\alpha_1\alpha_2}x_0+\sqrt{\alpha_2(1-\alpha_1)}\,\epsilon_1+\sqrt{1-\alpha_2}\,\epsilon_2$$

원본 $x_0$ 앞의 계수는 다음과 같다.

$$\sqrt{\alpha_1\alpha_2}$$

따라서 2단계까지 누적된 신호는 다음과 같다.

$$\bar\alpha_2=\alpha_1\alpha_2$$

이를 $t$단계까지 반복하면 다음과 같다.

$$\bar\alpha_t=\alpha_1\alpha_2\cdots\alpha_t$$

## 식 (4)를 사용하는 이유

식 (4)가 없다면 $x_t$를 만들기 위해 다음 과정을 모두 순서대로 계산해야 한다.

$$x_0\rightarrow x_1\rightarrow x_2\rightarrow\cdots\rightarrow x_t$$

식 (4)를 이용하면 다음 식을 한 번만 계산하여 $x_t$를 만들 수 있다.

$$x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$$

---

# 식 (5)

식 (5)는 식 (3)의 전체 손실을 단계별 손실로 분해한 공식이다.

$$\boxed{\mathbb E_q\!\left[\underbrace{D_{\mathrm{KL}}\!\left(q(x_T\mid x_0)\parallel p(x_T)\right)}_{L_T}+\sum_{t>1}\underbrace{D_{\mathrm{KL}}\!\left(q(x_{t-1}\mid x_t,x_0)\parallel p_\theta(x_{t-1}\mid x_t)\right)}_{L_{t-1}}-\underbrace{\log p_\theta(x_0\mid x_1)}_{L_0}\right]}$$

전체 손실을 세 종류로 나눈 것이다.

$$\boxed{L=L_T+\sum_{t>1}L_{t-1}+L_0}$$

- $L_T$: 마지막 노이즈 상태 검사
- $L_{t-1}$: 중간 단계의 노이즈 제거 능력 검사
- $L_0$: 마지막 원본 복원 능력 검사

## KL divergence

$$D_{\mathrm{KL}}(q\parallel p)$$

KL divergence는 두 확률분포 $q$와 $p$가 얼마나 다른지 측정하는 값이다.

- 두 분포가 같음 → KL $=0$
- 두 분포가 다름 → KL $>0$
- 많이 다름 → KL이 큼

따라서 KL을 최소화한다는 것은 $p$가 $q$와 비슷해지게 만든다는 뜻이다.

순서도 중요하다.

$$D_{\mathrm{KL}}(q\parallel p)$$

- $q$: 기준이 되는 분포
- $p$: $q$를 따라가야 하는 분포

## 첫 번째 항 $L_T$

$$L_T=D_{\mathrm{KL}}\!\left(q(x_T\mid x_0)\parallel p(x_T)\right)$$

정방향 과정의 마지막 $x_T$가 이미지를 생성할 때 시작하는 순수 가우시안 노이즈 분포와 비슷한지 확인한다.

$$q(x_T\mid x_0)\approx p(x_T)$$

이면 다음과 같다.

$$L_T\approx0$$

## 두 번째 항 $L_{t-1}$

$$L_{t-1}=D_{\mathrm{KL}}\!\left(q(x_{t-1}\mid x_t,x_0)\parallel p_\theta(x_{t-1}\mid x_t)\right)$$

이 항은 역방향 모델을 학습시키는 핵심이며, 두 분포를 비교한다.

### $q(x_{t-1}\mid x_t,x_0)$의 의미

현재 노이즈 상태 $x_t$와 원본 이미지 $x_0$를 모두 알고 있을 때 바로 이전 상태 $x_{t-1}$의 분포이다.

### $p_\theta(x_{t-1}\mid x_t)$의 의미

모델이 $x_t$만 보고 예측한 $x_{t-1}$의 분포이다.

$$D_{\mathrm{KL}}\!\left(\underbrace{q(x_{t-1}\mid x_t,x_0)}_{\text{정답}}\parallel\underbrace{p_\theta(x_{t-1}\mid x_t)}_{\text{모델 예측}}\right)$$

이 값을 작게 만드는 것이 중간 항이 하는 일이다. 즉, 다음 관계가 되도록 학습한다.

$$p_\theta(x_{t-1}\mid x_t)\approx q(x_{t-1}\mid x_t,x_0)$$

이를 모든 $t>1$ 단계에 대해 학습하기 때문에 다음과 같이 표현한다.

$$\sum_{t>1}L_{t-1}$$

## 세 번째 항 $L_0$

$$L_0=-\log p_\theta(x_0\mid x_1)$$

이 항은 마지막 단계를 평가한다.

$$x_1\rightarrow x_0$$

$$p_\theta(x_0\mid x_1)$$

가 크다는 것은 모델이 $x_1$을 보고 실제 원본 $x_0$에 높은 확률을 주었다는 의미이다.

앞에 마이너스가 있으므로 다음 값을 최소화하면:

$$-\log p_\theta(x_0\mid x_1)$$

결과적으로 다음 값이 커진다.

$$p_\theta(x_0\mid x_1)$$

즉, 마지막 복원을 잘하게 된다.

## $L_0$에 KL을 사용하지 않는 이유

$x_0$는 잠재변수가 아니라 데이터셋에서 실제로 관찰한 정답 데이터이다.

따라서 두 잠재분포를 비교할 필요가 없고, 모델이 실제 $x_0$에 얼마나 높은 확률을 주었는지 직접 평가할 수 있다.

## 정리

$$L_T=D_{\mathrm{KL}}\!\left(q(x_T\mid x_0)\parallel p(x_T)\right)$$

정방향으로 만든 마지막 노이즈가 생성 시작 노이즈와 같은지 확인한다.

$$L_{t-1}=D_{\mathrm{KL}}\!\left(q(x_{t-1}\mid x_t,x_0)\parallel p_\theta(x_{t-1}\mid x_t)\right)$$

모델이 각 단계에서 정답 역방향 분포를 잘 따라가는지 확인한다.

$$L_0=-\log p_\theta(x_0\mid x_1)$$

모델이 마지막에 실제 원본 $x_0$를 잘 복원하는지 확인한다.
